from __future__ import annotations

import sys
import threading
import time
from typing import Optional

import AVFoundation as AV
import CoreMedia as CM
import cv2
import libdispatch
import numpy as np
import objc
import Quartz
from Foundation import NSObject

from .camera import CAPTURE_SIZE

NV12 = Quartz.kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
NV12_FULL = Quartz.kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
WATCH_S = 0.5


def avf_devices() -> list:
    return sorted(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo), key=lambda d: d.uniqueID())


def find_device(index: int, uid: Optional[str]):
    devices = avf_devices()
    if uid:
        match = next((d for d in devices if d.uniqueID() == uid), None)
        if match is not None:
            return match
    return devices[index] if 0 <= index < len(devices) else None


def best_format(device, width: int, height: int, fps: float):
    def distance(fmt):
        dims = CM.CMVideoFormatDescriptionGetDimensions(fmt.formatDescription())
        fits = any(r.minFrameRate() <= fps <= r.maxFrameRate() for r in fmt.videoSupportedFrameRateRanges())
        return abs(dims.width - width) + abs(dims.height - height), not fits

    fmt = min(device.formats(), key=distance)
    ranges = fmt.videoSupportedFrameRateRanges()
    lowest = min(r.minFrameRate() for r in ranges)
    highest = max(r.maxFrameRate() for r in ranges)
    return fmt, min(max(fps, lowest), highest)


def nv12_to_bgr(buf, full_range: bool) -> np.ndarray:
    Quartz.CVPixelBufferLockBaseAddress(buf, Quartz.kCVPixelBufferLock_ReadOnly)
    try:
        w = Quartz.CVPixelBufferGetWidth(buf)
        h = Quartz.CVPixelBufferGetHeight(buf)
        luma_stride = Quartz.CVPixelBufferGetBytesPerRowOfPlane(buf, 0)
        chroma_stride = Quartz.CVPixelBufferGetBytesPerRowOfPlane(buf, 1)
        chroma_h = Quartz.CVPixelBufferGetHeightOfPlane(buf, 1)
        luma = np.frombuffer(Quartz.CVPixelBufferGetBaseAddressOfPlane(buf, 0).as_buffer(luma_stride * h), np.uint8)
        chroma = np.frombuffer(Quartz.CVPixelBufferGetBaseAddressOfPlane(buf, 1).as_buffer(chroma_stride * chroma_h), np.uint8)
        planes = np.vstack([luma.reshape(h, luma_stride)[:, :w], chroma.reshape(chroma_h, chroma_stride)[:, :w]])
        if full_range:
            planes[:h] = cv2.convertScaleAbs(planes[:h], alpha=219 / 255, beta=16)
            planes[h:] = cv2.convertScaleAbs(planes[h:], alpha=224 / 255, beta=128 * (1 - 224 / 255))
        return cv2.cvtColor(planes, cv2.COLOR_YUV2BGR_NV12)
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(buf, Quartz.kCVPixelBufferLock_ReadOnly)


class SampleSink(NSObject):
    def initWithCallback_(self, callback):
        self = objc.super(SampleSink, self).init()
        if self is None:
            return None
        self.callback = callback
        return self

    def captureOutput_didOutputSampleBuffer_fromConnection_(self, output, sample, connection):
        self.callback(sample)


class NativeFrameGrabber:
    def __init__(self, index: int, width: Optional[int], height: Optional[int], fps: Optional[int] = None, uid: Optional[str] = None):
        self.index = index
        self._period = 1.0 / fps if fps else 0.0
        self._lock = threading.Lock()
        self._pending = None
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._frame_time = 0.0
        self._next_at = 0.0
        self._announced = False
        self._stop = threading.Event()
        self._device = find_device(index, uid)
        if self._device is None:
            raise RuntimeError(f"no camera at index {index}")
        dev_input, error = AV.AVCaptureDeviceInput.deviceInputWithDevice_error_(self._device, None)
        if dev_input is None:
            raise RuntimeError(f"cannot open camera {index}: {error}")
        self._session = AV.AVCaptureSession.alloc().init()
        self._session.beginConfiguration()
        self._session.addInput_(dev_input)
        want_w, want_h = (width, height) if width and height else CAPTURE_SIZE
        fmt, rate = best_format(self._device, want_w, want_h, float(fps or 30))
        self._full_range = CM.CMFormatDescriptionGetMediaSubType(fmt.formatDescription()) == NV12_FULL
        self._output = AV.AVCaptureVideoDataOutput.alloc().init()
        self._output.setVideoSettings_({Quartz.kCVPixelBufferPixelFormatTypeKey: NV12_FULL if self._full_range else NV12})
        self._output.setAlwaysDiscardsLateVideoFrames_(True)
        self._sink = SampleSink.alloc().initWithCallback_(self._on_sample)
        self._queue = libdispatch.dispatch_queue_create(b"plumbline.camera", None)
        self._output.setSampleBufferDelegate_queue_(self._sink, self._queue)
        self._session.addOutput_(self._output)
        self._locked, _ = self._device.lockForConfiguration_(None)
        if self._locked:
            self._device.setActiveFormat_(fmt)
            duration = CM.CMTimeMake(1, int(round(rate)))
            self._device.setActiveVideoMinFrameDuration_(duration)
            self._device.setActiveVideoMaxFrameDuration_(duration)
        self._session.commitConfiguration()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        self._session.startRunning()
        if self._locked:
            self._device.unlockForConfiguration()
        try:
            while not self._stop.wait(WATCH_S):
                if not self._device.isConnected() or not self._session.isRunning():
                    print(f"[camera] camera {self.index} disconnected", file=sys.stderr, flush=True)
                    break
        finally:
            self._output.setSampleBufferDelegate_queue_(None, None)
            self._session.stopRunning()

    def _on_sample(self, sample) -> None:
        now = time.monotonic()
        if self._period:
            if now < self._next_at:
                return
            self._next_at = max(self._next_at + self._period, now - self._period)
        buf = CM.CMSampleBufferGetImageBuffer(sample)
        if buf is None:
            return
        with self._lock:
            self._pending = buf
            self._frame_id += 1
            self._frame_time = now

    def latest(self) -> tuple[int, Optional[np.ndarray], float]:
        with self._lock:
            if self._pending is not None:
                self._frame, self._pending = nv12_to_bgr(self._pending, self._full_range), None
                if not self._announced:
                    self._announced = True
                    print(f"[camera] streaming {self._frame.shape[1]}x{self._frame.shape[0]} from index {self.index} (native)", flush=True)
            return self._frame_id, self._frame, self._frame_time

    def stop(self) -> None:
        self._stop.set()

    def wait(self, timeout: float) -> None:
        self._thread.join(timeout)

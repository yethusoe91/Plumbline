import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from .cli import main
from .pose import ensure_model

__all__ = ["ensure_model", "main"]

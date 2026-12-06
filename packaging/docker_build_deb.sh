#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLATFORM="${1:-linux/amd64}"
docker run --rm --platform "$PLATFORM" -v "$REPO:/src:ro" -v "$REPO/dist:/out" ubuntu:22.04 bash -c '
  set -e
  cp -a /src /repo
  rm -rf /repo/.venv /repo/build /repo/dist
  git config --global --add safe.directory /repo 2>/dev/null || true
  /repo/packaging/build_deb.sh
  cp /repo/dist/*.deb /out/
'

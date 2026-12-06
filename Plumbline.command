#!/bin/zsh
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
  python3.11 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
fi
.venv/bin/python plumbline.py "$@" || read -r "?Plumbline exited with an error. Press Enter to close."

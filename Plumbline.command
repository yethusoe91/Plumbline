#!/bin/zsh
cd "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
  ./install.sh || { read -r "?Install failed. Press Enter to close."; exit 1; }
fi
.venv/bin/python plumbline.py "$@" || read -r "?Plumbline exited with an error. Press Enter to close."

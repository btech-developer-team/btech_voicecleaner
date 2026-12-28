#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ ! -x venv-app/bin/python ]; then
  PY=""
  for v in 3.13 3.14 3.12 3.11 3.10; do
    if command -v "python$v" >/dev/null; then PY="python$v"; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Butuh Python 3.10 sampai 3.14. Pasang Python 3.13 dari python.org, lalu ulangi."
    exit 1
  fi
  "$PY" -m venv venv-app || exit 1
fi
venv-app/bin/python -m pip install -q -r requirements.txt || exit 1
venv-app/bin/python app.py

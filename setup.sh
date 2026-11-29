#!/usr/bin/env bash
# Jetson / Linux setup: isolated venv inside this folder.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest tests/test_core.py -q

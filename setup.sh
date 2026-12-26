#!/usr/bin/env bash
# Linux setup: isolated venv inside this folder. The Jetson has its own script: its camera needs the system's OpenCV.
set -e
cd "$(dirname "$0")"
[ -f /etc/nv_tegra_release ] && exec bash deploy/jetson_setup.sh
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python -m pytest tests/test_core.py -q

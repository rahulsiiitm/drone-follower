#!/usr/bin/env bash
# Run ON the Jetson (JetPack 6). Uses system site-packages so JetPack's GStreamer-enabled OpenCV is reused.
set -euo pipefail
cd "$(dirname "$0")/.."
sudo apt-get update
sudo apt-get install -y python3-venv python3-opencv python3-numpy gstreamer1.0-tools
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install --upgrade pip
# do NOT let pip replace JetPack's OpenCV
grep -vi '^opencv' requirements.txt > /tmp/req-jetson.txt
pip install -r /tmp/req-jetson.txt
python - <<'PY'
import cv2
info = cv2.getBuildInformation()
print("OpenCV", cv2.__version__, "| GStreamer:", "GStreamer:                   YES" in info)
print("CSRT tracker available:", hasattr(cv2, "TrackerCSRT_create") or hasattr(cv2.legacy, "TrackerCSRT_create"))
PY
echo "Serial access for Pixhawk: sudo usermod -aG dialout \$USER (then re-login). Detector: pip install ultralytics (JetPack torch wheel), export engine, put in models/."
echo "Next: python -m pytest -q ; then docs/RUNBOOK.md"

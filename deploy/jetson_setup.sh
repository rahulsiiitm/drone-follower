#!/usr/bin/env bash
# Run ON the Jetson (JetPack 7.2: Ubuntu 24.04), with internet. Installs everything into .venv, makes the TensorRT engines
# and checks it all. Safe to run again, also as a repair or after an update.
# The CSI camera only opens with an OpenCV that has GStreamer. The system's one has it, those from pip do not, and
# ultralytics brings one from pip along. So: no OpenCV in .venv, and ultralytics without its dependencies.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -m)" = aarch64 ] && grep -q '^# R39 ' /etc/nv_tegra_release 2>/dev/null \
  || { echo "This needs a Jetson with JetPack 7.2 (R39 in /etc/nv_tegra_release). On other machines use setup.sh or setup.ps1."; exit 1; }

# Only what is missing, and nothing else of the system is changed. TensorRT is JetPack's own (python3-libnvinfer).
MISSING=()
for p in python3-venv python3-opencv python3-numpy python3-libnvinfer gstreamer1.0-tools; do
  dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'ok installed' || MISSING+=("$p")
done
if [ ${#MISSING[@]} -gt 0 ]; then
  sudo apt-get update
  sudo apt-get install -y --no-upgrade "${MISSING[@]}"
fi

python3 -m venv --system-site-packages .venv      # the system's packages hold OpenCV and TensorRT
PY=.venv/bin/python
$PY -m pip install --upgrade pip
$PY -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
$PY -m pip install -r requirements-jetson.txt
$PY -m pip install --no-deps -r requirements-train.txt      # ultralytics, the version the model was trained with

$PY -m tools.check_jetson
if [ -f models/drone.pt ]; then
  choom -n 1000 -- $PY -m tools.export_engines      # if memory runs out, this has to go and not somebody else's program
  $PY -m tools.check_jetson                         # now with the speed of the engines
else
  echo "models/drone.pt is missing: copy the trained best.pt there and run this again"
fi
$PY -m pytest -q -m "not slow"
echo "Installed. Next: the camera, docs/RUNBOOK.md"

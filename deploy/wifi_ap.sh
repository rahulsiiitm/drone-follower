#!/usr/bin/env bash
# Creates a Wi-Fi hotspot on the Jetson so a laptop can open http://10.42.0.1:8000 in the field.
# Usage: sudo ./wifi_ap.sh <ssid> <password-min-8-chars>   (password is never stored in the repo)
set -euo pipefail
[ $# -eq 2 ] && [ ${#2} -ge 8 ] || { echo "usage: $0 <ssid> <password(8+ chars)>"; exit 1; }
nmcli device wifi hotspot ifname wlan0 con-name dfollow-ap ssid "$1" password "$2"
nmcli connection modify dfollow-ap connection.autoconnect yes
echo "Hotspot up. UI: http://10.42.0.1:8000"

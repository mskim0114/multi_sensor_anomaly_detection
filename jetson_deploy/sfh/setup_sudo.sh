#!/usr/bin/env bash
# One-time sudo steps for the SFH connection and the Siemens collector (2026-12-09).
#   sudo bash jetson_deploy/sfh/setup_sudo.sh
# 1) Siemens otelcol: optimized config (5 s instead of 1 s, resource limits) + summary tee to the SFH bridge
# 2) Tailscale from the official apt repository (signed), login (prints a URL), Funnel on the bridge port
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

echo "== 1. Siemens collector config =="
"$REPO/kibsis_siemens/jetson_optimized/kibsis.sh" apply 5s --sfh

echo "== 2. Tailscale =="
if ! command -v tailscale >/dev/null; then
  install -d -m 755 /usr/share/keyrings
  curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/jammy.noarmor.gpg -o /usr/share/keyrings/tailscale-archive-keyring.gpg
  curl -fsSL https://pkgs.tailscale.com/stable/ubuntu/jammy.tailscale-keyring.list -o /etc/apt/sources.list.d/tailscale.list
  apt-get update -qq
  apt-get install -y tailscale
fi
systemctl enable --now tailscaled
if ! tailscale status >/dev/null 2>&1; then
  echo "Open the login URL below in Chromium and sign in to the KETI tailnet:"
  tailscale up --hostname=jetson-keti-sfh
fi
# Public HTTPS (443) -> 127.0.0.1:7843 (bridge public side only; 7844 stays private)
tailscale funnel --bg 7843
tailscale funnel status
echo
echo "Put the https://...ts.net address above into the SFH app version as KETI_RELAY_URL."

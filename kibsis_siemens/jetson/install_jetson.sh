#!/usr/bin/env bash
# Jetson side of the Siemens "KETI Setup Guide" (sections 4.1 - 4.4).
# Run as:  sudo bash /home/keti/incoming/german_engine/jetson_install/install_jetson.sh
# It installs the collector and leaves it STOPPED and not started at boot.
set -euo pipefail

D=/home/keti/incoming/german_engine/jetson_install
DEB="$D/pkg/otelcol-contrib_0.150.1_linux_arm64.deb"
SHA=34a33b870e29d6b868ce3149ce9a1793bb49d33a4d85b7b3d9ac3e14bb4e2587

[ "$(id -u)" -eq 0 ] || { echo "run with sudo" >&2; exit 1; }
echo "$SHA  $DEB" | sha256sum -c -

# 4.1 install; the package starts itself with its default config, so stop it at once
dpkg -i "$DEB"
systemctl stop otelcol-contrib
systemctl disable otelcol-contrib
/usr/bin/otelcol-contrib --version

# 4.2 client certificates and queue directory
install -d -o root -g otelcol-contrib -m 750 /etc/otelcol-contrib/certs
install -o root -g otelcol-contrib -m 640 "$D/certs/ca/ca.crt"          /etc/otelcol-contrib/certs/ca.crt
install -o root -g otelcol-contrib -m 640 "$D/certs/raspi-a/client.crt" /etc/otelcol-contrib/certs/client.crt
install -o root -g otelcol-contrib -m 640 "$D/certs/raspi-a/client.key" /etc/otelcol-contrib/certs/client.key
install -d -o otelcol-contrib -g otelcol-contrib -m 750 /var/lib/otelcol
install -d -o otelcol-contrib -g otelcol-contrib -m 750 /var/lib/otelcol/queue

# 4.3 configuration (package default kept as config.yaml.backup)
cp -n /etc/otelcol-contrib/config.yaml /etc/otelcol-contrib/config.yaml.backup
install -o root -g otelcol-contrib -m 640 "$D/config.yaml" /etc/otelcol-contrib/config.yaml

# 4.4 process-monitoring capabilities and validation
mkdir -p /etc/systemd/system/otelcol-contrib.service.d
cat > /etc/systemd/system/otelcol-contrib.service.d/keti-process-access.conf <<'EOF'
[Service]
CapabilityBoundingSet=
CapabilityBoundingSet=CAP_DAC_READ_SEARCH CAP_SYS_PTRACE
AmbientCapabilities=
AmbientCapabilities=CAP_DAC_READ_SEARCH CAP_SYS_PTRACE
EOF
systemctl daemon-reload
systemctl show otelcol-contrib -p User -p Group -p CapabilityBoundingSet -p AmbientCapabilities
sudo -u otelcol-contrib test -r /etc/otelcol-contrib/certs/client.key
sudo -u otelcol-contrib test -w /var/lib/otelcol/queue
sudo -u otelcol-contrib /usr/bin/otelcol-contrib validate --config=/etc/otelcol-contrib/config.yaml

echo
echo "INSTALL OK - collector is installed, stopped, and not enabled at boot."

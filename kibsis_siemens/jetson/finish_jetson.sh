#!/usr/bin/env bash
# Jetson side end of main test 1 (user timer, 19:00:30 KST). The Siemens collector
# itself is stopped at 19:00:00 by a root timer the user created with sudo.
L=/home/keti/incoming/german_engine/measurement_log.md
P=/home/keti/projects/factory_safety
{
  echo
  echo "## End of main test 1 (written by finish_jetson.sh)"
  echo "- script ran: $(date -u +%FT%TZ)"
  echo "- otelcol-contrib: $(systemctl is-active otelcol-contrib), enabled at boot: $(systemctl is-enabled otelcol-contrib)"
  echo "- otelcol-contrib stopped at: $(systemctl show otelcol-contrib -p InactiveEnterTimestamp --value)"
  echo "- otelcol-contrib restarts during test: $(systemctl show otelcol-contrib -p NRestarts --value)"
  echo "- sensor collection stop output:"
  echo '```'
  cd "$P" && ./jetson_deploy/run_python.sh jetson_deploy/collect.py stop --timeout 120 2>&1 | tail -20
  echo "stop rc=${PIPESTATUS[0]}"
  echo '```'
} >> "$L" 2>&1

#!/usr/bin/env bash
# Hub side end of main test 1: stop the receiver (after the Jetson collector stopped
# at 19:00), then verify every file and write a report. Scheduled by a user timer.
S=$HOME/kibsis/data_storage_and_control/store_data
R=$HOME/kibsis/measurement1_report.txt
{
  echo "== hub finish $(date -u +%FT%TZ)"
  echo "-- receiver log since 18:59 (tail)"
  journalctl --user -u keti-metrics-receiver --since "2026-12-07 18:59:00" --no-pager | grep -E "Parquet|Main|Schreibfehler" | tail -5
  systemctl --user stop keti-metrics-receiver
  echo "receiver after stop: $(systemctl --user is-active keti-metrics-receiver)"
  journalctl --user -u keti-metrics-receiver -n 4 --no-pager | grep -E "Main|drained|Incomplete"
  echo "write errors during test: $(journalctl --user -u keti-metrics-receiver --since '2026-12-07 16:26:00' --no-pager | grep -c Schreibfehler)"
  du -sh $S/parquet_data
  cd $S && echo "-- newest file (Siemens helper)" && .venv/bin/python inspect_latest_parquet.py 2>&1 | grep -E "Neueste|Payload-Hash|Signatur:"
  echo "-- all files"
  .venv/bin/python $HOME/kibsis/verify_all.py; echo "verify_all rc=$?"
} > "$R" 2>&1

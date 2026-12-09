# Siemens KIbSIS collector evaluation - measurement log

## Main test 1
- Collector start (Jetson, otelcol-contrib active): 2026-12-07T07:26:48Z (16:26:48 KST)
- First data point on server: 2026-12-07T07:26:49.733Z
- Normal workload during test: factory_safety sensor collection run 20261207T072612.788356Z
  (started 07:26:12Z; NTC, CT1, SPS30, SCD30, BME680, FLIR; SGP30 off = v1 profile)
  + ZED 2i side recorder (factory-zed.service) + uplink + dashboard + reverse SSH tunnel
- Receiver: hub 10.252.219.59, user service keti-metrics-receiver, conda OpenSSL 3.6.3 / Python 3.12
- Known: process.disk.io unavailable (/proc/<pid>/io absent in Jetson kernel) -> per-second scrape errors in collector log
- End time: (to fill)

## End of main test 1 (written by finish_jetson.sh)
- script ran: 2026-12-07T10:00:42Z
- otelcol-contrib: inactive, enabled at boot: disabled
- otelcol-contrib stopped at: n/a
- otelcol-contrib restarts during test: 0
- sensor collection stop output:
```
    "pid": 1281070,
    "start_ticks": "458498059",
    "boot_id": "c3a50414-e289-44c9-90d2-1002417e5bd5"
  },
  "updated_utc": "2026-12-07T10:00:52.130778+00:00",
  "run_dir": "/home/keti/projects/factory_safety/jetson_deploy/results/sensor_collection/20261207T072612.788356Z",
  "exit_code": 143,
  "failure": null,
  "first_error": null,
  "validation": {
    "passed": true,
    "snapshots_checked": 9265,
    "csv_rows_checked": 9265,
    "thermal_references_checked": 9265,
    "errors": []
  },
  "snapshot_count": 9265,
  "alive": false,
  "pid": 1281070
}
stop rc=0
```

## Summary (checked 2026-12-08)
- Collector stopped 2026-12-07T10:00:27Z (root transient timer kibsis-stop-collector; systemd fired 27 s after 19:00:00 KST because of default AccuracySec=1min). Clean shutdown, 0 restarts.
- Measurement: 07:26:48Z - 10:00:27Z (2 h 33 min 39 s).
- Server: receiver stopped 10:02:34Z, drained, rejected old points 0, write errors 0.
  3,623 Parquet files, 36,214,180 rows, 242 MB; points 07:26:49.73Z - 10:00:26.87Z; host.name jetson-keti only.
  All 3,623 files: payload hash + ML-DSA-65 signature OK (verify_all.py); newest file OK with Siemens helper.
- Sensor run 20261207T072612.788356Z stopped 10:00:52Z, 9,265 snapshots, validation passed; uploaded to hub 19:06 KST (472 files, 903,555,592 bytes).
- Observed in our run during the test (cause not determined):
  - SCD30: I2C Remote I/O error (Errno 121) from 08:30:59Z (seq 3881) to the end, 5,384 snapshots; never recovered in-run.
    A single read-only probe on 2026-12-08 09:5x KST (collector off) answered: firmware 3.66, data ready.
  - FLIR: 72 stale of 9,265 (0.78 %), roughly every 183 s (seq 49, 232, 415, ...).

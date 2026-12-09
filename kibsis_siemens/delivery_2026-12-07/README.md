# KETI evaluation report: Jetson metrics collection and server storage

Prepared by KETI for Siemens FT RPD CST SSR-DE, following "KETI Setup Guide: Jetson Metrics Collection and Server Storage" (2026-11-18).
Measurement date: 2026-12-07. All times are UTC unless marked KST (UTC+9).

## 1. Summary

| Evaluation question | Result |
|---|---|
| Does the Collector leave sufficient headroom on the Jetson? | Yes for this workload. The Collector used on average 0.55 of one CPU core (9.2 % of the 6-core CPU) and at most 186 MiB of memory. Whole-system CPU busy averaged 16.4 % (max 43.6 %), memory use stayed at 44-45 %. The timing of our sensor application was unchanged compared with earlier runs without the Collector. |
| Are metrics transferred and stored reliably? | Yes. 2 h 33 min of 1-second samples arrived without gaps (largest interval 1.275 s). 3,623 Parquet files, 36,214,180 rows. Payload hash and ML-DSA-65 signature are OK for all 3,623 files. No write errors, no rejected points, no Collector restarts. |

Main findings to note:
- `process.disk.io` is not collected on this Jetson: the kernel provides no `/proc/<pid>/io` (task I/O accounting disabled). The Collector logs an error entry every scrape for this; 325 MB of log text in 2.5 h (Section 6).
- The Collector is the largest single CPU consumer on the Jetson during the test (about 56 % of all busy CPU time).
- The server needed a separate OpenSSL runtime for ML-DSA-65 (Section 3).

## 2. Machines

| Machine | Details |
|---|---|
| Jetson | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super, aarch64, 6 cores, 7.6 GB RAM, 124 GB free disk. Ubuntu 22.04.5, JetPack 6.2.3 (L4T R36.5.2), kernel 5.15.199-tegra, power mode MAXN_SUPER. otelcol-contrib 0.150.1 (official arm64 .deb, SHA-256 checked against the release checksums). |
| Server | Ubuntu 22.04.5, x86_64, Intel Xeon Silver 4214R (48 logical cores), 187 GB RAM, 556 GB free on the Parquet storage. |
| Network | Jetson on Wi-Fi behind a NAT router (local address 192.168.0.4, seen by the server as 10.252.219.153). Server 10.252.219.59, TCP 4317 opened only for the Jetson. Private network, not exposed to the Internet. Both clocks NTP-synchronised. |

Full details: `system_info/`.

## 3. Installation and deviations from the guide

Installation followed Sections 3 and 4 of the guide. Certificates were generated on the server with `A_CN=jetson-keti`, `B_CN=keti-server` and the real IP addresses. Only `ca.crt`, `client.crt` and `client.key` were copied to the Jetson. The Jetson configuration differs from the supplied `config.yaml` only in the five fields listed in guide Section 4.3 (`system_info/jetson_collector_config.yaml`). `otelcol-contrib validate` passed.

Deviations:
1. **Server OpenSSL.** The Ubuntu 22.04 system OpenSSL is 3.0.2 and has no ML-DSA-65. The receiver therefore ran with OpenSSL 3.6.3 and Python 3.12.13 from Miniconda (OpenSSL first on the service's PATH, venv created from that Python). The signing preflight from Section 3.2 passed.
2. **Receiver service.** The operating account on the server has no sudo, so the receiver ran as a systemd *user* unit `keti-metrics-receiver` with the same settings (working directory, `Restart=on-failure`, `UMask=0077`). It was not enabled at boot.
3. **Collector start at boot.** The Collector was installed, then stopped and disabled. It was started manually only for the tests and is disabled now.
4. **End of test.** The Collector was stopped by a one-time systemd timer at 19:00 KST (it fired at 10:00:27 because of systemd's default timer accuracy). The receiver was stopped 2 min later, after the last write.

## 4. Timeline

| Step | Time (UTC) |
|---|---|
| Functional check (Section 5) | 07:02:15 - about 07:23:35; data then deleted on both sides as instructed |
| Main test: Collector started | 2026-12-07 07:26:48 |
| First data point stored | 07:26:49.734 |
| Last data point stored | 10:00:26.873 |
| Collector stopped | 10:00:27 |
| Receiver last write / stopped | 10:01:27 / 10:02:34 |
| Duration | 2 h 33 min 39 s |

No reboot, power-mode change, application restart or configuration change happened during the main test.

## 5. Workload on the Jetson during the main test

The normal KETI application ran for the whole test:
- **Sensor acquisition** (`collect.py`): 1 Hz master tick. It reads an NTC thermistor and a CT current sensor through an ADS1115 ADC at about 860 samples/s, plus particulate matter (SPS30), CO2 (SCD30) and environment (BME680) sensors over I2C, and a FLIR Lepton thermal camera over USB. Started 07:26:12, stopped 10:00:52.
- **ZED 2i stereo camera side recorder:** records frames together with the acquisition.
- **Uplink agent:** sends heartbeats to our data hub; it uploads runs only after they finish, so no upload took place during the test.
- **Local dashboard, reverse SSH tunnel, desktop session.** A remote maintenance shell was also used occasionally for monitoring.

## 6. Results

### 6.1 Data transfer and storage
- 3,623 Parquet files, 36,214,180 rows, 242 MB, `host.name = jetson-keti`, peer CN `jetson-keti` only.
- 9,218 distinct sample times over 9,216.9 s; no interval longer than 1.5 s.
- Receiver: 0 write errors (`Schreibfehler`), 0 rejected old points, drained at shutdown.
- `inspect_latest_parquet.py` on the newest file: `Payload-Hash: OK`, `Signatur: OK`.
- All files: `verification/verify_all.py` uses the same hash and signature functions on every file. Result: 0 of 3,623 failed.
- 17 metric names: 9 `system.*`, 8 `process.*`. `process.disk.io` is missing (see 6.3).

### 6.2 Resource use on the Jetson
| Measure | Value |
|---|---|
| Collector CPU time (systemd accounting) | 1 h 24 min 25 s in 2 h 33 min 39 s = 0.55 core on average |
| Collector `process.cpu.utilization` | mean 0.092, max 0.142 (fraction of the whole 6-core CPU) |
| Collector memory (RSS, `process.memory.usage`) | max 186 MiB (memory_limiter set to 512 MiB) |
| Whole system CPU busy (mean over cores) | mean 16.4 %, p95 20.5 %, max 43.6 % |
| Whole system memory used | 44.2 % mean, 45.2 % max |
| Next-largest processes (mean CPU utilization) | ZED recorder 0.026, sensor acquisition 0.010 |
| Wi-Fi transmit, all applications | 391 MB in total over the test (about 42 kB/s) |

The Collector scrapes about 350 processes every second; this is most of its cost.

**Effect on our application:** our acquisition records how long each 1 Hz tick takes. During the test the mean tick work time was 731.0 ms, abs. jitter p95 0.51 ms, with 0 missed ticks. Thirteen earlier runs without the Collector (Sept-Dec 2026; two runs with an additional gas sensor enabled are excluded) had a mean tick work of 729.7-739.6 ms and jitter p95 0.20-0.77 ms. No timing effect is visible. There was no separate baseline run on the same day.

### 6.3 Observed issues
1. **`process.disk.io` unavailable.** The Jetson kernel does not provide `/proc/<pid>/io`; this is not a permission problem. The process scraper therefore logs an `error` entry on every scrape (8,717 entries, 325 MB of uncompressed log text in 2.5 h). All other process metrics were collected. Disabling `process.disk.io` in the configuration would probably stop these entries; we kept your reference configuration unchanged.
2. **17 other error entries** from processes that exited during a scrape (`/proc/<pid>/status` vanished). We consider these harmless.
3. **One warning at start-up:** `"otlp" alias is deprecated; use "otlp_grpc" instead`.
4. **Application side, cause unknown.** One of our I2C sensors (SCD30) reported a single I2C error (`Remote I/O error`) at 08:30:59. By our application's design it was then disabled for the rest of the run; acquisition continued. A read the next day answered normally. We have no evidence linking this to the Collector and report it for completeness.

### 6.4 Not covered
- GPU metrics (not part of the reference configuration).
- The Collector's persistent queue directory could not be inspected during the main test (root-owned). It was empty during the functional check, and the server received data continuously.

## 7. Package contents

| Path | Content |
|---|---|
| `parquet/` | All 3,623 Parquet files from the main test, unmodified |
| `verification/inspect_latest_parquet_output.txt` | Output of your helper on the newest file |
| `verification/server_end_of_test_report.txt`, `verification/verify_all.py` | End-of-test receiver log extract and all-file verification result, with the script used |
| `logs/jetson_otelcol-contrib_main_test.log.xz` | Collector journal for the main test (xz) |
| `logs/server_keti-metrics-receiver_main_test.log.xz` | Receiver journal for the main test (xz) |
| `system_info/` | Jetson and server details, Jetson collector configuration as deployed |

Private keys and certificates are not included. The Parquet files contain the process list of the Jetson (names, command lines, owners) as collected by the reference configuration.

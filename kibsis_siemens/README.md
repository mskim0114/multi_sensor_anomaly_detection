# Siemens KIbSIS — Jetson 메트릭 수집 평가 (2026-12)

Siemens(FT RPD CST SSR-DE)가 보낸 "KETI Setup Guide: Jetson Metrics Collection and Server
Storage"(2026-11-18)에 따라 Jetson 에 OpenTelemetry Collector(otelcol-contrib 0.150.1)를 설치하고,
허브 서버(10.252.219.59)에서 Siemens 수신기(store_data.py)로 Parquet 저장을 평가했다.
본 시험: 2026-12-07 07:26:48Z – 10:00:27Z (2 h 33 min). **NDA 대상 자료** — 이 저장소 밖으로 내보내지 않는다.

| 경로 | 내용 |
|---|---|
| `siemens_original/` | Siemens 가 보낸 원본 (siemens_project.zip 내용 그대로) |
| `jetson/` | Jetson 설치 스크립트(sudo 로 사용자가 실행), 배포한 config.yaml, 종료 스크립트 |
| `hub/` | 수신기 systemd user unit, 종료 스크립트, 종료 시점 보고 (검증 스크립트는 `delivery_2026-12-07/verification/verify_all.py`) |
| `measurement_log.md` | 시험 기록 |
| `delivery_2026-12-07/` | Siemens 에 보낼 보고서 패키지 (Parquet 제외). 핵심은 `README.md` |

저장소에 넣지 않은 것과 위치:
- Parquet 3,623 개(242 MB) 및 전체 tar: 허브 `~/kibsis/delivery/`, Jetson `~/incoming/german_engine/delivery/`, sha256 `46dfa91d…`
- 인증서·개인키: Jetson `~/incoming/german_engine/jetson_install/certs/`, `/etc/otelcol-contrib/certs/`
- otelcol-contrib .deb (공개 릴리스, 85 MB): Jetson `~/incoming/german_engine/jetson_install/pkg/`
- 수신기 작업 디렉터리(venv, Parquet 원본): 허브 `~/kibsis/data_storage_and_control/`

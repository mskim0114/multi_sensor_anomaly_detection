# 데이터 흐름 · 저장 현황 정리 (2026-12-09)

이 문서는 Jetson(jetson-keti-01)이 만드는 세 가지 데이터, 즉 센서·스켈레톤·지멘스 시스템 지표가
어디서 만들어져 어떤 형식으로 어디에 저장되고 어디로 보내지는지를 한곳에 모은다.
규칙의 원문은 각 문서에 있다: `DATA_PLATFORM_ARCHITECTURE.md`, `EDGE_HUB.md`, `ZED_RECORDER.md`,
`연구노트/decisions.md`. 이 문서에 쓴 내용과 원문이 다르면 원문이 맞다.

## 1. 한눈에 보기

```
               ┌─ factory-collector (collect.sh) ── 1 Hz ──▶ <run>/scalars.csv, snapshots.jsonl, thermal_*.npz
 Jetson        ├─ factory-zed (zedcap) ── VGA 15fps, AI 2 Hz ─▶ <run>/zed/people_SS.jsonl (+ 10 s마다 이미지 1장)
               └─ otelcol-contrib (지멘스, 별도 서비스) ── 5 s ─▶ (Jetson에는 저장 안 함)
                        │                                    │
   ① 원본 업로드 ───────┼── factory-uplink ── HTTPS 8443 ──▶ KETI 허브 /mnt/data-hdd/keti_data/edge_hub/raw/
   ② 지멘스 지표 ───────┴── OTLP/gRPC mTLS 4317 ─────────────▶ KETI 허브 store_data.py → Parquet
   ③ SFH 경로 ─── factory-sfh-bridge ── Funnel HTTPS ──▶ SFH 앱(TELLUS 221, keti-datagen 0.0.5)
                                                            └── HTTPS POST ──▶ bridge ─▶ results/sfh_returned/*.jsonl
```

| 데이터 | 생성 주기 | Jetson 저장 위치 | KETI 허브로 가는 길 | SFH로 가는 것 |
|---|---|---|---|---|
| 센서 스칼라(NTC, CT1–4, PM, CO₂, BME680…) | 1 Hz | `<run>/scalars.csv`, `snapshots.jsonl` | ① run 끝난 뒤 통째로 업로드 | 1 Hz 요약(k="s") |
| 열화상(FLIR 160×120) | 1 Hz | `<run>/thermal_NNNNNN.npz` (30장 묶음) | ① | 최소·최대·평균만 |
| 스켈레톤(BODY_18, 카메라 좌표 3D) | 2 Hz | `<run>/zed/people_SS.jsonl` | ① | 사람별 관절(k="p") |
| ZED 이미지(VGA JPEG) | 10 s에 1장 | `<run>/zed/seg_*_left.npz` | ① | **보내지 않음** |
| 지멘스 시스템 지표(hostmetrics) | 5 s | 없음 | ② 실시간 | CPU·메모리·상위 프로세스 요약(k="m") |

`<run>` = `jetson_deploy/results/sensor_collection/<UTC 시작시각>/`, 예: `20261209T134243.722106Z`.

## 2. 형식과 크기 (2026-12-09 실측)

- **센서 run**: 445 s에 9.5 MB → 약 77 MB/h (이 중 열화상이 대부분). `metadata.json`의 status가
  `completed / stopped / failed`이면 run이 끝난 것이다.
- **스켈레톤**: 2 Hz, 한 줄 = `{tick, offset_ms, frame_monotonic_ns, image_timestamp_ns, n, people[]}`.
  사람 하나 = `{id, conf, state, pos[x,y,z], vel, kp[[x,y,z]|null ×18], kc[]}` (미터, 카메라 좌표).
  `tick`이 센서 run의 1 Hz tick과 같은 시계라서 센서와 바로 맞춰진다. 11분에 약 1.7 MB.
- **ZED 설정**: `~/.config/factory_safety/zed.json` — VGA, 15 fps, depth 없음, ai BODY_18, ai_hz 2,
  ai_confidence 40, image_every_s 10.
- **지멘스**: 허브에서 60 s 또는 1만 행마다 Parquet 파일을 쓰고, 파일마다 서명된 manifest를 붙인다.
  실행 단위 폴더 `~/kibsis/data_storage_and_control/store_data/parquet_data_run_<UTC>/`.
  설정 원본은 NDA 자료이므로 저장소 밖으로 내보내지 않는다.
- **SFH 왕복 기록**: `results/sfh_returned/YYYY-MM-DD.jsonl`, 한 줄 =
  `{id, sfh, app_v, p(원래 항목), t_sfh_rx_ms, t_sfh_tx_ms, t_keti_rx}`. 12/9 시험: 1분에 187건 전부 왕복,
  SFH 수신→KETI 수신 중앙값 0.25 s, p95 1.1 s.

## 3. 지금 적용된 저장·삭제 규칙

| 규칙 | 값 | 설정 위치 |
|---|---|---|
| 업로드 단위 | 끝난 run 하나 (실패·중단 run도 올림, status로 구분) | `DATA_PLATFORM_ARCHITECTURE.md` §8 |
| "끝남" 판정 | 최종 status + 120 s 동안 변화 없음 + `zed.json` complete | `uplink.json` settle_s |
| Jetson 원본 삭제 | 허브가 SHA-256 재검증한 뒤 **7일 후**, 또는 여유 공간 < **50 GB**이면 오래된 것부터 | `uplink.json` keep_days, min_free_gb, delete_after_upload |
| 한 번도 안 올라간 run | 절대 지우지 않음 | 코드 고정 |
| 허브 원본 | 읽기 전용(0444), 수정 금지. 어노테이션은 별도 버전 폴더 | `EDGE_HUB.md` |
| 허브 백업 | 매일 03:30 HDD → SSD | `EDGE_HUB.md` §3f |
| SFH로 이미지 | 2026-12-11 사용자 승인으로 ZED 영상·Depth 1 Hz 송신 (§6) | `sfh.json`, `zed.json` |
| ZED 이미지 보관 기간·비식별화 | **미정** | `ZED_RECORDER.md` §4 |
| 지멘스 Parquet 보관 기간 | **미정** (run 폴더로 쌓이기만 함) | — |
| `sfh_returned` 보관 기간 | **미정** (날짜별 파일이 쌓이기만 함) | — |

## 4. 비어 있는 부분

1. **규칙이 흩어져 있다.** 삭제 규칙은 `uplink.json`, ZED 주기는 `zed.json`, SFH 전송 항목은
   bridge 기본값, 지멘스 주기는 `kibsis.sh apply` 인자에 따로 있다. 한 파일에서 보고 바꿀 수 없다.
2. **보관 기간이 정해지지 않은 데이터**: ZED 이미지, 지멘스 Parquet, SFH 왕복 기록.
3. **독일 이전 후 문제** (`EDGE_HUB.md` §6): Jetson이 KETI 허브에 닿지 못하므로 "허브 검증 후 삭제"
   규칙이 작동하지 않는다. 독일 쪽이 같은 검증을 하지 않으면 로컬 삭제를 꺼야 한다.
   지금 KETI로 오는 실시간 경로는 SFH 앱 → (현재는 Jetson의 bridge) 하나뿐이다.
4. **시각화가 둘로 나뉘어 있다.** 센서 대시보드(김명섭, `collect.sh dashboard`, Jetson 로컬 8765)와
   스켈레톤 트윈(정석우, AIADWS `src/pc_twin`, 석우 PC 8787)이 서로 다른 입력을 쓴다.

## 5. 다음 구조 (2026-12-09 결정)

Jetson 과 SFH 는 스트리밍만 하고, 석우 PC 의 통합 수집기가 받아서 블랙박스처럼 저장(기본 72시간 /
50 GB, 설정 가능)하고, 필요한 구간을 데이터셋으로 저장하며, 센서·스켈레톤 통합 뷰어와 디지털 트윈·분석
플러그인을 붙인다. 코드와 설명: AIADWS `src/keti_stream/` (README §2 저장 규칙, §3 데이터 형식).


## 6. SFH 송신 설정 — 최종 (2026-12-11)

경로: Jetson `factory-sfh-bridge` 1.3.0 ─(Tailscale Funnel, 도쿄 중계)─▶ SFH 앱 `keti-datagen` 0.0.5 (TELLUS 221)
─(석우 PC Funnel)─▶ PC 수집기. 설정 파일은 `~/.config/factory_safety/sfh.json`(bridge, 바꾸면 bridge 재시작)과
`zed.json`(카메라 실시간 프레임). 아래 값이 지금 적용된 "A안"이다.

`sfh.json`: `{"thermal_every_s":1,"thermal_step":1,"thermal_bits":16,"metrics_full":true,"metrics_top":50,
"send_images":true,"send_depth":true}` · `zed.json`: `live_every_s 1, depth_mode PERFORMANCE, depth_size [320,180]`

| 종류(k) | 센서 | Jetson 수집 | SFH 송신 | 송신 형식 (0.0.5 binary frame) | 1건 크기 JSON → frame | 초당 송신 (frame) |
|---|---|---|---|---|---|---|
| s | NTC, CT1–4, SPS30(PM·NC), SGP30, SCD30, BME680, FLIR 통계 | 1 Hz | 1 Hz, 전 센서 값 그대로 | JSON 그대로 | 1.0 KB → 1.0 KB | ≈1.0 KB/s |
| t | FLIR Lepton 160×120 | 1 Hz (16-bit, K×100) | **1 Hz, 160×120 16-bit 원본(무손실)** | 상·하위 byte 분리 + zlib | 51 KB → 16.6 KB (3.1×) | ≈16 KB/s |
| p | ZED 2i BODY_18 스켈레톤(3D) | AI 2 Hz | 2 Hz, 사람별 관절 전부 | JSON 그대로 | 0.1 KB → 0.1 KB | ≈0.2 KB/s |
| m | 지멘스 hostmetrics (otelcol) | 5 s | **5 s, 전체 지표(약 4,200 점) + 상위 50 프로세스** | JSON → zlib | 277 KB → 27.8 KB (10×) | ≈5.6 KB/s |
| i | ZED 2i 왼쪽 카메라 672×376 | VGA 15 fps (저장은 10 s에 1장) | **1 Hz JPEG** | base64 제거, JPEG 바이트 그대로 | 40 KB → 30 KB (1.3×) | ≈30 KB/s |
| d | ZED 2i Depth | 1 Hz (PERFORMANCE) | **1 Hz, 320×180 16-bit PNG, mm 단위** | base64 제거, PNG 바이트 그대로 | 38 KB → 28.5 KB (1.3×) | ≈28 KB/s |
| 합계 | | | | | | **실측 91 KB/s** (같은 시간 JSON 이었다면 199 KB/s, 2.2×; 2026-12-11 15:33 4분 평균) |

- **무손실이다.** PC 수집기 1.1 이 frame 을 풀면 JSON 경로와 바이트 단위로 같은 레코드가 저장된다(실제 표본 6 종 왕복 검증).
- **하위 호환.** bridge 는 `GET /stream?fmt=bin` 을 요청한 앱(0.0.5)에만 frame 을 보내고 0.0.4 이하엔 JSON 을 보낸다.
  앱 0.0.5 는 PC 수집기가 `/data2` 를 모르면(404, 수집기 1.0) JSON `/data` 로 풀어 보낸다. 이 경우 SFH→PC 구간은
  여전히 JSON 크기이므로 **석우 PC 수집기를 1.1 로 올려야** 양쪽 구간 모두 줄어든다.
- **병목.** 2026-12-11 측정: Jetson 인터넷 업로드 4.4–5.0 MB/s, SFH 를 거치지 않은 Funnel 왕복 75–185 KB/s(연결을
  늘려도 합계 불변), SFH 앱 CPU 0.014 core. 한계는 Tailscale Funnel 대역폭이다(공식 문서: "non-configurable bandwidth
  limits", 수치 비공개). 압축은 같은 한계 안에서 더 많이 보내는 방법이고, 한계 자체를 없애려면 Funnel 을 쓰지 않는
  경로(KETI 공인 서버 또는 공장 내부 직결)가 필요하다.
- **넘칠 때.** bridge 대기열은 100 MB(`queue_mb`)를 넘으면 가장 오래된 것부터 버린다. 원본은 블랙박스(최근 1 GB)에 남는다.
- **진단 주소** (bridge): `/status`(로컬 7844, 종류별 `bytes_*` JSON 크기와 `wire_*` frame 크기), `/sample?k=<종류>`
  (로컬, 마지막 1건), `/speedtest?mb=N`(공개 포트, 열쇠 필요, 0 바이트 N MB — Funnel 속도 측정용).

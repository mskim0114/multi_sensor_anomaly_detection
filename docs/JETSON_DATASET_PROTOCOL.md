# 이상상태 데이터 수집 프로토콜 (canonical)

**상태: 프로토콜 확정 + 수집 러너 `12_run_trial.py` 구현 완료 (2026-09-03).**

이 문서는 실측 데이터를 모으기 *전에* 형식을 고정하기 위한 결정 기록이다. 잘못된 형식으로
모은 실측 데이터는 다시 만들 수 없으므로, 수집 시작 전에 여기 정의된 온톨로지를 따른다.

수집 계층 자체는 [`JETSON_SENSOR_COLLECTION.md`](JETSON_SENSOR_COLLECTION.md) 를 본다.

---

## 1. 세 축은 서로 독립이다

`phase`, `scenario_id`, `severity_level` 은 **서로 다른 축이며 어느 것도 학습 label 과
동일시하지 않는다.**

### phase — 실험 진행 구간

```
baseline    개입 전 관측 구간
anomaly     개입이 적용되는 구간
recovery    개입을 멈춘 뒤의 관측 구간
```

`phase` 는 **실험 절차의 서술**이다. 그 자체로 상태 label 이 아니다.

### scenario_id — 데이터셋 식별자 (machine ID)

`scenario_id` 는 **안정적인 데이터셋 식별자**다. 이 값은 모든 trial 디렉터리 이름과
`experiment.json` 에 박히므로 수집 시작 후 변경하지 않는다. 코드
(`12_run_trial.py` 의 `SCENARIOS`) 와 디렉터리 구조가 이 값을 쓴다.

```
normal
overload
thermal_abnormal
dust
combustion        (2026-10-12 추가)
vapor_release     (2026-10-12 추가)
```

> **`overload` 라는 식별자가 실제 정격 초과 운전을 의미한다고 해석하지 않는다.**
> 이것은 stable dataset identifier 일 뿐이며, 물리 현상의 정의는 아래 phenomenon 이다.

### phenomenon / display name — 연구 문서와 API 표기

기계용 식별자와 사람이 읽는 이름을 분리한다. 문서·논문·API 응답·Web viewer 는 아래
phenomenon 과 display name 을 쓴다.

| scenario_id (machine) | phenomenon | display (EN / KO) | 정의 | primary | secondary |
|---|---|---|---|---|---|
| `normal` | — | Normal / 정상 | 개입 없음, 정상 운전 기준선 | — | — |
| `overload` | `load_abnormality` | Load Abnormality / 부하 이상 | 정상 운전 대비 electrical·mechanical load signature 변화 | CT | NTC, FLIR |
| `thermal_abnormal` | `thermal_abnormality` | Thermal Abnormality / 열 이상 | local·system thermal signature 변화 | FLIR, NTC | CT |
| `dust` | `particulate_abnormality` | Particulate Matter Abnormality / 입자상 물질 이상 | airborne particulate concentration 변화 | SPS30 | — |
| `combustion` | `combustion_abnormality` | Combustion Abnormality / 연소 이상 (화기·발화 징후) | 화염·연소에 따른 국소 고온 + 연소 생성물(CO₂·VOC·미세입자) 변화 | FLIR | SCD30, BME680, SPS30 |
| `vapor_release` | `chemical_vapor_abnormality` | Chemical Vapor Release / 유해 증기 누출 | 휘발성 화학 증기 농도 변화 (가스 종류 식별 불가) | BME680 (gas) | SCD30, FLIR |

> `combustion` / `vapor_release` 는 2026-10-12 사용자 결정으로 추가했다. 정의 근거는 `ANOMALY_STATES_MULTISENSOR.md` 다.
> 두 현상의 primary 센서(BME680, SCD30)는 **context 센서이며 2026 모델 V1 입력이 아니다.** 수집과 데이터셋 정의에만 쓴다.

**2026 범위에서 이상상태는 physical phenomenon 수준으로만 정의한다.**

### anomaly induction 방법 — 전부 TBD

구체적인 anomaly induction procedure 는 **컨소시엄 협의 후 결정한다.** 다음은 현재
확정하지 않는다.

```
TBD — consortium / robot owner confirmation required

  robot payload
  trajectory
  speed
  operating limit
  sensor mounting position
  robot cell / fence modification
  heating method / location
  particulate generation method
```

현재 확인된 사실은 이것뿐이다: fenced robot test area 약 2평, robot arm 1대 설치,
**robot 은 컨소시엄 참여기관 소유·운영 설비**, 이 환경에서 Jetson multi-sensor
acquisition system 을 사용한다.

> **기존 문서에 기술된 손난로, 온수병, 히터 등의 이상상태 유발 방식은 예시이며 현재
> 확정된 현장 실험 절차가 아니다. 실제 intervention 방법은 로봇 소유·운영기관 및
> 컨소시엄 협의 후 결정한다.**
>
> (`docs/이상상태_시나리오_및_데이터수집전략.md` 는 작성 출처와 산출물 성격이 불확실하여
> 원문을 보존한다. 그 문서의 유발 방식 서술은 이 절이 대체한다.)

### severity_level — 데이터셋 독립 ontology

```
0   normal
1   mild
2   moderate
3   severe
```

**이 값을 현재 모델의 4-class 출력과 결합하지 않는다.** 데이터셋은 모델보다 오래 살아야
하고, 모델은 재학습·교체될 수 있다. severity_level 은 데이터셋 자신의 척도다. 모델 class 로의
사상(mapping)은 학습 파이프라인 쪽 책임이며 이 문서의 범위가 아니다.

---

## 2. recovery 를 자동으로 normal 로 라벨링하지 않는다

`baseline` 구간은 `state_label = normal` 로 사용할 수 있다.

**`recovery` 전체를 자동으로 `normal` 로 라벨링하는 것은 금지한다.** recovery 초기에는
다음이 남아 있을 수 있다.

- 잔열 (thermal mass 가 식는 데 걸리는 시간)
- 잔류 분진 (공기 중 입자가 가라앉는 데 걸리는 시간)
- 전기적 settling (부하 제거 후 전류 안정화)

따라서 `recovery` 는 기본값으로 **`transition` / unlabeled 영역으로 보존**하고,
**실제 정상 복귀 기준을 만족한 이후 구간만** `state_label = normal` 로 확정한다.
그 기준의 정의와 판정은 annotation 단계에서 수행하며, 수집 시점에 추정해서 채우지 않는다.

---

## 3. intervention time 과 observed anomaly time 을 분리한다

**개입을 시작한 시각과 센서에 이상이 관측된 시각은 다르다.** 열은 늦게 오고, 분진은 확산에
시간이 걸리고, 전류는 즉시 반응한다. 이 둘을 하나의 필드로 합치면 나중에 분리할 수 없다.

`experiment.json` 에 최소 다음 네 필드를 둔다. 단위는 **master tick sequence** 다.

| 필드 | 의미 | 수집 시점 |
|---|---|---|
| `intervention_start_tick` | 조작자가 개입을 시작한 tick | 수집 시 기록 |
| `intervention_end_tick` | 조작자가 개입을 멈춘 tick | 수집 시 기록 |
| `observed_anomaly_onset_tick` | 센서에서 이상이 실제로 관측되기 시작한 tick | **null 허용** |
| `observed_recovery_tick` | 센서가 정상 범위로 복귀한 tick | **null 허용** |

`observed_*` 는 수집 시 `null` 로 두고 **annotation 단계에서 채운다.** 수집 중에 자동으로
추정해 넣지 않는다.

---

## 4. canonical trial 구성

```
baseline    90 s      tick   0 ..  89
anomaly    180 s      tick  90 .. 269
recovery    90 s      tick 270 .. 359
────────────────────────────────
total      360 s      tick   0 .. 359
```

master tick 은 1 Hz 이므로 tick 번호가 곧 경과 초다.

목적은 **30초 window 기준 trial 당 12 window 확보**다. FLIR automatic FFC 로 일부 window 가
invalid 되어도 충분한 유효 데이터가 남도록 잡은 길이다 (관측된 FFC 손실률은 30초 window
6개당 약 1개).

### 4a. 예열 (warm-up) — official trial 은 `--warmup-seconds 900` (2026-10-15)

BME680 가스 히터와 SCD30 은 수집기가 돌 때만 동작한다. 그래서 예열 없이 시작한 trial 은 처음 몇 분이
센서가 데워지는 과도 구간이고, 이 구간이 baseline 90 s 와 겹친다.

- 실측(`normal/trial_001`, 2026-10-15, 무인·소등 실험실, 개입 없음):
  - BME680 gas 저항 465 → 956 kΩ, 6분 뒤에도 상승 중
  - SCD30 온도 22.8 → 24.8 °C, 습도 46.2 → 41.6 %, CO₂ 655 → 718 ppm(약 3분 뒤 안정)
  - PM·NTC·열화상은 처음부터 안정
- `--warmup-seconds N` 은 trial 전에 센서를 N 초 돌린다.
  - 기록 위치는 `<trial>/warmup/`(scalars.csv, snapshots.jsonl, timing_report.json; 열화상 프레임은 저장하지 않음)이다. trial tick 에는 들어가지 않는다.
  - 순서: (ENTER 확인) → 예열 → preflight → 3 s countdown → trial. 예열 뒤에는 다시 묻지 않는다. 기다리는 동안 센서가 식기 때문이다.
  - 예열에서 쓰던 BME680 드라이버를 trial 이 그대로 이어 쓴다. 드라이버를 새로 열면 첫 gas 값이 튀고(3.75 MΩ) 약 −10 % 단차가 15 s 남는 것을 확인했다. 이어 쓰면 예열 끝과 trial 시작 사이 약 7 s 공백 때문에 약 −8 % 단차가 10 s 정도 남는다.
  - `experiment.json` 의 `warmup` 에 마지막 1분과 그 전 1분의 평균 차이(`drift_last_minute`)와 trial 시작까지 공백(`gap_to_trial_start_s`)을 남긴다. 기준값으로 합격/불합격을 판단하지 않는다.
- official trial 기본값은 900 s(15분)로 한다. 15분이 충분한지는 첫 장시간 예열 기록으로 다시 확인한다.

---

## 5. FLIR FFC 정책

**automatic FFC 를 유지한다.** 지금 manual mode 로 바꾸지 않는다.

```
frame_age_ms > 500                        ->  tick thermal invalid
30초 window 안에 thermal invalid tick 포함 ->  window quality invalid
```

- **raw data 는 삭제하지 않는다.** window 가 invalid 라는 것은 학습에서 제외한다는 뜻이며
  원본 기록은 분석용으로 남는다
- **stale frame 을 복제하거나 보간해서 정상 데이터처럼 만들지 않는다**
- FFC 손실이 실제로 dataset throughput 의 bottleneck 이 될 때 manual/scheduled FFC 를
  별도로 검토한다. 그 시점까지는 이 정책을 바꾸지 않는다

구현은 `jetson_deploy/sensors/snapshot.py` 의 `tick_quality()` / `window_quality()` 다.

### FFC invalidity 는 random missingness 가 아니다

2026-09-04 development baseline (normal 5 trial x 360 s, 60 window) 실측:

```
stale tick sequence     28~31 과 211~214 두 군데에만 몰림
trial 내 invalid window  window 0: 2/5    window 1: 4/5    window 7: 5/5
전체                     60 window 중 11 invalid (18.3 %), 사유는 flir_stale 뿐
```

FFC 위상이 camera open 기준으로 반복되기 때문에 **손실이 trial 시간축에 균등하게 흩어지지
않고 같은 구간에 계통적으로 몰린다.** window 7 은 5 trial 전부 손실됐다.

**anomaly experiment 를 설계할 때 반드시 고려한다.** intervention 구간이 그 위치와 겹치면
해당 구간이 통째로 학습에서 빠진다. 18.3 % 를 무작위 결측으로 가정하고 phase 배치를
정하면 안 된다.

이 관측 때문에 정책을 바꾸지는 않는다. **FFC manual mode 전환 금지, post-FFC exclusion
rule 추가 금지, interpolation 금지, stale frame 대체 금지.**

같은 baseline 에서 FLIR `max_c 50.66 C` / `min_c 15.23 C` outlier 가 관측됐다. 해당 tick
자체는 `age < 500 ms` 로 valid 였고, 인접한 FFC stale tick 때문에 같은 window 가 invalid
가 되어 결과적으로 제외됐다. **이 값을 새로운 automatic threshold 로 쓰지 않는다.**

---

## 6. 디렉터리 구조

```
dataset/
├── normal/
│   ├── trial_001/
│   └── trial_002/
├── overload/
│   └── trial_001/
├── thermal_abnormal/
│   └── trial_001/
└── dust/
    └── trial_001/
```

각 trial 디렉터리 내용:

```
experiment.json      실험 메타데이터 (이 문서가 정의하는 것)
metadata.json        collector 실행 설정
scalars.csv          tick 당 1행 평면 뷰
snapshots.jsonl      tick 당 1줄 전체 스냅샷
thermal_*.npz        30프레임 단위 열화상
timing_report.json   타이밍/품질 통계
zed/                 (선택) ZED 2i 보조 기록기 출력: zed.json, frames.csv, seg_*_left.npz (depth 는 설정 시에만)
warmup/              (--warmup-seconds 를 준 경우) 예열 기록: scalars.csv, snapshots.jsonl, timing_report.json, (선택) zed/
```

`zed/` 는 수집기가 아니라 별도 프로세스(`factory-zed`)가 같은 tick 기준으로 쓴다. 스위치가 꺼져 있었으면 없다.
형식과 정렬 규칙은 [`ZED_RECORDER.md`](ZED_RECORDER.md) 에 있다. ZED 는 모델 입력이 아니며, 수집기의 acceptance(통과 여부)에도 영향을 주지 않는다.

`dataset/` 은 실측 raw 이므로 **Git 에 커밋하지 않는다** (`.gitignore` 대상).

uplink 의 `delete_after_upload` 가 켜져 있으면, hub 에 올라가 양쪽에서 검증된 trial 은 Jetson 에서 지워진다.
- 그 자리에는 `UPLOADED_TO_HUB.json` 만 든 빈 폴더가 남는다. trial 번호가 재사용되지 않게 하기 위해서다.
- 원본은 hub 의 `raw/<device>/dataset/...` 이다. 자세한 조건은 `EDGE_HUB.md` §3e 에 있다.

---

## 7. `experiment.json` 필드

```
scenario_id                    normal | overload | thermal_abnormal | dust
trial_id                       trial_001 형식
severity_level                 0 | 1 | 2 | 3      (§1 ontology)
phase_ticks                    {baseline:[0,89], anomaly:[90,269], recovery:[270,359]}
intervention_start_tick        조작자 개입 시작
intervention_end_tick          조작자 개입 종료
observed_anomaly_onset_tick    null 허용, annotation 에서 채움
observed_recovery_tick         null 허용, annotation 에서 채움
start_time / end_time          UTC
operator_note                  자유 서술
equipment_condition            장비 상태 서술
collector_run_id               collector metadata 의 run_id
protocol                       {baseline_s:90, anomaly_s:180, recovery_s:90, total_s:360}
schema_version / git_commit_sha
quality_summary                유효/무효 window 수 (수집 직후 자동 기록)
```

**`state_label` 은 이 파일에 자동으로 기록하지 않는다.** phase 와 severity_level 로부터
label 을 유도하는 것은 annotation 단계의 명시적 작업이다 (§2 참조).

---

## 8. 센서 unit 편향 규칙

bring-up 중 SGP30 이 교체되어 serial 이 `000001B9391C` → `000001665DBF` 로 바뀐 사례가
있었다. **물리 센서 unit 이 scenario 와 상관되면 모델이 고장이 아니라 센서 개체를 학습한다.**

- 공식 anomaly dataset 은 **가능한 한 동일한 physical sensor set** 으로
  `normal` / `overload` / `thermal_abnormal` / `dust` 를 모두 수집한다
- 센서를 교체하면 **serial / identity 를 반드시 기록한다.** collector 가 실행마다
  `metadata.json` 의 `sensor_manifest` 에 자동 기록한다 (§9)
- **특정 scenario 와 특정 sensor unit 이 1:1 로 대응하지 않게 한다.** 예: `dust` trial 만
  새 SGP30 으로 수집하는 상황을 만들지 않는다
- 여러 unit 을 쓸 수밖에 없으면 **scenario 별로 균형 있게 배치**한다
- train / validation / test split 시 **physical sensor identity 에 의한 leakage** 를
  고려한다. 같은 unit 의 trial 이 train 과 test 로 갈리면 성능이 낙관적으로 편향될 수 있고,
  반대로 unit 이 scenario 와 완전히 겹치면 분류기가 unit 을 구분하는 것으로 충분해진다

---

## 9. 센서 identity 기록

collector 가 실행마다 `metadata.json` 의 `sensor_manifest` 에 **실제로 읽은 값만** 남긴다.

```
sensor_manifest.<sensor> = { bus, address, serial?, firmware?, chip_id?, ... }
```

**없는 serial 을 만들어내지 않는다.** 장치가 unique serial 을 제공하지 않으면 그 키는
아예 나타나지 않는다 (ADS1115 가 그런 경우다).

역할 분리:

| 위치 | 의미 |
|---|---|
| `metadata.json` 의 `sensor_manifest` | **run 시작 당시의 physical inventory** |
| `timing_report.json` 의 `sgp30.sessions[]` | **runtime initialization history** (session 별 `iaq_init` 기록) |

---

## 10. Sensor profile — `jetson_factory_v1_2026`

2026 공식 dataset 의 sensor configuration 을 profile 로 고정한다.

```
profile name:  jetson_factory_v1_2026
```

| 구분 | 센서 |
|---|---|
| **REQUIRED** | ADS1115 (NTC, CT1) · SPS30 · SCD30 · BME680 · FLIR |
| **DISABLED** | SGP30 |

**SGP30 이 없다는 이유로 official trial 을 거부하지 않는다.** 반대로 **REQUIRED 센서 중
하나라도 preflight 에서 실패하면 official trial 시작을 거부한다.**

SGP30 이 disabled 인 이유:

```
SUPPORTED_BY_CODE       = true      구현은 유지된다
HARDWARE_STABILITY      = unresolved
OFFICIAL_DATASET_ENABLED = false
```

세션 중 intermittent complete I2C disappearance 가 반복 관측되었고 원인이 확정되지
않았다 (`JETSON_ENVIRONMENT.md` §19). 2026 model input 에 포함되지 않고 2026 anomaly
scenario 에 필수도 아니므로 dataset 이 이 센서를 기다리지 않는다.

### disabled 의 의미 — intentional disable ≠ hardware error

`--disable-sgp30` 로 실행하면 SGP30 에 대해 다음을 **하지 않는다.**

```
I2C 0x58 접근        없음
iaq_init             없음
reconnect retry      없음
error count 증가      없음
```

기록은 `status = "disabled"` 이며 `reason = disabled_by_profile` 이 붙는다.
의도적 비활성과 하드웨어 오류를 혼동하지 않기 위한 구분이다.

### metadata 기록

```
sensor_profile     이 trial 이 의도한 sensor configuration
                     name / matches_profile_v1 / profile_v1_required_sensors
                     enabled_sensors / disabled_sensors[{sensor, reason}]
sensor_manifest    실제로 초기화·조회한 physical inventory (§9)
```

**둘을 혼동하지 않는다.** profile 은 의도, manifest 는 사실이다.

### preflight (v1)

trial 시작 전에 REQUIRED 센서가 기대 주소에서 기대 identity 로 응답하는지 확인한 뒤
acquisition 을 시작한다.

| 센서 | 확인 대상 | v1 필수 |
|---|---|---|
| ADS1115 / NTC / CT1 | `/dev/i2c-7` `0x48` 응답 | **필수** |
| SPS30 | `/dev/i2c-1` `0x69` + serial | **필수** |
| SCD30 | `/dev/i2c-1` `0x61` + serial | **필수** |
| BME680 | `/dev/i2c-7` `0x77` + chip_id / variant_id | **필수** |
| FLIR | `/dev/video0` + USB serial | **필수** |
| SGP30 | — | **NOT REQUIRED / DISABLED** |

gate 는 `12_run_trial.py` 에서 구현할 예정이며 **이 문서 시점에는 구현되지 않았다.**

`sensor_manifest` 는 run 시작 시점 inventory 이므로 실행 중간에 복귀한 센서의 identity 는
manifest 에 남지 않는다(§9). official trial 은 중간 복귀에 의존하지 않는다.

### profile 은 변경될 수 있다

```
v1_2026     SGP30 disabled
future v2   새로운 VOC/NOx 센서가 추가될 수 있다
```

**아직 특정 replacement 가 검증된 것은 없다.** 후보 검토는 §11 을 본다.

---

## 11. 향후 센서 (별도 hardware task)

SGP30 replacement 는 별도 hardware task 로 남긴다. 후보는 **SGP40 / SGP41 세대**다.

**아직 package 선정도, 주문도, integration 도 하지 않았다. 검증된 사실이 아니다.**

선정 기준으로 기록해 둘 것: 현재 시스템에는 이미

```
SCD30    real CO2
BME680   broad gas / context
```

가 있으므로, 신규 gas 센서는 **기존 신호를 단순 중복하기보다 VOC / NOx 같은 새로운
information axis** 를 우선 검토한다.

---

## 12. `12_run_trial.py` — trial 러너

### 안전 경계

**이 프로그램은 이상상태를 만들거나 제어하지 않는다.** mains switching, 전기 부하 제어,
히터 제어, 팬 정지, 분진 발생기 제어, 릴레이, 액추에이터가 코드에 **존재하지 않는다.**
담당 범위는 **DATA ACQUISITION + EXPERIMENT ORCHESTRATION** 뿐이며, 실제 개입은 별도의
안전한 테스트베드와 작업자 절차의 책임이다.

센서 드라이버를 새로 구현하지 않는다. 검증된 `jetson_deploy/sensors/` 의 `SensorCollector`
를 **preflight 까지 포함해 그대로 재사용**하므로 같은 센서를 두 객체가 동시에 소유하지 않는다.
파일 기록도 `sensors.collector.write_run()` 하나를 `11_collect_sensors.py` 와 공유한다.

### 사용법

```bash
# official trial (canonical 90/180/90, 15분 예열 후 시작)
./jetson_deploy/run_python.sh jetson_deploy/scripts/12_run_trial.py \
    --scenario dust --severity 2 --warmup-seconds 900 --operator-note "..." --equipment-condition "..."

# normal control trial
./jetson_deploy/run_python.sh jetson_deploy/scripts/12_run_trial.py \
    --scenario normal --severity 0 --warmup-seconds 900

# test mode (official dataset 에 섞이지 않음)
./jetson_deploy/run_python.sh jetson_deploy/scripts/12_run_trial.py \
    --scenario normal --severity 0 --duration 30 --test-mode --yes

# 하드웨어 없이 결정적 검증
./jetson_deploy/run_python.sh jetson_deploy/scripts/12_run_trial.py --self-test
```

| 옵션 | 의미 |
|---|---|
| `--scenario` | `normal` / `overload` / `thermal_abnormal` / `dust` 만 허용 |
| `--severity` | `0..3`. `normal` 은 반드시 0, 그 외는 1~3 |
| `--dataset-root` | 기본 `dataset/` |
| `--operator-note` / `--equipment-condition` | 자유 서술 |
| `--save-ct-raw` / `--no-thermal-save` | collector 와 동일 |
| `--baseline-seconds` / `--anomaly-seconds` / `--recovery-seconds` | override. 사용 시 `protocol_compliant = false` |
| `--duration` | `normal` 전용 총 길이 override |
| `--environment` | 수집 장소 자유 서술 (`office_desk_bench`, `robot_cell_a`). 기록만 하고 해석하지 않는다 |
| `--asserted-state` | 운영자가 **run 전체**에 대해 단언하는 상태. 현재 `normal` 만 허용하며 `--scenario normal` 전용. `--assertion-basis` 필수 |
| `--assertion-basis` | 그 단언의 근거 (사람이 작성) |
| `--warmup-seconds` | trial 전 예열 초. 0(기본) 또는 120 이상. official 은 900. §4a |
| `--test-mode` | `dataset/_smoke/` 로 격리 |
| `--yes` | ENTER 확인 생략 (countdown 은 유지). 비대화형 실행용 |
| `--self-test` | 하드웨어 없는 결정적 검증 |

### preflight gate

**PASS 전에는 절대 acquisition 을 시작하지 않는다.** REQUIRED 가 하나라도 실패하면
`status = "preflight_failed"` 로 남기고 non-zero 로 종료하며 360초 수집을 시작하지 않는다.
`i2cdetect` scan 을 쓰지 않고 검증된 driver/protocol 경로만 사용한다.

```
PREFLIGHT
  ADS1115      PASS      /dev/i2c-7 0x48 config=0x04e3
  NTC          PASS      A2 25.04 C, R 9983 ohm
  CT1          PASS      431 samples @ 861.67 SPS, vrms 3.494e-05 V
  SPS30        PASS      /dev/i2c-1 0x69 serial=... fw=(2, 3)
  SCD30        PASS      /dev/i2c-1 0x61 serial=... fw=(3, 66)
  BME680       PASS      /dev/i2c-7 0x77 chip_id=0x61 variant_id=0x00
  FLIR         PASS      /dev/video0 shape=(120, 160) serial=...
  SGP30        DISABLED  disabled_by_profile: hardware_stability_unresolved
  PROFILE:  jetson_factory_v1_2026
  RESULT:   PASS
```

**sensor identity freeze**: preflight PASS 시점의 `sensor_profile` 과 `sensor_manifest` 를
`experiment.json` 에 복사한다. unique serial 이 없는 부품은 만들어내지 않는다.

### operator UX

preflight PASS 후 바로 시작하지 않는다. scenario / severity / trial id / duration /
sensor profile / output directory 를 보여주고 **ENTER 확인** 을 받은 뒤 `3 → 2 → 1 → START`
countdown 후 수집을 시작한다.

anomaly scenario 는 phase 경계 5초 전에 경고하고 경계에서 알린다 (terminal bell 포함).

```
T-5 sec: ANOMALY PHASE IN 5 SECONDS
=== ANOMALY PHASE START ===  tick 90
=== RECOVERY PHASE START ===  tick 270
```

**이 안내는 acquisition 을 멈추지 않고 입력을 기다리지도 않는다.** phase 전환은 monotonic
timeline 대로 자동 진행한다.

### status state machine

```
created -> preflight_failed
created -> ready -> running -> completed | aborted | failed
created -> warming_up -> (예열 실패) failed | (Ctrl+C) aborted
created -> warming_up -> ready -> running -> ...      (--warmup-seconds 를 준 경우; 그 뒤는 위와 같다)
```

상태 전환마다 **atomic write** 한다 (temp file → `fsync` → `os.replace`). 실험 도중 crash 가
나도 마지막 상태가 남는다.

### official vs test mode

```
official   dataset/<scenario>/trial_NNN/        scenario 별 번호 증가, 재사용·덮어쓰기 없음
test       dataset/_smoke/<scenario>_<RUN_ID>/  official 디렉터리에 들어가지 않음
```

개발 테스트가 official dataset 에 섞이지 않도록 `--test-mode` 를 반드시 쓴다.

### partial / failed trial

`Ctrl+C` 나 실행 중 실패 시 **trial 디렉터리를 삭제하지 않는다.** `status` 를 `aborted`
또는 `failed` 로 남기고 부분 파일을 보존한다. 그 trial 은 official completed count 에
포함하지 않으며, 다시 실행하면 **새 `trial_NNN` 을 만든다 — 기존 번호를 재사용하지 않는다.**

### acceptance

official completed trial 의 최소 조건은 expected tick count 충족, missed master tick 0,
REQUIRED 센서의 fatal absence 없음, writer drop/error 0 이다. **FFC 로 인한 window invalid 는
trial 자체를 실패로 만들지 않으며** quality summary 에 정확히 기록된다.

### operator_annotation — 사람의 단언은 기록하되 label 이 아니다

`--asserted-state` / `--environment` / `--assertion-basis` 는 `experiment.json` 의
`operator_annotation` 블록에 근거·작성자·시각과 함께 저장된다. 이것은 **사람이 수집 전에 한 단언**이며
데이터에서 유도한 값이 아니다. 따라서 다음이 성립한다.

- 러너는 여전히 `state_label` 을 만들지 않는다. `observed_*` 는 후속 annotation 단계의 책임이다(§3)
- `operator_annotation` 이 있다고 해서 그 trial 이 학습 데이터가 되는 것은 아니다. annotation 단계가
  받아들일지 판단하고, **환경이 배포 환경과 일치해야** 채택된 label 을 학습에 쓸 수 있다
  (사무실 bench 데이터는 §15 대로 현장 데이터가 아니다)
- 이상 시나리오에는 쓸 수 없다. 이상을 유도하면 run 중간에 상태가 바뀌고 그 시점은 운영자가 미리 알 수 없다

### 학습 label 을 자동 생성하지 않는다

러너는 `state_label` 을 만들지 않는다. `phase` 는 실험 절차의 서술이고, tick 90 부터 dust,
tick 270 부터 normal 같은 label 을 자동 부여하지 않는다. `observed_anomaly_onset_tick` 과
`observed_recovery_tick` 은 `null` 로 시작하며 후속 annotation 단계의 책임이다 (§2, §3).

---

## 13. 유지되는 원칙

- **CT2 / CT3 / CT4 는 `disabled`** 로 기록한다. 0 으로 채우거나 CT1 을 복제하지 않는다.
  모델이 요구하는 8채널을 맞추는 것은 이후 ModelAdapter 의 책임이다
- **SGP30 / SCD30 / BME680 은 계속 저장한다.** 올해 모델 V1 에 쓰이지 않아도, 내년에 4~6번째
  이상상태를 정의할 때 이미 장기 축적된 정상/이상 환경 데이터가 남아 있게 된다.
  수집 계층을 모델 입력과 분리한 가장 큰 이득이 이것이다
- **오류의 치명도도 같은 경계를 따른다 (2026-09-28, D-026).** 모델 입력 센서
  (`ntc` `ct1` `sps30` `flir`) 의 첫 오류는 수집을 종료한다. context 센서
  (`scd30` `bme680` `sgp30`) 의 첫 오류는 **그 센서만 해당 run 동안 비활성**시키고
  (다시 polling 하지 않으므로 retry 가 아니다) 수집은 계속한다. 이후 모든 tick 은 그 센서를
  `status=error` 로 기록하고, `timing_report.json` 의 `context_sensor_failures` 와
  `failure_policy` 에 첫 오류가 영구 보존된다. 이름이 등록되지 않은 구성요소의 오류는 치명적이다
- **SCD30 예외 (2026-12-08, D-032).** SCD30 은 I2C 트랜잭션 약 7,000 회에 1 회 응답을 놓치고
  바로 다음 트랜잭션은 성공한다. 그래서 SCD30 오류는 기록만 하고 다음 polling(250 ms 후)에서 다시 읽으며,
  **연속 5 회** 실패해야 run 동안 비활성한다. 오류가 열린 동안의 tick 은 `status=error` 이고 값이 없다
  (이전 값을 채우지 않는다). 모든 오류(첫 오류는 전문, 최대 200 건 상세)와 복구 횟수는
  `timing_report.json` 의 `scd30_errors` 에 남는다. 다른 context 센서는 위 규칙 그대로다
- collector 는 **관측 사실만 기록한다.** 추정·보간·정규화·라벨 유도를 하지 않는다

---

## 14. CT1 은 현재 no-load noise floor 다

2026-09-04 development baseline 실측. ADS1115 PGA ±2.048 V, 16-bit -> 1 LSB = 62.5 uV:

```
no-load differential   약 +-1~2 LSB
vrms                   약 0.46~0.61 LSB   (2.90e-05 ~ 3.78e-05 V)
current_a_nominal      약 0.0196 A
clipping               0 tick
```

vrms 가 1 LSB 의 절반이다. 따라서 `current_a_nominal ~= 0.0196 A` 는 측정된 전류가 아니라
**ADC/analog noise floor 를 CT nominal 환산식에 통과시킨 값**이다. `std ~1.5e-04 A` 도 실제
전류 변동이 아니다.

다음을 하지 않는다.

- 0.0196 A 를 **정상 운전 전류로 문서화하지 않는다**
- **anomaly threshold 로 쓰지 않는다**
- **calibration 결과로 쓰지 않는다**

known-load 또는 실제 robot 운전 CT 데이터가 생기기 전까지 이 채널은
**CT1 no-load / noise-floor baseline** 으로만 취급한다.

hardware gain / PGA / burden 저항은 변경하지 않는다.

---

## 15. bench 데이터 — 현장 데이터가 아닌 장비 검증 데이터 (2026-09-18)

사무실 책상에서 수집하는 데이터는 감시 대상 장비의 정상 상태가 아니므로 **이상 탐지 모델의
학습·평가 데이터로 쓰지 않는다.** 정상 분포가 배포 환경과 다르면 one-class 기준이 성립하지
않고, AI Hub 4-class 의 과열 단계는 책상에서 만들 수 없다. 대신 아래 세 목적에 한정한 **bench
데이터**로 수집하며, 개발 baseline(§7)과 같은 방식으로 official 데이터셋과 격리한다.

```
실행       12_run_trial.py --scenario normal --severity 0 --test-mode [--duration N]
위치       dataset/_smoke/normal_<RUN_ID>/          (official 디렉터리에 들어가지 않는다)
식별       operator_note 가 아래 접두어로 시작한다. window builder 는
           --scan-dir dataset/_smoke --operator-note-prefix <접두어> 로 걸러낸다
```

| 접두어 | 목적 | 구도 | 분량 |
|---|---|---|---|
| `bench_soak` | 파이프라인 내구: tick 누락·jitter·FFC·센서 warm-up/stale·저장 지연 | 무관 (아무 구도) | `--duration 28800` 이상, 2~3회 |
| `bench_thermal_xcal` | FLIR 픽셀 온도 vs NTC 접촉 온도 대응 (관측만, 보정 상수는 만들지 않는다) | NTC 를 온도가 변하는 표면에 접촉, FLIR 가 같은 표면을 정면 30~50 cm 에서 관측 | canonical 360 s × 3~5회, 온도가 오르내리는 구간 |
| `bench_transition` | 탐지 파이프라인 end-to-end 반응 리허설 | 위 구도 + 사람이 조작하는 상태 변화(PC 부하, 창문 개방 등) | 조작 시각을 operator_note 에 **사람이** 기록. 자동 label 없음 |
| `bench_intervention` | 멀티센서 상태 정의의 반응 서명 확인 (`combustion` / `vapor_release` / `dust`) | 센서 묶음 주변 사무실 책상. 개입 방법은 `ANOMALY_STATES_MULTISENSOR.md` §8 | canonical 90/180/90, `--test-mode`. 현장 데이터 아님 |

원칙은 §13 그대로다. 가열·부하·팬 등을 제어하는 코드는 만들지 않고 **수동 조작 + 수동 기록**만
한다. CT1 은 §14 의 noise floor 상태로 남는다. bench 트라이얼은 `protocol_compliant` 와 무관하게
official completed count 에 포함하지 않으며, 서버 import 시 `smoke_trials` 로 분류된다.

2026-09-18 실행 기록:

```
normal_20260918T082429Z   bench_soak 8h 시도, tick ~200 에서 xcal 구도 전환을 위해 operator 중단 (aborted, 부분 파일 보존)
normal_20260918T082944Z / 083557Z / 084207Z   bench_thermal_xcal 1~3/3, canonical 360 s completed -> 관측만, 보정 불가 조건 (연구노트 #19 §7)
normal_20260918T120817Z   bench_soak 8h 시도 #2 — 1627 tick(27분) 에서 SCD30 I2C NACK 1회로 FAILED (stopped_on_error 설계대로). 정책 결정 O-112 (연구노트 #20 §4)
```

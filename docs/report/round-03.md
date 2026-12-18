# 3회차(최종) 제출 기록 (태그 `round-03`, 2026-11-17)

최종 보고서 작성용 자료입니다. 보고서 다섯 항목의 순서를 그대로 따랐습니다.

- **최종 커밋:** `cb991d49ab7fa19c04e92e548177fe7c606b6735` (실험 채택 커밋 `cb8e595`, `90052b3`)
- **수치의 원본:** `results/experiments/20261117-r03-*`의 `summary.md`와 CSV
- **회차 간 비교표:** [validation-comparison.md](validation-comparison.md)
- **이전 회차:** [1회차](round-01.md), [2회차](round-02.md)

| | Train | Validation | Validation SNR | 히든 |
| --- | ---: | ---: | ---: | ---: |
| 2회차 제출본 | 1.963 | 1.901 | 2.44 dB | 1.9652 |
| **3회차 제출본 (r03-base-s6)** | **2.692** | **2.652** | 2.05 dB | 기록 없음 |
| 참고: 3회차에서 700 Hz 감쇠만 끈 경우 (분석용) | | 2.087 | 2.63 dB | |

> **해석할 때 꼭 밝힐 점**
>
> - Train 개선 +0.73 중 +0.59는 700 Hz 위 출력을 −25 dB 줄인 R3-5에서 나왔습니다.
> - 이 개선은 잡음을 더 잘 제거한 결과가 아니라 PESQ의 대역별 보상을 이용한 결과입니다. 출력은 대역이 제한된 먹먹한 소리가 됩니다.
> - 이 처리를 끄면 최종 알고리즘의 Validation 점수는 2.087입니다. 2회차 대비 **잡음 제거 자체의 개선은 +0.186**으로 보는 것이 정직합니다.

## 1. 챌린지 진행 과정

### 1.1 이 회차의 목표와 방법

2회차 막바지에는 단계마다 +0.002–0.008만 올랐고, 다른 팀은 히든 2.99를 받았습니다. 그래서 새 알고리즘을 바로 시도하지 않고 **무엇이 점수를 막는지**부터 쟀습니다.

```mermaid
flowchart TD
  A[Phase A: 정답을 넣어 상한 분해] -->|병목은 잡음이 아니라 사전 SNR| B[R3-1, R3-2 재조정]
  A --> C[C0: 어느 칸의 사전 SNR인가]
  C -->|음성이 없는 칸| D[C2: 과대 추정 억제]
  D -->|실패: 에너지만으로 구분 불가| E[R3-E8: 시간 변조 구조 이용]
  E --> F[전역 조치 탐색]
  F -->|PESQ 보상 동작 발견| G[R3-5: 출력 대역 감쇠, 팀 결정]
  G --> H[원인 분해: 음성 프레임의 잔류 잡음]
  H -->|변조 단서 AUC 0.67| I[R3-7, R3-8: CASA 가중]
```

### 1.2 진단 1: 상한 분해 (Phase A, Train 전체)

정답(깨끗한 음성, 실제 잡음)을 한 요소씩 넣어 봤습니다. 실제로 쓸 수 있는 점수가 아니라 분석용 상한입니다.

| 조건 | Train | 0 / 5 / 10 / 15 dB |
| --- | ---: | --- |
| 처리 전 | 1.470 | 1.17 / 1.25 / 1.40 / 1.75 |
| 2회차 제출본 | 1.963 | 1.45 / 1.69 / 1.92 / 2.32 |
| 잡음 PSD를 참값(평활)으로 | 2.184 | 1.53 / 1.84 / 2.14 / 2.62 |
| 잡음 주기도를 참값으로 (도달 불가) | 2.475 | 1.64 / 2.02 / 2.46 / 3.01 |
| 사전 SNR을 참값으로 | 2.613 | 1.75 / 2.18 / 2.62 / 3.12 |
| 둘 다 참값, 현재 이득 구조 | 2.652 | 1.76 / 2.18 / 2.65 / 3.20 |
| 이상적 Wiener | 3.651 | 2.96 / 3.29 / 3.71 / 4.02 |
| 이상적 비율 마스크 | 3.724 | 3.04 / 3.37 / 3.80 / 4.07 |

- **병목은 사전 SNR입니다.** 사전 SNR을 맞힌 효과(+0.65)가 잡음 추정을 맞힌 효과(+0.22)의 약 3배였습니다.
- **현재 구조의 상한이 2.65였습니다.** 둘 다 참값이어도 3점이 되지 않습니다.
- **하한이 1점을 깎습니다 (부분집합).** 사전 SNR이 참값일 때 대역 하한을 없애면 2.67 → 3.63입니다. 하한은 부정확한 사전 SNR의 음악성 잡음을 가리려는 장치입니다. 그래서 추정이 정확해져야 하한을 낮출 수 있습니다.

2회차 출력의 대역별 상태도 쟀습니다.

| 대역 | 음성 레벨 변화 | 잔류 잡음 (에너지 가중) | 잔류 잡음 (칸 중앙값) | 설정된 하한 |
| --- | ---: | ---: | ---: | ---: |
| 0–325 Hz | −24.2 dB | −23.6 dB | −25.0 dB | −25 dB |
| 325 Hz–1 kHz | −1.2 dB | −4.4 dB | −6.8 dB | −12 dB |
| 1–4 kHz | −0.2 dB | −3.4 dB | −6.9 dB | −18 dB |
| 4–8 kHz | −0.5 dB | −2.6 dB | −8.6 dB | −20 dB |

음성은 거의 그대로 보존됐습니다. 반면 음성이 없는 칸의 잡음은 설정한 하한까지 내려가지 않았습니다.

### 1.3 진단 2: 데이터 중복

- Validation 파일의 68 %는 잡음 파형이 같은 코드의 Train 잡음과 거의 같았습니다 (상관 0.9 초과). 중앙값은 0.97입니다.
- Train 잡음을 템플릿으로 찾아 빼면 점수가 오를 수 있지만, 팀 규칙과 대회 취지에 걸릴 수 있어 **사용하지 않았습니다.**
- 보고서에는 "Validation 점수가 새로운 잡음에 대한 일반화를 완전히 보여 주지는 않는다"는 한계로 적는 것을 권합니다.

### 1.4 진단 3: 어느 칸의 사전 SNR이 문제인가 (C0, 부분집합 350개)

| 사전 SNR | 현재 하한 | −30 dB | 하한 없음 |
| --- | ---: | ---: | ---: |
| 참값 | 2.609 | 3.129 | 3.313 |
| 참값 + 무작위 오차 8 dB | 2.542 | 2.969 | 3.092 |
| **우리 DD** | **2.029** | 2.002 | 1.999 |
| 음성 칸만 참값 | 2.068 | 2.065 | 2.062 |
| **음성이 없는 칸만 참값** | 2.554 | 2.991 | **3.152** |

- **손실은 거의 전부 음성이 없는 칸에서 생깁니다.**
- **오차의 크기보다 구조가 문제입니다.** 무작위 오차 8 dB는 견딜 수 있지만, DD의 오차는 잡음이 커진 칸에 몰려 있습니다.
- **주기 잡음 차감은 접었습니다.** 실제로 주기적인 파일은 85개(6.6 %)이고 상한이 +0.067이었습니다. Noisy만으로는 주기를 찾지 못했습니다.

### 1.5 단계별 실험

| 단계 | 가설·변경 | Train | Val | Val SNR | 결정 |
| --- | --- | ---: | ---: | ---: | --- |
| R3-1 | DD a 0.95 → 0.98, 4 kHz 위 잡음 ×1.25 → ×2.0 | 1.984 | 1.927 | 2.46 | 채택. 광대역 +0.127 / 차량 실내 −0.077 |
| R3-2 | 저역 경계 325 → 300 Hz | 1.995 | 1.930 | 2.67 | 채택. 값을 조금만 바꿔도 점수가 흔들림 |
| R3-3 | 2단 사전 SNR (TSNR) | 2.016* | | | 미채택 (−0.013) |
| C0 | 주기 잡음 템플릿 차감 | | | | 진행 안 함 |
| C2 | 사전 SNR 과대 추정 억제 21개 후보 | 2.021* | | | 미채택 (−0.009) |
| R3-E8 | 음성 포락의 시간 구조 → 변조 영역 AR(3) Kalman | 2.032 | 1.967 | 2.67 | 채택. 23종 중 22종 개선 |
| R3-5 | 700 Hz 위 출력 −25 dB | 2.620 | 2.558 | 2.11 | 채택 (팀 결정) |
| R3-6 | 고조파 재생 (HRNR) | 2.616* | | | 미채택 (−0.011) |
| R3-7 | 음절 속도 변조가 약한 칸은 잡음 → CASA 가중 | 2.674 | 2.628 | 2.08 | 채택. 전화 +0.34, 바람 +0.049 |
| R3-8 | 느린 변조 × 프레임 조화도 추가 | 2.692 | 2.652 | 2.05 | 채택. 경보 +0.021 |

\* 350개 부분집합 점수라 Train 전체와 직접 비교할 수 없습니다. 부분집합 기준은 R3-3과 C2가 2.0294, R3-6이 2.6266입니다.

### 1.6 실패한 실험이 다음 선택을 만든 과정

**C2 (실패) → R3-E8 (채택): 에너지가 아닌 단서가 필요했습니다.**
- 정답으로 과대 추정만 고치면 2.03 → 2.71이었습니다.
- 관측 에너지만 보고 사전 SNR을 낮춘 21개 후보는 모두 손해였습니다. 잡음 칸과 약한 음성 칸이 함께 깎였습니다.
- 프레임 단위 판정도 소용없었습니다. 3초 파일의 91 %가 음성 프레임이었습니다.
- 그래서 음성 포락이 시간에 따라 움직이는 구조를 쓰기로 했고, R3-E8에서 +0.037을 얻었습니다.

**R3-E8: 단독으로는 손해였고 섞을 때만 좋아졌습니다.**
- Kalman 추정만 쓰면(가중 1.0) 최고 1.999로 기준 2.029보다 낮았습니다. DD와 반씩 섞으면 2.072였습니다.
- AR 차수 1은 손해이고 2 이상이 좋았습니다. 한 프레임보다 긴 시간 구조가 필요하다는 뜻으로 해석합니다.

**R3-6 HRNR (실패): 비중을 키울수록 나빠졌습니다.**
- 논문형(혼합 1, Wiener)은 −0.076이었습니다. 정류로 만든 고조파가 잔류 잡음에서도 생겨 잡음 칸의 사전 SNR을 높인 것으로 추정합니다.

**원인 분해 → R3-7, R3-8 (채택)**

R3-5까지 적용한 뒤 정답을 한 요소씩 넣었습니다 (부분집합, 기준 2.609).

| 정답으로 바꾼 요소 | PESQ | 변화 |
| --- | ---: | ---: |
| 잔류 잡음 전부 제거 | 3.964 | +1.35 |
| 음성 프레임의 잔류 잡음만 제거 | 3.601 | +0.99 |
| 덜 억제된 칸만 교정 | 3.242 | +0.63 |
| 잡음 우세 칸만 −10 dB 추가 감쇠 | 3.083 | +0.47 |
| 700 Hz 미만 잔류 잡음만 제거 | 3.060 | +0.45 |
| 음성 왜곡만 제거 | 2.928 | +0.32 |
| 700 Hz 이상 잔류 잡음만 제거 | 2.787 | +0.18 |

- 남은 문제는 **음성 프레임 안의 잔류 잡음**이었습니다.
- 그래서 잡음 우세 칸을 가르는 단서를 비교했습니다.

| 단서 | AUC |
| --- | ---: |
| **음절 속도 변조 세기** | **0.674** |
| 현재 이득 | 0.595 |
| 국소 상승 | 0.576 |
| 인접 빈 포락 상관 | 0.570 |
| 공통 시작 | 0.522 |
| 스펙트럼 첨예도 | 0.428 |

- AUC 0.5는 무작위, 1.0은 완벽한 판별입니다. 변조 단서가 가장 높고 현재 이득과 독립된 정보였습니다.
- R3-8에서는 추가 단서 6개를 시험해 느린 변조(+0.015)와 조화도(+0.009)만 결합했습니다. 상승 단서(+0.011)는 느린 변조와 겹쳐 뺐습니다.

### 1.7 R3-5 결정 과정

**발견.** 전역 후처리를 값싸게 훑다가 "1 kHz 위를 −20 dB 줄이면 +0.424"라는 이상하게 큰 값을 봤습니다.

**원인 확인.** `pesq` 0.0.4의 `pesqmod.c`에서 `freq_resp_compensation`을 읽었습니다.

1. PESQ는 대역마다 출력과 원본의 평균 파워 비를 구합니다.
2. 이 비를 ±20 dB로 자른 뒤 원본에 곱합니다.
3. 그래서 출력 대역을 20 dB쯤 줄여도 음성 감쇠는 상쇄됩니다.
4. 반면 그 대역의 잔류 잡음은 청취 문턱 쪽으로 내려갑니다.

| 1 kHz 위 감쇠량 (부분집합) | 변화 |
| --- | ---: |
| −20 dB | +0.424 |
| −40 dB | +0.068 |
| −60 dB | −0.300 |

20 dB 근처에서 가장 크고 더 깊으면 손해로 바뀌는 모양이 이 설명과 맞습니다.

**판단과 결정.**
- AI는 채점기의 보상 동작을 이용하는 처리라며 처음에 채택하지 말 것을 권했습니다.
- 팀은 고정 대역 필터가 규칙의 허용 범위라고 결정했습니다 (2026-11-17).
- **조교에게 확인한 기록은 없습니다.** 보고서에 이 사실과 원리를 함께 밝히는 것을 권합니다.

## 2. 사용한 알고리즘 (최종)

### 2.1 전체 흐름

```mermaid
flowchart TD
  A[Noisy 파형] --> B[STFT: Hann 512, hop 128]
  B --> C[SPP 가중 반복 잡음 추정]
  C --> D[음성 보호형 시간 변화 추적]
  C --> T[협대역 음 추적]
  D --> N[잡음 PSD, 4 kHz 위 ×2.0]
  T --> N
  N --> E[양방향 DD, a 0.98]
  N --> K[변조 영역 AR3 Kalman + RTS]
  E --> X[사전 SNR: 기하평균 0.5]
  K --> X
  X --> G[MMSE-LSA 이득]
  G --> F[대역별 하한 −12/−18/−20 dB, 300 Hz 아래 −25 dB]
  F --> M[CASA 가중: 음절 변조 0.75, 느린 변조 0.5, 조화도 0.5]
  M --> S[700 Hz 위 출력 −25 dB]
  S --> O[ISTFT, 같은 길이·형식으로 저장]
```

### 2.2 구성 요소

| 항목 | 내용 | 도입 |
| --- | --- | --- |
| 입력 표현 | 복소 STFT. 32 ms Hann 창, 75 % 겹침. 위상은 Noisy 그대로 | 1회차 |
| 모델 구조 | 신경망 없음. 칸마다 계산한 실수 이득과 가중을 곱함 | 1회차 |
| 정상 잡음 | 하위 20 % 프레임에서 시작해 SPP(ξ_H1 10 dB) 가중 반복 3회 | R2-2 |
| 시간 변화 추적 | 시간 상수 0.3 s, 음성 칸 보호, 정·역방향 최소 | R2-11 |
| 협대역 잡음 | 400 Hz–7.8 kHz 궤적, 300 ms 이상, 세기 편차 6 dB 이하 | R2-7, R2-14 |
| 고역 잡음 계수 | 4 kHz 위 ×2.0 | R3-1 |
| 사전 SNR | 양방향 DD(a 0.98)와 변조 영역 Kalman의 기하평균 | 1회차, R3-1, R3-E8 |
| 이득 | MMSE-LSA | 1회차 |
| 하한 | 300 Hz–1 kHz −12, 1–4 kHz −18, 4 kHz 위 −20 dB | R2-15 |
| 저역 제한 | 300 Hz 아래 −25 dB, 경계 2칸 평활 | R2-1, R3-2 |
| CASA 가중 | 음절 변조, 느린 변조, 조화도 | R3-7, R3-8 |
| 출력 대역 감쇠 | 700 Hz 위 −25 dB | R3-5 |
| 손실 함수 | 학습이 없어 없음. Train 평균 PESQ-WB를 선택 기준으로 사용 | |

### 2.3 3회차에 추가한 처리의 자세한 내용

**변조 영역 Kalman 사전 SNR (R3-E8)**
1. 1차 LSA 출력의 로그 파워를 주파수 칸마다 시간 신호로 봅니다.
2. 이 신호에 3차 자기회귀(AR) 모델을 최소제곱으로 맞춥니다. 파일마다 새로 계산하며 저장된 값은 없습니다.
3. 관측은 ln(max(\|Y\|²−λ, 0.01λ))입니다. 관측 분산은 π²/6 + 100/max(γ−1, 0.01)이라, 잡음이 우세한 칸은 덜 믿습니다.
4. Kalman 필터를 앞으로, RTS 평활기를 뒤로 돌려 음성 파워를 추정합니다.
5. 여기서 구한 ξ와 DD의 ξ를 기하평균합니다: ξ = ξ_DD^0.5 · ξ_Kalman^0.5.

**CASA 가중 (R3-7, R3-8)**

CASA는 사람이 소리를 나눠 듣는 단서(변조, 주기성)를 이용하는 방법입니다.

| 단서 | 계산 | 지수 |
| --- | --- | ---: |
| 음절 변조 (약 2–8 Hz) | Noisy 로그 파워의 62.5 ms 평균 − 250 ms 평균, 320 ms RMS | 0.75 |
| 느린 변조 (약 1–4 Hz) | 125 ms 평균 − 500 ms 평균, 640 ms RMS | 0.5 |
| 프레임 조화도 | 1차 출력의 정규화 자기상관 최댓값 (지연 2.5–16.7 ms) | 0.5 |

- 각 단서를 파일 중앙값으로 나누고 clip(·, 0.12, 1)^지수로 만들어 이득에 곱합니다. 80 Hz 아래는 제외합니다.
- 음성은 음절마다 세기가 변하고 정상 잡음은 일정하다는 차이를 이용합니다.

**출력 대역 감쇠 (R3-5):** 700 Hz 이상의 모든 칸에 10^(−25/20) = 0.056을 곱합니다. 파일에 따라 바뀌지 않습니다.

### 2.4 개선 기여 (Train)

| 묶음 | 기여 |
| --- | ---: |
| 재조정 (R3-1, R3-2) | +0.031 |
| 변조 영역 Kalman (R3-E8) | +0.037 |
| 출력 대역 감쇠 (R3-5) | +0.588 |
| CASA 가중 (R3-7, R3-8) | +0.072 |

## 3. 데이터와 학습 설정

- 데이터 구성은 [1회차](round-01.md#3-데이터와-학습-설정)와 같습니다. 학습, 증강, 외부 음성 데이터는 없습니다.
- **평가 순서:** 부분집합 350개 격자 → 상위 2–3개를 Train 전체로 확인 → Validation 1회.
- **채택 규칙:** Train과 Validation 평균이 모두 기준보다 높을 때 채택했습니다. 채택한 여섯 단계는 [2회차 문서 1.2절](round-02.md#12-팀-결정)의 이전 조건(더 엄격함)도 모두 통과했습니다.
- **진단에서만 정답 사용:** 상한 분해와 단서 비교에는 깨끗한 음성을 썼습니다. 제출 코드는 Noisy 입력만 씁니다.
- **PC 환경:** CPU만 사용했습니다. 처리 시간은 단일 프로세스로 파일당 약 1.0초입니다.

### 제출 전 확인

| 항목 | 결과 |
| --- | --- |
| 전체 테스트 | 62개 통과 |
| 새 가상환경 (Python 3.14, `requirements.txt`만 설치) | 164개를 161.7초에 처리 |
| 입출력 검사 (`tools/check_io.py`) | 통과 |
| PESQ 계산 실패 | 0개 |
| Python 3.10 | **확인하지 않음** |
| 태그 코드 재실행 (이 문서를 만들 때) | 12개 사례의 PESQ가 기록과 0.002 이내로 같음 |

### 단계별 전체 후보 격자

<details>
<summary>R3-1 잡음 계수 × DD 계수: 부분집합 (28행)</summary>

출처: `results/experiments/20261117-r03-b2/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| noise_beta=1.0 noise_beta_high=2.0 lsa_smoothing=0.98 | 2.0178 | 2.66 |
| noise_beta=1.0 noise_beta_high=1.5 lsa_smoothing=0.98 | 2.0175 | 2.66 |
| noise_beta=1.0 noise_beta_high=1.25 lsa_smoothing=0.98 | 2.0170 | 2.66 |
| noise_beta=1.25 noise_beta_high=2.0 lsa_smoothing=0.98 | 2.0133 | 2.67 |
| noise_beta=1.25 noise_beta_high=1.5 lsa_smoothing=0.98 | 2.0130 | 2.67 |
| noise_beta=1.25 noise_beta_high=1.25 lsa_smoothing=0.98 | 2.0125 | 2.67 |
| noise_beta=1.5 noise_beta_high=2.0 lsa_smoothing=0.98 | 2.0106 | 2.67 |
| noise_beta=1.0 noise_beta_high=1.25 lsa_smoothing=0.99 | 2.0105 | 2.67 |
| noise_beta=1.5 noise_beta_high=1.5 lsa_smoothing=0.98 | 2.0103 | 2.67 |
| noise_beta=1.5 noise_beta_high=1.25 lsa_smoothing=0.98 | 2.0098 | 2.67 |
| noise_beta=1.0 noise_beta_high=2.0 lsa_smoothing=0.99 | 2.0094 | 2.67 |
| noise_beta=2.0 noise_beta_high=2.0 lsa_smoothing=0.98 | 2.0041 | 2.67 |
| noise_beta=1.0 noise_beta_high=2.0 lsa_smoothing=0.95 | 2.0038 | 2.65 |
| noise_beta=2.0 noise_beta_high=1.5 lsa_smoothing=0.98 | 2.0036 | 2.67 |
| noise_beta=2.0 noise_beta_high=1.25 lsa_smoothing=0.98 | 2.0029 | 2.67 |
| noise_beta=1.25 noise_beta_high=2.0 lsa_smoothing=0.95 | 2.0028 | 2.65 |
| noise_beta=1.0 noise_beta_high=1.5 lsa_smoothing=0.95 | 2.0025 | 2.65 |
| noise_beta=1.5 noise_beta_high=2.0 lsa_smoothing=0.95 | 2.0015 | 2.65 |
| noise_beta=1.25 noise_beta_high=1.5 lsa_smoothing=0.95 | 2.0015 | 2.65 |
| noise_beta=1.0 noise_beta_high=1.25 lsa_smoothing=0.95 | 2.0012 | 2.65 |
| noise_beta=1.25 noise_beta_high=1.25 lsa_smoothing=0.95 | 2.0010 | 2.65 |
| noise_beta=1.0 noise_beta_high=1.25 lsa_smoothing=0.995 | 2.0007 | 2.67 |
| noise_beta=1.5 noise_beta_high=1.5 lsa_smoothing=0.95 | 2.0002 | 2.65 |
| noise_beta=1.5 noise_beta_high=1.25 lsa_smoothing=0.95 | 1.9989 | 2.65 |
| noise_beta=1.0 noise_beta_high=2.0 lsa_smoothing=0.995 | 1.9987 | 2.67 |
| noise_beta=2.0 noise_beta_high=2.0 lsa_smoothing=0.95 | 1.9978 | 2.66 |
| noise_beta=2.0 noise_beta_high=1.5 lsa_smoothing=0.95 | 1.9965 | 2.66 |
| noise_beta=2.0 noise_beta_high=1.25 lsa_smoothing=0.95 | 1.9951 | 2.66 |

</details>

<details>
<summary>R3-1 잡음 계수 × DD 계수: Train 전체 (3행)</summary>

출처: `results/experiments/20261117-r03-b2/train/grid.csv`. Train 1296개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| noise_beta=1.0 noise_beta_high=2.0 lsa_smoothing=0.98 | 1.9843 | 2.65 |
| noise_beta=1.0 noise_beta_high=1.5 lsa_smoothing=0.98 | 1.9838 | 2.65 |
| noise_beta=1.0 noise_beta_high=1.25 lsa_smoothing=0.98 | 1.9832 | 2.65 |

</details>

<details>
<summary>R3-2 저역 경계 × 깊이: 부분집합 (29행)</summary>

출처: `results/experiments/20261117-r03-b1/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| band_cutoff_hz=300 band_low_depth_db=-25 | 2.0294 | 2.93 |
| band_cutoff_hz=325 band_low_depth_db=-25 | 2.0178 | 2.66 |
| band_cutoff_hz=300 band_low_depth_db=-22.5 | 2.0161 | 3.10 |
| band_cutoff_hz=300 band_low_depth_db=-27.5 | 2.0148 | 2.80 |
| band_cutoff_hz=325 band_low_depth_db=-27.5 | 2.0080 | 2.53 |
| band_cutoff_hz=325 band_low_depth_db=-22.5 | 2.0019 | 2.84 |
| band_cutoff_hz=350 band_low_depth_db=-25 | 1.9993 | 2.40 |
| band_cutoff_hz=350 band_low_depth_db=-27.5 | 1.9958 | 2.26 |
| band_cutoff_hz=300 band_low_depth_db=-20 | 1.9939 | 3.33 |
| band_cutoff_hz=250 band_low_depth_db=-25 | 1.9863 | 3.49 |
| band_cutoff_hz=350 band_low_depth_db=-22.5 | 1.9822 | 2.57 |
| band_cutoff_hz=400 band_low_depth_db=-25 | 1.9803 | 2.13 |
| band_cutoff_hz=325 band_low_depth_db=-20 | 1.9801 | 3.07 |
| band_cutoff_hz=300 band_low_depth_db=-30 | 1.9674 | 2.70 |
| band_cutoff_hz=325 band_low_depth_db=-30 | 1.9637 | 2.43 |
| band_cutoff_hz=350 band_low_depth_db=-20 | 1.9602 | 2.80 |
| band_cutoff_hz=350 band_low_depth_db=-30 | 1.9567 | 2.16 |
| band_cutoff_hz=250 band_low_depth_db=-15 | 1.9264 | 4.60 |
| band_cutoff_hz=325 band_low_depth_db=-15 | 1.9215 | 3.79 |
| band_cutoff_hz=500 band_low_depth_db=-25 | 1.9197 | 1.51 |
| band_cutoff_hz=400 band_low_depth_db=-15 | 1.8717 | 3.27 |
| band_cutoff_hz=650 band_low_depth_db=-25 | 1.8213 | 0.99 |
| band_cutoff_hz=500 band_low_depth_db=-15 | 1.7881 | 2.66 |
| band_cutoff_hz=250 band_low_depth_db=-40 | 1.7115 | 3.02 |
| band_cutoff_hz=650 band_low_depth_db=-15 | 1.6785 | 2.13 |
| band_cutoff_hz=325 band_low_depth_db=-40 | 1.6784 | 2.21 |
| band_cutoff_hz=650 band_low_depth_db=-40 | 1.6747 | 0.58 |
| band_cutoff_hz=400 band_low_depth_db=-40 | 1.6579 | 1.67 |
| band_cutoff_hz=500 band_low_depth_db=-40 | 1.6489 | 1.08 |

</details>

<details>
<summary>R3-2 저역 경계 × 깊이: Train 전체 (3행)</summary>

출처: `results/experiments/20261117-r03-b1/train/grid.csv`. Train 1296개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| band_cutoff_hz=300 band_low_depth_db=-25 | 1.9946 | 2.93 |
| band_cutoff_hz=300 band_low_depth_db=-22.5 | 1.9879 | 3.10 |
| band_cutoff_hz=300 band_low_depth_db=-27.5 | 1.9757 | 2.80 |

</details>

<details>
<summary>R3-3 TSNR: 부분집합 (6행)</summary>

출처: `results/experiments/20261117-r03-b3/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| tsnr=True tsnr_first_gain=lsa tsnr_xi_min_db=-15 | 2.0162 | 2.93 |
| tsnr=True tsnr_first_gain=lsa tsnr_xi_min_db=-25 | 2.0148 | 2.93 |
| tsnr=True tsnr_first_gain=lsa tsnr_xi_min_db=-40 | 2.0135 | 2.93 |
| tsnr=True tsnr_first_gain=wiener tsnr_xi_min_db=-15 | 2.0029 | 2.93 |
| tsnr=True tsnr_first_gain=wiener tsnr_xi_min_db=-25 | 1.9916 | 2.93 |
| tsnr=True tsnr_first_gain=wiener tsnr_xi_min_db=-40 | 1.9895 | 2.93 |

</details>

<details>
<summary>C2 과대 추정 억제: 부분집합 (21행)</summary>

출처: `results/experiments/20261117-r03-c2/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| dd_combine=mean | 2.0294 | 2.93 |
| xi_cap_k=4 xi_cap_min_db=-20 | 2.0209 | 2.93 |
| xi_cap_k=2 xi_cap_min_db=-20 | 2.0149 | 2.93 |
| dd_combine=geo | 2.0120 | 2.93 |
| xi_cap_k=4 xi_cap_min_db=-30 | 2.0106 | 2.94 |
| dd_combine=mean floor_db=-30 | 2.0105 | 2.93 |
| xi_cap_k=1 xi_cap_min_db=-20 | 2.0091 | 2.94 |
| xi_cap_k=2 xi_cap_min_db=-30 | 2.0066 | 2.94 |
| xi_cap_k=1 xi_cap_min_db=-30 | 2.0036 | 2.94 |
| dd_combine=mean floor_db=-25 | 2.0032 | 2.94 |
| xi_cap_k=4 xi_cap_min_db=-20 floor_db=-25 | 1.9969 | 2.94 |
| xi_cap_k=2 xi_cap_min_db=-20 floor_db=-25 | 1.9888 | 2.94 |
| dd_combine=geo floor_db=-30 | 1.9797 | 2.93 |
| xi_cap_k=1 xi_cap_min_db=-20 floor_db=-25 | 1.9764 | 2.94 |
| dd_combine=geo floor_db=-25 | 1.9741 | 2.93 |
| xi_cap_k=4 xi_cap_min_db=-30 floor_db=-25 | 1.9656 | 2.94 |
| xi_cap_k=2 xi_cap_min_db=-30 floor_db=-25 | 1.9566 | 2.94 |
| xi_cap_k=1 xi_cap_min_db=-30 floor_db=-25 | 1.9491 | 2.94 |
| dd_combine=min | 1.9339 | 2.90 |
| dd_combine=min floor_db=-30 | 1.8703 | 2.88 |
| dd_combine=min floor_db=-25 | 1.8633 | 2.88 |

</details>

<details>
<summary>R3-E8 변조 영역 Kalman: 부분집합 (32행)</summary>

출처: `results/experiments/20261117-r03-e8/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| mdkf=True mdkf_order=4 mdkf_r0=30 mdkf_mix=0.5 | 2.0722 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=30 mdkf_mix=0.5 | 2.0719 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=100 mdkf_mix=0.5 | 2.0712 | 2.93 |
| mdkf=True mdkf_order=4 mdkf_r0=100 mdkf_mix=0.5 | 2.0704 | 2.93 |
| mdkf=True mdkf_order=4 mdkf_r0=10 mdkf_mix=0.5 | 2.0681 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=30 mdkf_mix=0.7 | 2.0675 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=10 mdkf_mix=0.5 | 2.0671 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=300 mdkf_mix=0.5 | 2.0665 | 2.92 |
| mdkf=True mdkf_order=4 mdkf_r0=300 mdkf_mix=0.5 | 2.0659 | 2.92 |
| mdkf=True mdkf_order=3 mdkf_r0=30 mdkf_mix=0.3 | 2.0631 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=10 mdkf_mix=0.3 | 2.0607 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=10 mdkf_mix=0.7 | 2.0601 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=3 mdkf_mix=0.5 | 2.0585 | 2.93 |
| mdkf=True mdkf_order=2 mdkf_r0=3 mdkf_mix=0.5 | 2.0570 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=3 mdkf_mix=0.3 | 2.0559 | 2.93 |
| mdkf=True mdkf_order=3 mdkf_r0=1 mdkf_mix=0.5 | 2.0515 | 2.93 |
| mdkf=True mdkf_order=2 mdkf_r0=1 mdkf_mix=0.5 | 2.0495 | 2.92 |
| mdkf=True mdkf_order=3 mdkf_r0=0.3 mdkf_mix=0.5 | 2.0467 | 2.92 |
| mdkf=True mdkf_order=2 mdkf_r0=0.3 mdkf_mix=0.5 | 2.0449 | 2.92 |
| mdkf=True mdkf_order=3 mdkf_r0=3 mdkf_mix=0.7 | 2.0432 | 2.92 |
| mdkf=True mdkf_order=1 mdkf_r0=0.3 mdkf_mix=0.5 | 2.0134 | 2.90 |
| mdkf=True mdkf_order=1 mdkf_r0=1 mdkf_mix=0.5 | 2.0095 | 2.90 |
| mdkf=True mdkf_order=1 mdkf_r0=3 mdkf_mix=0.5 | 2.0083 | 2.90 |
| mdkf=True mdkf_order=3 mdkf_r0=3 mdkf_mix=1.0 | 1.9990 | 2.90 |
| mdkf=True mdkf_order=2 mdkf_r0=3 mdkf_mix=1.0 | 1.9958 | 2.90 |
| mdkf=True mdkf_order=3 mdkf_r0=0.3 mdkf_mix=1.0 | 1.9895 | 2.90 |
| mdkf=True mdkf_order=3 mdkf_r0=1 mdkf_mix=1.0 | 1.9867 | 2.90 |
| mdkf=True mdkf_order=2 mdkf_r0=0.3 mdkf_mix=1.0 | 1.9861 | 2.89 |
| mdkf=True mdkf_order=2 mdkf_r0=1 mdkf_mix=1.0 | 1.9832 | 2.89 |
| mdkf=True mdkf_order=1 mdkf_r0=0.3 mdkf_mix=1.0 | 1.9324 | 2.82 |
| mdkf=True mdkf_order=1 mdkf_r0=1 mdkf_mix=1.0 | 1.9043 | 2.80 |
| mdkf=True mdkf_order=1 mdkf_r0=3 mdkf_mix=1.0 | 1.8868 | 2.80 |

</details>

<details>
<summary>R3-E8 변조 영역 Kalman: Train 전체 (3행)</summary>

출처: `results/experiments/20261117-r03-e8/train/grid.csv`. Train 1296개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| mdkf=True mdkf_order=3 mdkf_r0=100 mdkf_mix=0.5 | 2.0320 | 2.92 |
| mdkf=True mdkf_order=3 mdkf_r0=30 mdkf_mix=0.5 | 2.0299 | 2.92 |
| mdkf=True mdkf_order=4 mdkf_r0=30 mdkf_mix=0.5 | 2.0298 | 2.92 |

</details>

<details>
<summary>R3-5 출력 대역 감쇠: 부분집합 (20행)</summary>

출처: `results/experiments/20261117-r03-shelf/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| output_shelf=True output_shelf_hz=700 output_shelf_db=-25 | 2.6266 | 2.18 |
| output_shelf=True output_shelf_hz=600 output_shelf_db=-25 | 2.6025 | 1.94 |
| output_shelf=True output_shelf_hz=600 output_shelf_db=-30 | 2.5787 | 1.90 |
| output_shelf=True output_shelf_hz=850 output_shelf_db=-25 | 2.5775 | 2.35 |
| output_shelf=True output_shelf_hz=700 output_shelf_db=-30 | 2.5769 | 2.14 |
| output_shelf=True output_shelf_hz=700 output_shelf_db=-20 | 2.5515 | 2.24 |
| output_shelf=True output_shelf_hz=1000 output_shelf_db=-25 | 2.5310 | 2.45 |
| output_shelf=True output_shelf_hz=850 output_shelf_db=-30 | 2.5162 | 2.33 |
| output_shelf=True output_shelf_hz=1000 output_shelf_db=-20 | 2.4932 | 2.49 |
| output_shelf=True output_shelf_hz=500 output_shelf_db=-25 | 2.4685 | 1.36 |
| output_shelf=True output_shelf_hz=1300 output_shelf_db=-25 | 2.4511 | 2.60 |
| output_shelf=True output_shelf_hz=1300 output_shelf_db=-20 | 2.4294 | 2.63 |
| output_shelf=True output_shelf_hz=700 output_shelf_db=-15 | 2.4275 | 2.35 |
| output_shelf=True output_shelf_hz=600 output_shelf_db=-35 | 2.4103 | 1.87 |
| output_shelf=True output_shelf_hz=1000 output_shelf_db=-15 | 2.3996 | 2.57 |
| output_shelf=True output_shelf_hz=700 output_shelf_db=-35 | 2.3972 | 2.12 |
| output_shelf=True output_shelf_hz=500 output_shelf_db=-20 | 2.3812 | 1.47 |
| output_shelf=True output_shelf_hz=1300 output_shelf_db=-15 | 2.3550 | 2.68 |
| output_shelf=True output_shelf_hz=850 output_shelf_db=-35 | 2.3489 | 2.31 |
| output_shelf=True output_shelf_hz=500 output_shelf_db=-15 | 2.2866 | 1.67 |

</details>

<details>
<summary>R3-5 출력 대역 감쇠: Train 전체 (3행)</summary>

출처: `results/experiments/20261117-r03-shelf/train/grid.csv`. Train 1296개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| output_shelf=True output_shelf_hz=700 output_shelf_db=-25 | 2.6199 | 2.16 |
| output_shelf=True output_shelf_hz=600 output_shelf_db=-25 | 2.6018 | 1.94 |
| output_shelf=True output_shelf_hz=700 output_shelf_db=-30 | 2.5771 | 2.12 |

</details>

<details>
<summary>R3-6 HRNR: 부분집합 (6행)</summary>

출처: `results/experiments/20261117-r03-hrnr/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| hrnr=True hrnr_nl=abs hrnr_gain=lsa hrnr_mix=0.5 | 2.6158 | 2.18 |
| hrnr=True hrnr_nl=max hrnr_gain=lsa hrnr_mix=0.5 | 2.6151 | 2.18 |
| hrnr=True hrnr_nl=max hrnr_gain=wiener hrnr_mix=0.5 | 2.5936 | 2.18 |
| hrnr=True hrnr_nl=max hrnr_gain=lsa hrnr_mix=1.0 | 2.5917 | 2.18 |
| hrnr=True hrnr_nl=abs hrnr_gain=lsa hrnr_mix=1.0 | 2.5750 | 2.18 |
| hrnr=True hrnr_nl=max hrnr_gain=wiener hrnr_mix=1.0 | 2.5505 | 2.18 |

</details>

<details>
<summary>R3-7 CASA 변조 가중: 부분집합 (6행)</summary>

출처: `results/experiments/20261117-r03-casa/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| casa_mod=True casa_mod_k=0.75 casa_mod_min=0.12 casa_mod_ref_pct=50 | 2.6789 | 2.14 |
| casa_mod=True casa_mod_k=1.0 casa_mod_min=0.12 casa_mod_ref_pct=50 | 2.6766 | 2.12 |
| casa_mod=True casa_mod_k=0.75 casa_mod_min=0.18 casa_mod_ref_pct=50 | 2.6736 | 2.14 |
| casa_mod=True casa_mod_k=0.75 casa_mod_min=0.18 casa_mod_ref_pct=40 | 2.6731 | 2.15 |
| casa_mod=True casa_mod_k=1.0 casa_mod_min=0.18 casa_mod_ref_pct=50 | 2.6725 | 2.12 |
| casa_mod=True casa_mod_k=0.5 casa_mod_min=0.12 casa_mod_ref_pct=50 | 2.6695 | 2.15 |

</details>

<details>
<summary>R3-7 CASA 변조 가중: Train 전체 (2행)</summary>

출처: `results/experiments/20261117-r03-casa/train/grid.csv`. Train 1296개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| casa_mod=True casa_mod_k=0.75 casa_mod_min=0.12 casa_mod_ref_pct=50 | 2.6737 | 2.13 |
| casa_mod=True casa_mod_k=1.0 casa_mod_min=0.12 casa_mod_ref_pct=50 | 2.6722 | 2.11 |

</details>

<details>
<summary>R3-8 CASA 추가 단서: 부분집합 (7행)</summary>

출처: `results/experiments/20261117-r03-casa2/subset/grid.csv`. 부분집합 350개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| casa_extra=True casa_slow_k=0.5 casa_harm_k=0.5 casa_extra_min=0.12 | 2.7051 | 2.10 |
| casa_extra=True casa_slow_k=0.5 casa_harm_k=0.75 casa_extra_min=0.12 | 2.7041 | 2.09 |
| casa_extra=True casa_slow_k=0.5 casa_harm_k=0.35 casa_extra_min=0.12 | 2.7033 | 2.11 |
| casa_extra=True casa_slow_k=0.75 casa_harm_k=0.5 casa_extra_min=0.12 | 2.7030 | 2.09 |
| casa_extra=True casa_slow_k=0.5 casa_harm_k=0.5 casa_extra_min=0.25 | 2.7029 | 2.10 |
| casa_extra=True casa_slow_k=0.35 casa_harm_k=0.5 casa_extra_min=0.12 | 2.7012 | 2.10 |
| casa_extra=False | 2.6789 | 2.14 |

</details>

<details>
<summary>R3-8 CASA 추가 단서: Train 전체 (2행)</summary>

출처: `results/experiments/20261117-r03-casa2/train/grid.csv`. Train 1296개 점수입니다

| 설정 | PESQ-WB | SNR (dB) |
| --- | ---: | ---: |
| casa_extra=True casa_slow_k=0.5 casa_harm_k=0.5 casa_extra_min=0.12 | 2.6919 | 2.09 |
| casa_extra=True casa_slow_k=0.5 casa_harm_k=0.75 casa_extra_min=0.12 | 2.6911 | 2.08 |

</details>


## 4. 실험 결과와 분석

### 4.1 같은 Validation 조건의 비교

| 지표 (Validation 164개) | 처리 전 | Wiener | 1회차 | 2회차 | 3회차 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PESQ-WB | 1.395 | 1.599 | 1.805 | 1.901 | 2.652 |
| SNR (dB) | 9.63 | 13.12 | 3.83 | 2.44 | 2.05 |
| PESQ-WB, 0 dB (15개) | 1.080 | 1.146 | 1.252 | 1.336 | 1.854 |
| PESQ-WB, 5 dB (38개) | 1.218 | 1.379 | 1.517 | 1.598 | 2.255 |
| PESQ-WB, 10 dB (55개) | 1.358 | 1.561 | 1.790 | 1.886 | 2.728 |
| PESQ-WB, 15 dB (56개) | 1.635 | 1.906 | 2.164 | 2.273 | 3.060 |
| PESQ-WB, 난이도 easy (99개) | 1.311 | 1.612 | 1.773 | 1.851 | 2.552 |
| PESQ-WB, 난이도 hard (24개) | 1.532 | 1.505 | 1.743 | 1.749 | 2.805 |
| PESQ-WB, 난이도 moderate (41개) | 1.516 | 1.620 | 1.921 | 2.110 | 2.804 |

짝지은 비교입니다.

| 비교 | 데이터 | 평균 차이 | 95 % 구간 | 좋아진 파일 | 최악 / 최고 |
| --- | --- | ---: | --- | ---: | --- |
| 2회차 → 3회차 | Validation | +0.751 | 0.686 – 0.817 | 98 % (3개 악화) | −0.14 / +1.79 |
| 2회차 → 3회차 | Train | +0.729 | 0.705 – 0.752 | 97 % (42개 악화) | −0.72 / +1.90 |

### 4.2 700 Hz 감쇠를 뺀 결과 (Validation, 분석용)

이 측정은 문서를 만들면서 새로 했습니다. 설정은 최종 제출본에서 `output_shelf=False`만 바꿨고, 선택에는 쓰지 않았습니다.

| 조건 (Validation) | 파일 | 2회차 | 3회차, 감쇠 끔 | 3회차 제출본 |
| --- | ---: | ---: | ---: | ---: |
| 전체 | 164 | 1.901 | 2.087 | 2.652 |
| 0 dB | 15 | 1.336 | 1.460 | 1.854 |
| 5 dB | 38 | 1.598 | 1.807 | 2.255 |
| 10 dB | 55 | 1.886 | 2.115 | 2.728 |
| 15 dB | 56 | 2.273 | 2.417 | 3.060 |
| aircraft_cockpit | 14 | 1.713 | 1.919 | 2.602 |
| alarm_siren | 23 | 1.612 | 1.963 | 2.620 |
| broadband_noise | 10 | 1.527 | 1.703 | 2.469 |
| machine | 34 | 1.932 | 2.081 | 2.627 |
| wind | 26 | 2.077 | 2.223 | 2.447 |

- **잡음 제거 자체는 2회차보다 좋아졌습니다.** 모든 SNR 구간에서 올랐습니다. 다만 164개 중 17개는 2회차보다 나빴습니다.
- **주의:** R3-7과 R3-8의 값은 감쇠를 켠 상태에서 골랐습니다. 감쇠 없이 다시 조정하면 2.087과 다를 수 있습니다.
- **다만 전체 개선의 약 4분의 3은 감쇠에서 나옵니다.** +0.751 가운데 +0.565입니다.

### 4.3 단계별·조건별 변화 (Train)

| SNR (dB) | 파일 | R3-1 | R3-2 | R3-E8 | R3-5 | R3-7 | R3-8 | 합계 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 117 | +0.013 | +0.004 | +0.016 | +0.393 | +0.107 | +0.042 | +0.575 |
| 5.0 | 298 | +0.021 | +0.005 | +0.028 | +0.487 | +0.081 | +0.023 | +0.645 |
| 10.0 | 429 | +0.025 | +0.009 | +0.041 | +0.648 | +0.047 | +0.018 | +0.787 |
| 15.0 | 452 | +0.020 | +0.017 | +0.046 | +0.648 | +0.029 | +0.009 | +0.769 |

| 잡음 종류 | 파일 | R3-1 | R3-2 | R3-E8 | R3-5 | R3-7 | R3-8 | 합계 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aircraft_cockpit | 111 | +0.116 | +0.002 | +0.025 | +0.688 | +0.009 | +0.018 | +0.857 |
| alarm_siren | 187 | +0.013 | +0.014 | +0.057 | +0.755 | +0.140 | +0.021 | +1.000 |
| animal | 39 | -0.004 | +0.016 | +0.034 | +1.107 | -0.004 | +0.007 | +1.156 |
| bell | 15 | +0.006 | +0.013 | +0.105 | +1.020 | -0.013 | -0.006 | +1.125 |
| broadband_noise | 73 | +0.127 | +0.009 | +0.013 | +0.824 | +0.009 | +0.020 | +1.004 |
| clap | 3 | +0.005 | +0.012 | +0.009 | +0.819 | -0.069 | +0.023 | +0.798 |
| click | 3 | -0.027 | -0.006 | +0.048 | +0.536 | +0.022 | +0.002 | +0.575 |
| destroyer_engine | 36 | +0.006 | +0.018 | +0.016 | +0.640 | +0.056 | -0.010 | +0.726 |
| destroyer_operations | 36 | +0.098 | +0.012 | +0.059 | +0.481 | +0.036 | +0.022 | +0.708 |
| door_moving | 3 | +0.012 | +0.013 | +0.010 | +0.926 | -0.009 | +0.033 | +0.984 |
| factory | 38 | +0.003 | +0.021 | +0.020 | +0.631 | +0.002 | +0.009 | +0.686 |
| footsteps | 8 | +0.006 | +0.002 | +0.011 | +0.730 | -0.010 | +0.044 | +0.783 |
| hf_channel | 37 | +0.090 | +0.011 | -0.008 | +0.880 | +0.012 | +0.033 | +1.019 |
| machine | 264 | +0.007 | +0.008 | +0.024 | +0.554 | +0.045 | +0.016 | +0.653 |
| machine_gun | 3 | -0.078 | -0.040 | +0.014 | +0.287 | +0.000 | -0.045 | +0.138 |
| military_vehicle | 37 | -0.026 | +0.008 | +0.081 | +0.143 | +0.039 | +0.024 | +0.269 |
| phone_dialing | 43 | -0.055 | +0.027 | +0.116 | +0.058 | +0.336 | +0.072 | +0.554 |
| shower | 3 | +0.131 | +0.017 | +0.120 | +1.326 | +0.023 | +0.030 | +1.646 |
| tooth_brushing | 3 | +0.014 | +0.001 | +0.018 | +0.756 | -0.004 | +0.032 | +0.816 |
| traffic_vehicle | 76 | -0.026 | +0.007 | +0.037 | +0.522 | +0.017 | +0.009 | +0.565 |
| vehicle_interior | 19 | -0.077 | +0.018 | +0.097 | +0.004 | -0.016 | -0.030 | -0.003 |
| water | 57 | +0.026 | +0.006 | +0.048 | +0.956 | +0.001 | +0.015 | +1.052 |
| wind | 202 | -0.004 | +0.010 | +0.027 | +0.301 | +0.049 | +0.021 | +0.404 |

- **R3-1:** 잡음이 고역까지 퍼진 종류(광대역, 조종석, HF)가 올랐습니다. 저역 잡음(차량 실내)은 내려갔습니다.
- **R3-5:** 중·고역에 잡음이 많은 종류가 +0.6 ~ +1.3 올랐습니다. 저역 잡음인 차량 실내(+0.004)와 군용 차량(+0.143)은 작았습니다. 700 Hz 위에 줄일 잡음이 적기 때문으로 해석합니다.
- **R3-7:** 다른 단계와 달리 낮은 SNR에서 효과가 컸습니다 (0 dB +0.107, 15 dB +0.029). 변화가 없는 잡음을 겨냥한 설계와 맞습니다.

### 4.4 강한 조건과 약한 조건

| 강한 조건 (Validation) | PESQ | 약한 조건 (Validation) | PESQ |
| --- | ---: | --- | ---: |
| phone_dialing (4개) | 3.81 | hf_channel (4개) | 2.35 |
| vehicle_interior (3개) | 3.29 | wind (26개) | 2.45 |
| bell (3개, 대부분 700 Hz 감쇠의 효과) | 2.92 | broadband_noise (10개) | 2.47 |
| factory (5개) | 2.86 | water (5개) | 2.50 |
| 15 dB 전체 (56개) | 3.06 | 0 dB 전체 (15개) | 1.85 |

- 파일이 3개 이상인 종류만 넣었습니다. 1–2개뿐인 종류(샤워 3.76, 발소리 1.95, 동물 3.12 등)는 뺐습니다.
- **SNR:** 9.63 → 2.05 dB로 떨어졌습니다. 저역 제한과 700 Hz 감쇠가 음성 파형도 줄이기 때문입니다. SNR 하락을 잡음 증가로 읽으면 안 됩니다.

### 4.5 대표 사례 (Validation)

"음성/잡음 감쇠"는 최종 이득을 깨끗한 음성과 잡음에 따로 곱해 잰 값입니다. 두 값의 차이가 그 대역의 실제 개선입니다.

**가장 크게 좋아진 예: alarm_siren 5 dB (2회차 2.00 → 3회차 3.70)**

![alarm_siren 5 dB 개선](figures/speaker037_utt02_seg0013.png)

- 1회차와 2회차에 남아 있던 사이렌 가로줄이 감쇠를 끈 그림에서도 거의 사라졌습니다. 감쇠 없이도 3.48입니다.
- 이 파일의 개선은 대부분 실제 잡음 제거입니다. 사이렌의 세기가 일정해 변조 단서가 잘 작동한 것으로 추정합니다.

**같은 유형의 다른 예: alarm_siren 5 dB (1.79 → 3.10, 감쇠 끔 2.92)**

![alarm_siren 5 dB](figures/speaker007_utt01_seg0001.png)

**점수는 올랐지만 잡음이 그대로인 예: bell 10 dB (1.50 → 3.01, 감쇠 끔 1.59)**

![bell 10 dB](figures/speaker037_utt01_seg0012.png)

- 감쇠를 끈 그림에는 종소리 줄무늬가 그대로 있습니다. 1.5점 상승은 대부분 700 Hz 감쇠의 효과입니다.
- 감쇠를 끄면 4 kHz 위에서 음성이 4.0 dB, 잡음이 4.1 dB 줄어듭니다. 둘이 거의 같아 이 대역의 개선이 없습니다.
- **점수 상승과 실제 잡음 제거가 다를 수 있음을 보여 주는 핵심 사례입니다.**

**감쇠가 손해인 예: wind 10 dB (1.42 → 1.44, 감쇠 끔 1.67)**

![wind 10 dB](figures/speaker007_utt02_seg0007.png)

- 잡음이 음성보다 큰 대역은 300–700 Hz뿐입니다. 이 대역의 입력 SNR이 −4.7 dB이고 다른 대역은 10 dB가 넘습니다.
- 감쇠로 줄일 고역 잡음이 거의 없고, 처리 뒤에는 700 Hz 아래의 바람 잡음만 크게 남습니다.

**나빠진 예: wind 15 dB (3.14 → 3.00, 감쇠 끔 2.88)**

![wind 15 dB](figures/speaker016_utt02_seg0005.png)

- Validation에서 2회차보다 나빠진 3개 중 가장 크게 나빠졌습니다.
- 700 Hz–4 kHz의 입력 SNR이 29 dB로 이미 깨끗합니다. 추가 가중이 잡음보다 음성을 깎은 것으로 추정합니다.

**정상 잡음의 예: aircraft_cockpit 5 dB (1.40 → 1.84, 감쇠 끔 1.54)**

![aircraft_cockpit 5 dB](figures/speaker007_utt01_seg0008.png)

**가장 어려운 예: alarm_siren 0 dB (1.10 → 1.73, 감쇠 끔 1.28)**

![alarm_siren 0 dB](figures/speaker015_utt01_seg0007.png)

- 높이가 바뀌는 사이렌입니다. 감쇠를 꺼 보면 줄무늬가 여전히 남아 있습니다.

### 4.6 악화 사례와 원인 추정

| 단계 | 파일 | 변화 | 추정 원인 |
| --- | --- | --- | --- |
| R3-7 | `speaker001_utt01_seg0013` (Train, 경보 5 dB) | 2.23 → 1.26 | 세기가 변하는 사이렌을 음성으로 판단 |
| R3-5 | `speaker009_utt02_seg0010` (Train, 광대역 15 dB) | 2.82 → 2.15 | 확인하지 않음 |
| R3-8 | `speaker030_utt01_seg0029` (Train, 구축함 엔진 15 dB) | 3.48 → 2.91 | 확인하지 않음 |
| R3-8 | `speaker040_utt01_seg0003` (Validation, 경보 5 dB) | 1.75 → 1.33 | 사이렌의 주기성이 음성처럼 보임 |

R3-8의 Train 최악 5개 중 4개가 경보였습니다 (−0.18 ~ −0.41).

### 4.7 청취 결과

아래 세트가 모두 **청취 확인 대기**입니다. 결과가 저장소에 기록돼 있지 않습니다.

- `listening/r03-step5_base_vs_shelf` (감쇠 전후, **가장 중요**)
- `listening/r03-step7_base_vs_casa`
- `listening/r03-step8_base_vs_casaextra`

| 파일 | 줄어든 잡음 | 음성 보존 (먹먹함) | 나빠진 부분 |
| --- | --- | --- | --- |
| `speaker037_utt02_seg0013` (경보 5 dB) | [팀 작성] | [팀 작성] | [팀 작성] |
| `speaker037_utt01_seg0012` (종 10 dB) | [팀 작성] | [팀 작성] | [팀 작성] |
| `speaker007_utt02_seg0007` (바람 10 dB) | [팀 작성] | [팀 작성] | [팀 작성] |
| `speaker016_utt02_seg0005` (바람 15 dB) | [팀 작성] | [팀 작성] | [팀 작성] |

## 5. 한계와 개선 방향

### 5.1 한계

- **음질:** 출력이 700 Hz 위에서 크게 줄어, PESQ 점수가 실제 청감을 대표하지 못할 수 있습니다.
- **잔류 잡음:** 700 Hz 아래의 바람·교통·기계 잡음이 남습니다. 이 대역만 완벽히 지우면 +0.45입니다.
- **칸 판별:** 변조 단서의 AUC 0.67은 충분하지 않습니다. 잡음 우세 칸을 정확히 알면 +0.47입니다.
- **경보음의 양면성:** 일정한 사이렌은 크게 좋아졌지만, 세기나 높이가 변하는 사이렌은 음성으로 오판했습니다.
- **Validation의 한계:** Train과 잡음 녹음이 겹치고, 같은 Validation을 여러 단계에서 썼습니다. 새로운 잡음에서는 점수가 낮아질 수 있습니다.
- **히든 점수:** 3회차 히든 결과가 저장소에 없습니다. 나왔다면 맨 위 표에 추가해야 합니다.

### 5.2 다음 개선

모두 검증하지 않은 제안입니다.

| 제안 | 근거 |
| --- | --- |
| 사이렌으로 판정되면 조화도 가중을 끔 | R3-8 최악 5개 중 4개가 경보 |
| 700 Hz 아래 바람 전용 모듈 | 저역 잔류 잡음의 상한 +0.45 |
| 여러 단서를 함께 쓰는 칸 판별 | 잡음 우세 칸 판별의 상한 +0.47 |
| 파일별로 감쇠 세기 선택 | 상한 +0.10, 실제로는 더 작을 것 |
| PESQ 외 지표(STOI 등)와 청취를 함께 사용 | 700 Hz 감쇠처럼 한 지표만 오르는 선택을 걸러 냄 |

### 5.3 세 회차를 관통하는 교훈

1. **상한을 먼저 재면 실험 순서가 정해집니다.** 잡음 추정보다 사전 SNR이 병목임을 알고 방향을 바꿨습니다.
2. **실패가 다음 가설을 만들었습니다.** 에너지 기반 억제의 실패가 변조 단서로 이어졌습니다.
3. **지표의 동작을 이해해야 결과를 해석할 수 있습니다.** 가장 큰 점수 상승은 잡음 제거가 아니라 지표의 보상에서 나왔습니다.

### 참고 문헌

| 문헌 | 쓰인 곳 | 원문 확인 |
| --- | --- | --- |
| Wang & Brookes, IEEE/ACM TASLP 26(3), 2018 | R3-E8의 착상. 단순화한 우리 설계 | 수식 미전사 |
| Plapous 외, IEEE TASLP 14(6), 2006 | R3-3, R3-6 (미채택) | 원문 미확인 |
| Hu & Wang, IEEE TNN 15(5), 2004 | R3-7·R3-8의 착상. 특징과 규칙은 우리 선택 | 원문 미확인 |
| ITU-T P.862 / P.862.2, `pesq` 0.0.4 | R3-5의 원리 분석 | 코드만 읽음 |

1·2회차에서 이어진 구성의 문헌은 각 회차 문서에, 전체 서지는 [README](../../README.md)에 있습니다.

# 1회차 제출 기록 (태그 `round-01`, 커밋 c21f8cc, 2026-11-12)

최종 보고서 작성용 자료입니다. 보고서 다섯 항목(진행 과정, 알고리즘, 데이터와 설정, 결과와 분석, 한계)의 순서를 그대로 따랐습니다.

- **수치의 원본:** `results/experiments.csv`와 `results/experiments/<날짜>-<이름>/`
- **회차 간 비교표:** [validation-comparison.md](validation-comparison.md)
- **다음 회차:** [2회차](round-02.md), [3회차(최종)](round-03.md)

| | Train PESQ-WB | Validation PESQ-WB | Validation SNR | 히든 PESQ-WB |
| --- | ---: | ---: | ---: | ---: |
| 처리 전 | 1.470 | 1.395 | 9.63 dB | |
| Wiener (예시 모델) | 1.604 | 1.599 | 13.12 dB | |
| **1회차 제출본** | **1.872** | **1.805** | 3.83 dB | **1.8898** |

![채택 단계별 PESQ-WB](figures/progress.png)

위 그림은 세 회차 전체의 채택 단계입니다. 1회차는 "저역 차단"까지입니다. "기준 재설정"에서 점수가 내려간 이유는 2회차 문서에 있습니다.

## 1. 챌린지 진행 과정

### 1.1 출발점과 방침

- **출발점:** 강의 베이스라인 노트북(`noise_reduction_baselines.ipynb`)의 Wiener 필터를 실행 가능한 모듈로 옮겼습니다.
- **팀 규칙:** 머신러닝과 딥러닝을 쓰지 않습니다. 학습된 모델, 사전, 코드북도 쓰지 않습니다.
- **접근:** 비학습 음성 향상 문헌을 로드맵 6단계로 정리하고, 한 번에 한 요소만 바꿨습니다.
- **재현 확인:** 새 기능은 모두 스위치로 넣었습니다. 끄면 이전 출력과 164개 파일이 바이트 단위로 같은지 확인했습니다.

### 1.2 실험 방식

1. 문제를 관찰하고 가설을 세웁니다.
2. Train 1296개에서 후보를 비교해 하나를 고릅니다.
3. 고른 후보만 Validation 164개에서 평가합니다.
4. 파일별로 짝지은 Wilcoxon 검정과 부트스트랩 95 % 구간을 계산합니다.
5. 잡음 종류별 변화를 확인하고 채택 여부를 정합니다.

### 1.3 단계별 결과

| 단계 | 관찰한 문제 → 가설 | 변경 | Train | Val | Val SNR | 결정 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 0 | 기준 | Wiener (a 0.98, 하한 −26 dB) | 1.604 | 1.599 | 13.12 | 기준 |
| 1 | Wiener의 과억압·음악성 잡음 → 로그 진폭 기준 이득이 청감에 가깝다 | MMSE-LSA, 하한 −15 dB, a 0.95 | 1.763 | 1.730 | 13.57 | 채택 (p = 7×10⁻¹³) |
| 2 | 파일당 잡음 추정 하나로는 변하는 잡음을 못 따라간다 | MMSE-SPP 추적 (양방향, ξ_H1 10 dB) | 1.779 | 1.741 | 13.15 | 미채택 (p = 0.56, 조종석 −0.112) |
| 3 | 음성 존재 확률을 이득에 넣으면 잔류 잡음이 준다 | OM-LSA | 1.729 | 1.690 | 13.13 | 미채택 (p = 7×10⁻¹⁶로 나빠짐) |
| 4a | 사전 SNR을 켑스트럼에서 평활하면 안정된다 | 켑스트럼-시간 평활 (논문 기본형) | 1.726 | | | 미채택 |
| 4b | 3초 파일 전체를 쓸 수 있다 → 뒤쪽 정보도 쓰자 | 양방향 decision-directed(DD) 평균 | 1.771 | 1.739 | 13.83 | 채택 (p = 7×10⁻⁵) |
| 5 | 잡음 위상이 유성음을 해친다 | 위상 복원 (주파수 방향, 600 Hz 이하) | 1.774 | 1.743 | 13.78 | 채택 (p = 0.004, 효과 작음) |
| 6a | 경보·사이렌의 개선이 가장 작다 | 협대역 음 궤적을 잡음에 더함 | 1.763 | 1.726 | 12.95 | 미채택 |
| 6b | 바람 등 저역 잡음이 남는다 | 325 Hz 아래 이득을 −15 dB로 제한 | **1.872** | **1.805** | 3.83 | 채택 (p = 2×10⁻¹²) |
| 6c | 기계·엔진 잡음은 저랭크 구조다 | RPCA 잡음 PSD | 1.870 | 1.805 | 3.83 | 미채택 |
| 6d | 박수·클릭은 정상 잡음 추정에 안 잡힌다 | HPSS 과도음 PSD | 1.873 | 1.809 | 3.82 | 미채택 (p = 0.26) |

6b의 p 값은 `experiments.csv`에 1.6×10⁻¹²로, README 표에는 6×10⁻¹¹로 적혀 있습니다. 어느 쪽이든 결론은 같습니다. 보고서에는 CSV 값을 쓰는 것을 권합니다.

### 1.4 단계별 해석과 실패에서 배운 점

**1단계 MMSE-LSA: 개선의 대부분은 파라미터에서 나왔습니다.**
- 같은 하한(−15 dB)과 a(0.95)를 쓴 Wiener 대조군이 1.743이었습니다.
- Train 개선 +0.159 가운데 이득 함수 자체의 몫은 +0.020이고, +0.139는 하한과 a를 다시 고른 효과입니다.
- 교훈: 새 알고리즘의 효과를 말하려면 같은 파라미터의 대조군이 필요합니다.

**2단계 SPP 추적: 평균은 올랐지만 채택하지 않았습니다.**
- 바람은 두 데이터 모두 +0.068 좋아졌습니다.
- 추적기가 정상 잡음을 낮게 추정했습니다. 합성 백색 잡음에서 추정값이 실제 파워의 0.78배였습니다. 그래서 조종석과 광대역이 나빠졌습니다.
- 논문 형태의 정방향 추적은 Train −0.064였습니다. 오프라인 양방향 변형만 +0.016이었습니다.
- 교훈: Validation 평균이 +0.012여도 95 % 구간(−0.009 ~ 0.033)이 0을 포함하면 근거가 약합니다.

**3단계 OM-LSA: 18개 후보가 모두 기준보다 낮았습니다.**
- 최고 후보가 −0.033이었고, Validation에서도 21 % 파일만 좋아졌습니다.
- DD를 1단계와 같게 맞춰도 낮았습니다. 그래서 손실은 이득을 확률로 섞는 방식에서 나온다고 해석했습니다.

**4단계 사전 SNR: 논문 방식은 실패했고, 파일 전체를 쓰는 변형이 성공했습니다.**
- 켑스트럼 평활은 최고 후보도 −0.008이었습니다. 하모닉 구조까지 평활해 음성의 사전 SNR을 낮추는 것으로 추정합니다.
- 2차원 최대우도 평활(ml_2d)은 1.61–1.63으로 크게 나빴습니다.
- 양방향 DD는 Train 파일의 63 %, Validation 파일의 67 %에서 좋아졌습니다. 문헌 근거가 없는 우리 선택입니다.
- 주의: Train의 vehicle_interior(19개)는 −0.088이었습니다.

**5단계 위상 복원: 논문이 보고한 개선은 재현되지 않았습니다.**
- 논문의 시간·주파수 결합 방식은 −0.016이고 SNR이 6.7 dB로 떨어졌습니다. 실제 피치 궤적에서는 시간 방향 전파가 어긋났습니다.
- 복원 대역을 줄일수록 나아졌습니다: 4 kHz 1.7715 → 2 kHz 1.7723 → 1 kHz 1.7739 → 600 Hz 1.7743.
- 합성 조화음에서는 오차가 0에 가까웠습니다. 구현 오류가 아니라 실제 음성과 LSA 진폭 조건의 차이로 봤습니다.

**6a단계 협대역 음: 음성을 잡음으로 잡았습니다.**
- 정상적인 경보음은 이미 고정 잡음 추정에 들어 있어 이득이 작았습니다.
- 깨끗한 음성에서도 칸의 약 0.6 %를 잡음으로 잡았습니다. 길게 이어지는 저주파 하모닉이 원인이었습니다.
- 이 관찰이 2회차 R2-7의 "YIN 하모닉 제외, 400 Hz 이상" 설계로 이어졌습니다.

**6b단계 저역 차단: 가장 큰 단일 개선이었습니다.**
- Train +0.098이고 파일의 82 %가 좋아졌습니다. Validation은 +0.062 (95 % 구간 0.039–0.084)입니다.
- 음성 기본 주파수도 함께 줄어 SNR은 13.78 → 3.83 dB가 됐습니다.
- 3회차의 분석에서, 이 개선에도 PESQ의 대역별 보상이 일부 작용했을 가능성이 있다고 봤습니다 (추정).

**6c단계 RPCA: 음성까지 저랭크 성분에 들어갔습니다.**
- 기본 λ에서는 잡음을 약 3.3배 과대 추정했습니다.
- λ를 줄여 RPCA의 영향을 작게 할수록 기준 점수에 가까워졌습니다. 도움이 되는 구간이 없었습니다.

**6d단계 과도음: 대상에는 효과가 컸지만 근거가 부족했습니다.**
- Validation에서 박수 +0.22, 클릭 +0.15, 문 +0.08이었습니다. 각각 1개 파일뿐입니다.
- 전체 평균은 유의하지 않아 채택하지 않았습니다.

### 1.5 검증 중 고친 오류

| 오류 | 영향 | 조치 |
| --- | --- | --- |
| `evaluate.py --set`이 `False`를 `True`로 읽음 | 끈 설정이 켜진 채 평가될 수 있음 | 불리언 해석 수정 |
| RPCA가 고정 μ에서 수렴이 느림 (파일당 약 14초) | 미수렴 결과 | 증가하는 μ의 inexact ALM으로 교체 |
| 위상 복원이 패딩된 경계 프레임까지 씀 | 시간 방향 재귀가 깨짐 | 경계 프레임 제외 |
| 피치 추정기 PEFAC가 학습된 유성음 판정 모델을 씀 | 팀 규칙 위반 | 학습이 없는 YIN으로 교체 |

## 2. 사용한 알고리즘

### 2.1 전체 흐름

```mermaid
flowchart LR
  A[Noisy 파형 16 kHz] --> B[STFT: Hann 512, hop 128]
  B --> C[잡음 PSD: 에너지 하위 20 % 프레임 평균, 3-bin 평활]
  B --> D[사후 SNR]
  C --> D
  D --> E[양방향 DD 사전 SNR, a 0.95]
  E --> F[MMSE-LSA 이득, 하한 −15 dB]
  F --> G[325 Hz 아래 이득을 −15 dB로 제한]
  G --> H[유성음 위상 복원, 600 Hz 이하]
  H --> I[ISTFT, 원래 길이로 저장]
```

### 2.2 구성 요소

| 항목 | 내용 |
| --- | --- |
| 입력 표현 | 복소 STFT. 32 ms Hann 창(512), hop 8 ms(128), 75 % 겹침 |
| 모델 구조 | 신경망 없음. 시간-주파수 칸마다 실수 이득 G를 계산해 Noisy STFT에 곱함 |
| 잡음 추정 | 에너지가 가장 낮은 20 % 프레임의 평균 파워 λ(k). 파일당 하나 |
| 사후 SNR | γ_t = \|Y_t\|² / λ |
| 사전 SNR | ξ_t = a·\|Ŝ_{t−1}\|²/λ + (1−a)·max(γ_t−1, 0). 정방향과 역방향을 평균 |
| 이득 | G = max(ξ/(1+ξ)·exp(½E₁(v)), g_min), v = ξγ/(1+ξ) |
| 후처리 1 | 325 Hz 아래(312.5 Hz 이하 칸)에서 \|Ŝ\| ≤ g_min·\|Y\| |
| 후처리 2 | 유성음 프레임의 600 Hz 이하 위상을 f0 고조파 모델로 복원. 경계는 3프레임 크로스페이드 |
| 손실 함수 | 학습이 없어 없음. 파일별 PESQ-WB 평균을 선택 기준으로 사용 |

**decision-directed(DD)** 는 직전 프레임의 출력을 이용해 현재 사전 SNR을 추정하는 방법입니다. **MMSE-LSA** 는 로그 진폭 오차의 기댓값을 가장 작게 하는 이득입니다.

### 2.3 중요했던 선택

1. **최소 이득 −15 dB:** 하한이 낮으면 음악성 잡음이 드러나고, 높으면 잡음이 남습니다. Wiener 예시의 −26 dB보다 훨씬 높은 값이 좋았습니다.
2. **325 Hz 저역 제한:** 격자의 양 끝(80, 400 Hz)보다 가운데가 좋은 매끄러운 곡선이라 우연한 한 점이 아니었습니다.

### 2.4 제출 설정

```python
Config(gain_rule="lsa", prior_snr="dd_bidir",
       phase_reconstruction=True, phase_mode="frequency",
       phase_smooth=True, phase_fade_frames=3, phase_max_hz=600.0,
       wind_module=True, wind_cutoff_hz=325.0)
```

## 3. 데이터와 학습 설정

### 3.1 데이터 구성

| | 파일 | 화자 | 0 / 5 / 10 / 15 dB |
| --- | ---: | ---: | --- |
| Train | 1296 | 35 | 117 / 298 / 429 / 452 |
| Validation | 164 | 5 | 15 / 38 / 55 / 56 |

- 모두 16 kHz, 3초, 잡음 23종입니다. 잡음 출처는 NOISEX-92와 Nonspeech입니다.
- 두 세트에 겹치는 화자와 발화는 없습니다.
- 잡음 코드는 겹칩니다. Validation의 61개 코드가 모두 Train에 있습니다 (3회차 진단에서 확인).

### 3.2 잡음 종류 × 목표 SNR 파일 수

아래 표는 `results/experiments/20261113-r02-base/summary.md`에서 가져왔습니다.

| 잡음 종류 | Train 0 / 5 / 10 / 15 | Train 합계 | Validation 0 / 5 / 10 / 15 | Val 합계 |
| --- | --- | ---: | --- | ---: |
| aircraft_cockpit | 12 / 37 / 34 / 28 | 111 | 1 / 4 / 4 / 5 | 14 |
| alarm_siren | 23 / 44 / 58 / 62 | 187 | 3 / 9 / 5 / 6 | 23 |
| animal | 0 / 0 / 17 / 22 | 39 | 0 / 0 / 1 / 1 | 2 |
| bell | 0 / 0 / 9 / 6 | 15 | 0 / 0 / 1 / 2 | 3 |
| broadband_noise | 15 / 12 / 24 / 22 | 73 | 2 / 3 / 3 / 2 | 10 |
| clap | 0 / 0 / 2 / 1 | 3 | 0 / 0 / 0 / 1 | 1 |
| click | 0 / 0 / 1 / 2 | 3 | 0 / 0 / 0 / 1 | 1 |
| destroyer_engine | 7 / 7 / 8 / 14 | 36 | 1 / 0 / 4 / 0 | 5 |
| destroyer_operations | 4 / 13 / 7 / 12 | 36 | 1 / 0 / 3 / 1 | 5 |
| door_moving | 0 / 0 / 2 / 1 | 3 | 0 / 0 / 0 / 1 | 1 |
| factory | 0 / 6 / 14 / 18 | 38 | 0 / 1 / 1 / 3 | 5 |
| footsteps | 0 / 0 / 1 / 7 | 8 | 0 / 0 / 1 / 0 | 1 |
| hf_channel | 5 / 12 / 10 / 10 | 37 | 1 / 1 / 2 / 0 | 4 |
| machine | 7 / 62 / 100 / 95 | 264 | 1 / 6 / 17 / 10 | 34 |
| machine_gun | 0 / 0 / 1 / 2 | 3 | 0 / 0 / 1 / 0 | 1 |
| military_vehicle | 0 / 11 / 15 / 11 | 37 | 0 / 1 / 3 / 1 | 5 |
| phone_dialing | 8 / 12 / 11 / 12 | 43 | 0 / 0 / 2 / 2 | 4 |
| shower | 0 / 0 / 1 / 2 | 3 | 0 / 0 / 0 / 1 | 1 |
| tooth_brushing | 0 / 0 / 2 / 1 | 3 | 0 / 0 / 0 / 1 | 1 |
| traffic_vehicle | 5 / 22 / 22 / 27 | 76 | 0 / 2 / 2 / 5 | 9 |
| vehicle_interior | 0 / 5 / 6 / 8 | 19 | 0 / 3 / 0 / 0 | 3 |
| water | 0 / 0 / 19 / 38 | 57 | 0 / 0 / 0 / 5 | 5 |
| wind | 31 / 55 / 65 / 51 | 202 | 5 / 8 / 5 / 8 | 26 |

- 종류별 파일 수가 크게 다릅니다. Validation에서 10개 이상인 종류는 machine, wind, alarm_siren, aircraft_cockpit, broadband_noise 다섯 개뿐입니다.
- 1–5개뿐인 종류의 Validation 평균은 참고용으로만 해석해야 합니다.

### 3.3 설정과 외부 자료

- **증강·학습:** 없습니다. epoch, optimizer, 학습률 같은 학습 설정도 없습니다.
- **Train의 역할:** 파라미터 선택에만 썼습니다. 실행할 때는 Noisy 입력만 씁니다.
- **외부 음성·잡음 데이터:** 쓰지 않았습니다.
- **외부 코드:** logmmse, VOICEBOX, python-speech-enhancement, robust-pca는 수식과 상수를 대조하려고 읽기만 했습니다. 직접 구현했습니다.
- **평가:** `pesq` 0.0.4 wideband, SNR은 정렬 없이 계산, 파일별 단순 평균입니다. 강의 노트북과 같은 방법입니다.

### 3.4 단계별 전체 후보 격자

<details>
<summary>1단계 MMSE-LSA: 하한 × a (19행)</summary>

출처: `results/experiments/20261110-lsa/train_candidates.csv`. Wiener 대조군을 포함합니다

| 후보 | rule | floor_dB | a | PESQ-WB | SNR (dB) |
| --- | --- | --- | --- | ---: | ---: |
| train-lsa-g15-a95 | lsa | -15 | 0.95 | 1.7627 | 13.25 |
| train-lsa-g15-a98 | lsa | -15 | 0.98 | 1.7567 | 12.99 |
| train-lsa-g15-a92 | lsa | -15 | 0.92 | 1.7466 | 13.25 |
| train-lsa-g12-a95 | lsa | -12 | 0.95 | 1.7452 | 13.18 |
| train-lsa-g20-a95 | lsa | -20 | 0.95 | 1.7448 | 13.27 |
| control-wiener-g15-a95 | wiener | -15 | 0.95 | 1.7427 | 13.29 |
| train-lsa-g12-a98 | lsa | -12 | 0.98 | 1.7400 | 13.01 |
| train-lsa-g20-a98 | lsa | -20 | 0.98 | 1.7394 | 12.93 |
| train-lsa-g12-a92 | lsa | -12 | 0.92 | 1.7386 | 13.18 |
| control-wiener-g12-a95 | wiener | -12 | 0.95 | 1.7334 | 13.23 |
| train-lsa-g20-a92 | lsa | -20 | 0.92 | 1.7261 | 13.26 |
| train-lsa-g25-a95 | lsa | -25 | 0.95 | 1.7207 | 13.27 |
| train-lsa-g10-a95 | lsa | -10 | 0.95 | 1.7170 | 13.05 |
| train-lsa-g10-a92 | lsa | -10 | 0.92 | 1.7150 | 13.05 |
| train-lsa-g10-a98 | lsa | -10 | 0.98 | 1.7133 | 12.95 |
| train-lsa-g25-a98 | lsa | -25 | 0.98 | 1.7109 | 12.91 |
| control-wiener-g10-a95 | wiener | -10 | 0.95 | 1.7104 | 13.12 |
| train-lsa-g25-a92 | lsa | -25 | 0.92 | 1.7038 | 13.26 |
| train-wiener | wiener | -26 | 0.98 | 1.6040 | 12.70 |

</details>

<details>
<summary>2단계 SPP 추적 (18행)</summary>

출처: `results/experiments/20261111-spp/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | noise_tracker | spp_init | spp_direction | spp_snr_db | spp_init_percentile | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| train-spp-lowenergy-bidir-x10 | spp | lowenergy | bidirectional | 10 |  | 1.7790 | 12.88 | +0.0163 |
| train-spp-lowenergy-bidir-x7.5 | spp | lowenergy | bidirectional | 7.5 |  | 1.7763 | 13.02 | +0.0136 |
| train-spp-lowenergy-bidir-x5 | spp | lowenergy | bidirectional | 5 |  | 1.7750 | 13.05 | +0.0123 |
| train-spp-lowenergy-bidir | spp | lowenergy | bidirectional | 15 |  | 1.7640 | 11.96 | +0.0013 |
| stage1-lsa-g15-a95 (noise_tracker=fixed) | fixed |  |  |  |  | 1.7627 | 13.25 | +0.0000 |
| train-spp-lowenergy-fwd-x10 | spp | lowenergy | forward | 10 |  | 1.7605 | 12.87 | -0.0022 |
| train-spp-lowenergy-fwd-x7.5 | spp | lowenergy | forward | 7.5 |  | 1.7590 | 12.95 | -0.0037 |
| train-spp-lowenergy-fwd-x5 | spp | lowenergy | forward | 5 |  | 1.7584 | 12.97 | -0.0043 |
| train-spp-pct10-bidir | spp | percentile | bidirectional | 15 | 10 | 1.7508 | 11.44 | -0.0119 |
| train-spp-lowenergy-fwd | spp | lowenergy | forward | 15 |  | 1.7480 | 12.34 | -0.0147 |
| train-spp-pct10-fwd | spp | percentile | forward | 15 | 10 | 1.7381 | 11.93 | -0.0246 |
| train-spp-pct20-fwd | spp | percentile | forward | 15 | 20 | 1.7324 | 11.79 | -0.0303 |
| train-spp-lowenergy-bidir-x20 | spp | lowenergy | bidirectional | 20 |  | 1.7208 | 10.25 | -0.0419 |
| train-spp-lowenergy-fwd-x20 | spp | lowenergy | forward | 20 |  | 1.7076 | 11.27 | -0.0551 |
| train-spp-first-bidir | spp | first | bidirectional | 15 |  | 1.7019 | 9.22 | -0.0608 |
| train-spp-first-fwd | spp | first | forward | 15 |  | 1.6984 | 10.32 | -0.0643 |
| train-spp-lowenergy-bidir-x25 | spp | lowenergy | bidirectional | 25 |  | 1.6729 | 8.47 | -0.0898 |
| train-spp-lowenergy-fwd-x25 | spp | lowenergy | forward | 25 |  | 1.6565 | 10.03 | -0.1062 |

</details>

<details>
<summary>3단계 OM-LSA (19행)</summary>

출처: `results/experiments/20261111-omlsa/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | omlsa_spp | omlsa_dd | g_min_db | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| stage1-lsa-g15-a95 (omlsa=False) |  |  | -15 | 1.7627 | 13.25 | +0.0000 |
| train-omlsa-cohen-g15 | cohen | h1 | -15 | 1.7293 | 12.91 | -0.0334 |
| train-omlsa-posterior-g15 | posterior | h1 | -15 | 1.7193 | 13.21 | -0.0434 |
| train-omlsa-cohen-g12 | cohen | h1 | -12 | 1.7184 | 12.98 | -0.0443 |
| train-omlsa-posterior-g12 | posterior | h1 | -12 | 1.7179 | 13.18 | -0.0448 |
| train-omlsa-cohen-g18 | cohen | h1 | -18 | 1.7090 | 12.83 | -0.0537 |
| train-omlsa-posterior-dd_out-g12 | posterior | output | -12 | 1.7042 | 13.14 | -0.0585 |
| train-omlsa-posterior-dd_out-g15 | posterior | output | -15 | 1.7020 | 13.13 | -0.0607 |
| train-omlsa-posterior-g18 | posterior | h1 | -18 | 1.7004 | 13.19 | -0.0623 |
| train-omlsa-cohen-dd_out-g12 | cohen | output | -12 | 1.6990 | 12.67 | -0.0637 |
| train-omlsa-cohen-dd_out-g15 | cohen | output | -15 | 1.6933 | 12.15 | -0.0694 |
| train-omlsa-posterior-dd_out-g10 | posterior | output | -10 | 1.6925 | 13.09 | -0.0702 |
| train-omlsa-cohen-dd_out-g10 | cohen | output | -10 | 1.6828 | 12.86 | -0.0799 |
| train-omlsa-posterior-dd_out-g18 | posterior | output | -18 | 1.6809 | 13.08 | -0.0818 |
| train-omlsa-cohen-g20 | cohen | h1 | -20 | 1.6805 | 12.78 | -0.0822 |
| train-omlsa-posterior-g20 | posterior | h1 | -20 | 1.6805 | 13.16 | -0.0822 |
| train-omlsa-cohen-dd_out-g18 | cohen | output | -18 | 1.6291 | 11.63 | -0.1336 |
| train-omlsa-posterior-g25 | posterior | h1 | -25 | 1.6182 | 13.09 | -0.1445 |
| train-omlsa-cohen-g25 | cohen | h1 | -25 | 1.5843 | 12.68 | -0.1784 |

</details>

<details>
<summary>4단계 사전 SNR (12행)</summary>

출처: `results/experiments/20261111-cepstral/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | prior_snr | ceps_constants | ceps_kappa_x_euler | ceps_window | ml2d_bins_x_frames | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| train-dd-bidir | dd_bidir |  |  |  |  | 1.7709 | 13.52 | +0.0082 |
| stage1-lsa-g15-a95 (prior_snr=dd) | dd |  |  |  |  | 1.7627 | 13.25 | +0.0000 |
| train-ceps-perframe-k1 | cepstral | per 8 ms frame (raw Table 1) | 1 | normalised |  | 1.7546 | 12.62 | -0.0081 |
| train-ceps-perframe-k1.5 | cepstral | per 8 ms frame (raw Table 1) | 1.5 | normalised |  | 1.7545 | 12.70 | -0.0082 |
| train-ceps-perframe | cepstral | per 8 ms frame (raw Table 1) | 0.5 | normalised |  | 1.7493 | 12.46 | -0.0134 |
| train-ceps-k1 | cepstral | scaled to 8 ms hop | 1 | normalised |  | 1.7301 | 11.71 | -0.0326 |
| train-ceps-basic | cepstral | scaled to 8 ms hop | 0.5 | normalised |  | 1.7259 | 11.41 | -0.0368 |
| train-ceps-k0 | cepstral | scaled to 8 ms hop | 0 | normalised |  | 1.7165 | 11.06 | -0.0462 |
| train-ceps-rawwin | cepstral | scaled to 8 ms hop | 0.5 | raw |  | 1.7165 | 11.88 | -0.0462 |
| train-ml2d-3x5 | ml_2d |  |  |  | 3x5 | 1.6335 | 12.28 | -0.1292 |
| train-ml2d-3x9 | ml_2d |  |  |  | 3x9 | 1.6202 | 12.26 | -0.1425 |
| train-ml2d-3x3 | ml_2d |  |  |  | 3x3 | 1.6124 | 12.19 | -0.1503 |

</details>

<details>
<summary>5단계 위상 복원 (9행)</summary>

출처: `results/experiments/20261111-phase/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | phase_mode | f0_smoothing | fade_frames | max_hz | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| train-frequency-smooth-fade3-600 | frequency | True | 3 | 600 | 1.7743 | 13.52 | +0.0034 |
| train-frequency-smooth-fade3-1k | frequency | True | 3 | 1000 | 1.7739 | 13.51 | +0.0030 |
| train-frequency-smooth-fade3-2k | frequency | True | 3 | 2000 | 1.7723 | 13.49 | +0.0014 |
| train-frequency-smooth-fade3 | frequency | True | 3 | 4000 | 1.7715 | 13.46 | +0.0006 |
| stage4 lsa + dd_bidir (phase_reconstruction=False) |  |  |  |  | 1.7709 | 13.52 | +0.0000 |
| train-frequency | frequency | False | 0 | 4000 | 1.7683 | 13.36 | -0.0026 |
| train-frequency-smooth | frequency | True | 0 | 4000 | 1.7681 | 13.36 | -0.0028 |
| train-basic-combi | combi | False | 0 | 4000 | 1.7545 | 6.68 | -0.0164 |
| train-combi-smooth | combi | True | 0 | 4000 | 1.7527 | 6.13 | -0.0182 |

</details>

<details>
<summary>6a단계 협대역 음 (12행)</summary>

출처: `results/experiments/20261111-tonal/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | tonal_level | tonal_peak_db | tonal_min_seconds | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| stage4 lsa + dd_bidir (tonal_module=False) |  |  |  | 1.7709 | 13.52 | +0.0000 |
| train-median-p10-l1.0 | track_median | 10 | 1 | 1.7632 | 13.18 | -0.0077 |
| train-p10-l1.0 | observed | 10 | 1 | 1.7613 | 13.07 | -0.0096 |
| train-median-p10-l0.6 | track_median | 10 | 0.6 | 1.7386 | 12.10 | -0.0323 |
| train-p6-l1.0 | observed | 6 | 1 | 1.7319 | 11.91 | -0.0390 |
| train-p10-l0.6 | observed | 10 | 0.6 | 1.7312 | 11.79 | -0.0397 |
| train-median-p10-l0.4 | track_median | 10 | 0.4 | 1.7111 | 10.80 | -0.0598 |
| train-basic-p10-l0.4 | observed | 10 | 0.4 | 1.6992 | 10.36 | -0.0717 |
| train-p6-l0.6 | observed | 6 | 0.6 | 1.6707 | 9.68 | -0.1002 |
| train-p10-l0.25 | observed | 10 | 0.25 | 1.6529 | 8.47 | -0.1180 |
| train-p6-l0.4 | observed | 6 | 0.4 | 1.6084 | 7.67 | -0.1625 |
| train-p6-l0.25 | observed | 6 | 0.25 | 1.5334 | 5.68 | -0.2375 |

</details>

<details>
<summary>6b단계 저역 차단 (10행)</summary>

출처: `results/experiments/20261111-wind/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | wind_module | wind_cutoff_hz | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | ---: | ---: | ---: |
| train-hp325 | True | 325 | 1.8722 | 4.10 | +0.0979 |
| train-hp300 | True | 300 | 1.8700 | 4.37 | +0.0957 |
| train-hp350 | True | 350 | 1.8664 | 3.85 | +0.0921 |
| train-hp275 | True | 275 | 1.8617 | 4.67 | +0.0874 |
| train-hp250 | True | 250 | 1.8469 | 5.24 | +0.0726 |
| train-hp400 | True | 400 | 1.8467 | 3.58 | +0.0724 |
| train-hp200 | True | 200 | 1.8232 | 6.18 | +0.0489 |
| train-hp150 | True | 150 | 1.7893 | 8.67 | +0.0150 |
| train-hp80 | True | 80 | 1.7829 | 13.00 | +0.0086 |
| previous adopted stack |  |  | 1.7743 | 13.52 | +0.0000 |

</details>

<details>
<summary>6c단계 RPCA (5행)</summary>

출처: `results/experiments/20261111-rpca/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | rpca_module | rpca_lambda_scale | rpca_combine | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| previous adopted stack | False | 1 | replace | 1.8722 | 4.10 | +0.0000 |
| train-l0.15-max | True | 0.15 | max | 1.8695 | 4.10 | -0.0027 |
| train-l0.25-max | True | 0.25 | max | 1.8486 | 4.09 | -0.0236 |
| train-l0.35-max | True | 0.35 | max | 1.8175 | 4.06 | -0.0547 |
| train-l0.25-replace | True | 0.25 | replace | 1.7665 | 3.83 | -0.1057 |

</details>

<details>
<summary>6d단계 과도음 (5행)</summary>

출처: `results/experiments/20261111-transient/train_candidates.csv`. 기준 행을 포함합니다

| 후보 | transient_module | transient_margin | transient_frame_share | PESQ-WB | SNR (dB) | 기준 대비 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| train-m4-s0.5 | True | 4 | 0.5 | 1.8725 | 4.09 | +0.0003 |
| previous adopted stack | False | 2 | 0.3 | 1.8722 | 4.10 | +0.0000 |
| train-m4-s0.3 | True | 4 | 0.3 | 1.8710 | 4.07 | -0.0012 |
| train-m2-s0.5 | True | 2 | 0.5 | 1.8588 | 4.05 | -0.0134 |
| train-m2-s0.3 | True | 2 | 0.3 | 1.8468 | 4.00 | -0.0254 |

</details>


## 4. 실험 결과와 분석

### 4.1 같은 Validation 조건의 비교

| 지표 (Validation 164개) | 처리 전 | Wiener | 1회차 |
| --- | ---: | ---: | ---: |
| PESQ-WB | 1.395 | 1.599 | 1.805 |
| SNR (dB) | 9.63 | 13.12 | 3.83 |
| PESQ-WB, 0 dB (15개) | 1.080 | 1.146 | 1.252 |
| PESQ-WB, 5 dB (38개) | 1.218 | 1.379 | 1.517 |
| PESQ-WB, 10 dB (55개) | 1.358 | 1.561 | 1.790 |
| PESQ-WB, 15 dB (56개) | 1.635 | 1.906 | 2.164 |
| PESQ-WB, 난이도 easy (99개) | 1.311 | 1.612 | 1.773 |
| PESQ-WB, 난이도 hard (24개) | 1.532 | 1.505 | 1.743 |
| PESQ-WB, 난이도 moderate (41개) | 1.516 | 1.620 | 1.921 |

파일별로 짝지어 비교한 결과입니다 (부트스트랩 10,000회).

| 비교 | 데이터 | 평균 차이 | 95 % 구간 | 좋아진 파일 |
| --- | --- | ---: | --- | ---: |
| 처리 전 → Wiener | Validation | +0.204 | 0.156 – 0.253 | 76 % |
| Wiener → 1회차 | Validation | +0.207 | 0.170 – 0.245 | 88 % |
| 처리 전 → Wiener | Train | +0.134 | 0.114 – 0.153 | 67 % |
| Wiener → 1회차 | Train | +0.268 | 0.255 – 0.282 | 89 % |

### 4.2 강한 조건과 약한 조건 (Train, 처리 전 대비)

| 강한 종류 | 개선 | 약한 종류 | 개선 |
| --- | ---: | --- | ---: |
| factory | +0.62 | vehicle_interior | +0.00 (63 % 파일이 나빠짐) |
| destroyer_engine | +0.53 | bell | +0.07 |
| broadband_noise | +0.50 | animal | +0.11 |
| aircraft_cockpit | +0.49 | water | +0.24 |
| wind | +0.46 | clap, click, door, footsteps, machine_gun | +0.04 ~ +0.17 |
| machine | +0.44 | | |

- **SNR별 개선:** 0 dB +0.17, 5 dB +0.32, 10 dB +0.42, 15 dB +0.50. 잡음이 심할수록 개선이 작습니다.
- **나빠진 파일:** Train 1296개 중 96개(7 %)가 처리 전보다 나빠졌습니다.
- **SNR 하락:** 저역 제한이 음성 기본 주파수도 줄여 13.78 → 3.83 dB가 됐습니다. 순위 지표인 PESQ를 우선했습니다.

### 4.3 대표 사례

Train에서 고른 사례입니다.

| 사례 | 잡음, SNR | 처리 전 → 1회차 |
| --- | --- | --- |
| 개선 `speaker001_utt01_seg0021` | factory, 10 dB | 1.60 → 2.28 |
| 개선 `speaker022_utt02_seg0009` | aircraft_cockpit, 10 dB | 1.07 → 1.51 |
| 약함 `speaker011_utt01_seg0009` | bell, 10 dB | 1.49 → 1.60 |
| **악화** `speaker036_utt02_seg0005` | vehicle_interior, 5 dB | 2.51 → 2.36 |

아래는 Validation 스펙트로그램입니다. 세 회차의 태그 코드를 다시 실행해 만들었고, PESQ가 저장된 기록과 0.002 이내로 같은지 확인했습니다. 한 그림 안의 색 범위는 모두 같습니다.

**정상 잡음에서 효과가 큰 예: aircraft_cockpit 5 dB (1.07 → 1회차 1.42)**

![aircraft_cockpit 5 dB](figures/speaker007_utt01_seg0008.png)

- 1회차는 Wiener보다 잡음을 더 많이 남깁니다. 700 Hz–4 kHz의 잡음 감쇠가 Wiener 11.3 dB, 1회차 8.0 dB입니다.
- 대신 음성을 덜 깎습니다. 같은 대역의 음성 감쇠가 1.7 dB에서 0.9 dB로, 4 kHz 위는 8.2 dB에서 4.6 dB로 줄었습니다.
- PESQ는 잡음을 더 지운 Wiener(1.32)보다 음성을 보존한 1회차(1.42)를 높게 평가했습니다.

**실패한 예: bell 10 dB (1.46 → 1회차 1.46)**

![bell 10 dB](figures/speaker037_utt01_seg0012.png)

- 2 kHz 위의 종소리 줄무늬가 처리 뒤에도 그대로 남았습니다. 700 Hz–4 kHz의 잡음 감쇠가 2.7 dB에 그쳤습니다.
- 종소리는 조용한 프레임에 나타나지 않아 "에너지 하위 20 %" 방식의 잡음 추정에 거의 들어가지 않은 것으로 추정합니다.

**실패한 예: alarm_siren 0 dB (1.09 → 1회차 1.13)**

![alarm_siren 0 dB](figures/speaker015_utt01_seg0007.png)

- 사이렌이 중간(약 0.8초)에 높이를 바꿉니다. 파일당 하나뿐인 잡음 추정으로는 두 음을 함께 지우지 못했습니다.

- 단계별 변화를 보여 주는 이전 그림은 `results/experiments/20261111-*/figures/`에 있습니다.
- 대역별 감쇠량의 정의와 12개 사례 전체 수치는 [validation-comparison.md](validation-comparison.md)에 있습니다.

### 4.4 청취 결과

- **팀이 확인한 결과:** 325 Hz 저역 차단의 블라인드 A/B(21개 파일)에서 팀은 **끈 쪽**을 골랐습니다. 파일별 의견은 기록돼 있지 않습니다.
- 4b와 5단계의 청취 결과는 기록이 없습니다.

아래 표는 팀이 직접 듣고 채워야 합니다. 스펙트로그램만 보고 채우면 안 됩니다.

| 파일 | 줄어든 잡음 | 음성 보존 | 나빠진 부분 |
| --- | --- | --- | --- |
| `speaker007_utt01_seg0008` (조종석 5 dB) | [팀 작성] | [팀 작성] | [팀 작성] |
| `speaker037_utt01_seg0012` (종 10 dB) | [팀 작성] | [팀 작성] | [팀 작성] |
| `speaker015_utt01_seg0007` (경보 0 dB) | [팀 작성] | [팀 작성] | [팀 작성] |

## 5. 한계와 다음 회차로 넘긴 것

| 한계 | 다음 회차의 대응 |
| --- | --- |
| 저역 차단이 점수는 올렸지만 청취에서 선택되지 않았고 vehicle_interior를 −0.12 떨어뜨림 | R2-0에서 끄고, R2-1에서 대역별 최소 이득으로 다시 설계 |
| 고정 잡음 추정이 바람·전화음을 과대 추정 | R2-2 SPP 가중 반복 추정 |
| 협대역 모듈이 음성 하모닉을 잡음으로 잡음 | R2-7 YIN 하모닉 제외 |
| 위상 복원이 저역 제한과 함께 쓰면 효과가 없음 (1.8053 대 1.8056) | R2-0에서 끔 |
| 과도음 대상 파일이 1–3개뿐 | R2-9에서 다시 평가 |

### 참고 문헌

| 문헌 | 쓰인 곳 | 원문 확인 |
| --- | --- | --- |
| Ephraim & Malah, IEEE TASSP 32(6), 1984 | DD 사전 SNR | 기록 없음 |
| Ephraim & Malah, IEEE TASSP 33(2), 1985 | MMSE-LSA 이득 | 공개 코드로 수식 대조 |
| Gerkmann & Hendriks, IEEE TASLP 20(4), 2012 | 2단계 (미채택) | 원문 미확인, 상수는 VOICEBOX |
| Cohen & Berdugo, Signal Processing 81(11), 2001 | 3단계 (미채택) | 원문 미확인 |
| Breithaupt 외, ICASSP 2008 | 4a단계 (미채택) | 확인 |
| Krawczyk & Gerkmann, IEEE/ACM TASLP 22(12), 2014 | 5단계 | 확인 |
| de Cheveigné & Kawahara, JASA 111(4), 2002 | YIN 피치 | 기록 없음 |
| McAulay & Quatieri, IEEE TASSP 34(4), 1986 | 6a단계 (미채택) | 원문 미확인 |
| Candès 외, J. ACM 58(3), 2011; Huang 외, ICASSP 2012 | 6c단계 (미채택) | 기록 없음 |
| FitzGerald, DAFx 2010 | 6d단계 (미채택) | 상수 미대조 |

전체 서지와 DOI는 [README](../../README.md)의 "참고 문헌"에 있습니다.

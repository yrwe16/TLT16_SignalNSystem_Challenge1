# PESQ 점수의 측정 조건 의존성과 비교 기준점 (NB/WB, 잡음 입력, 고전 기법, DL)

> 표기 규칙: 모든 수치에 NB(narrowband) / WB(wideband, P.862.2) 를 표시. 원문을 직접 읽지 못한 수치는 "원문 미확인".
> 팀 기준값 (참고용, 출처 = 팀 내부 측정): Noisy WB 1.47 (0/5/10/15 dB: 1.17/1.25/1.40/1.75), 팀 고전 파이프라인 WB 1.96 (1.45/1.69/1.92/2.32), 1위 2.996, 2위 2.758, 이후 2.03–2.11.

## Q1. P.862 raw(NB) / P.862.1 (NB MOS-LQO) / P.862.2 (WB MOS-LQO) 차이, Corrigendum 2, 구현체 차이

### Takeaway
세 가지 점수는 같은 신호에도 서로 다른 값을 낸다(16 kHz 테스트셋에서 P.862.2 vs P.862.1 평균 차이 0.41, RMSE 0.61). 잡음 섞인 음성에서는 WB 점수가 NB보다 대략 0.5–0.9 낮게 나오는 것이 일반적이다(DNS 테스트셋 noisy: WB 1.58 vs NB 2.45). 또 Corrigendum 2 적용 여부가 점수를 크게 바꾼다. 다만 python `pesq`(ludlows)와 ITU 원래 C 코드는 둘 다 Corrigendum 2를 **적용하지 않은** P.862.2이고 서로 거의 같다(RMSE 0.03). 따라서 VoiceBank-DEMAND 논문들과 팀 챌린지 점수는 같은 계열의 척도로 비교할 수 있다.

### Cited Findings
- P.862.2는 P.862.1과 비교해 새로운 입력 필터와 새로운 MOS-LQO 출력 매핑을 도입했다 — [Navigating PESQ (arXiv 2505.19760v2)](https://arxiv.org/html/2505.19760v2)
- 16 kHz, ITU 레퍼런스 코드, ODAQ 240개 샘플 기준 버전 간 차이 — [Navigating PESQ](https://arxiv.org/html/2505.19760v2)
  - Raw P.862 vs P.862.2(Corr.2 미적용): RMSE 0.62, 최대 절대차 1.82
  - P.862.2 vs P.862.1: Pearson 0.89, RMSE 0.61, 평균차 0.41, 최대 절대차 0.92 (부호와 방향은 추출 텍스트에서 확인 불가)
  - P.862.2 Corr.2 적용 vs 미적용: RMSE 0.56, 최대 절대차 1.30
- Corrigendum 2(P.862)는 WB 필터 계수가 잘못되었음을 인정했다. 이 때문에 주관 점수를 체계적으로 과소 예측했으며, 그 크기는 평균 약 0.8로 추정된다 — [Navigating PESQ](https://arxiv.org/html/2505.19760v2)
- 구현체별 지원 현황 — [Navigating PESQ](https://arxiv.org/html/2505.19760v2)
  - ITU 레퍼런스(ANSI-C): P.862, P.862.1, P.862.2(Corr.2 미적용)
  - ludlows/PESQ (python `pesq`): P.862.1, P.862.2(Corr.2 미적용). ITU 레퍼런스 대비 RMSE 0.03("거의 동일")
  - audiolabs/torch-pesq: P.862.2(Corr.2 미적용). RMSE 0.15, 일부 항목은 크게 벗어남
  - Loizou MATLAB(1판): P.862 raw만 지원
  - audiolabs/PESQ (Python): Corr.2를 구현한 유일한 공개 배포본
- ludlows `pesq`의 반환값은 "P.862.2 Prediction (MOS-LQO)"라고 적혀 있다. NB 모드는 8 kHz에서만 가능하다고 되어 있다(실제로는 16 kHz NB도 동작하는 것으로 알려져 있으나 README 문구는 이렇다). 원 C 소스를 수정했다고 밝힌다 — [ludlows/PESQ GitHub](https://github.com/ludlows/PESQ)
- 같은 noisy 입력의 NB/WB 차이 (DNS Challenge 2020 synthetic test set) — [FullSubNet (arXiv 2010.15508)](https://ar5iv.labs.arxiv.org/html/2010.15508)
  - no-reverb: Noisy WB 1.582 / NB 2.454 (차이 0.87)
  - with-reverb: Noisy WB 1.822 / NB 2.753 (차이 0.93)
  - FullSubNet no-reverb: WB 2.777 / NB 3.305 (차이 0.53). 품질이 좋아질수록 NB–WB 차이가 줄어든다.
- PESQ 점수 범위는 -0.5 ~ 4.5로 표기되는 경우가 많다(raw P.862 기준). CMGAN과 SEGAN 논문 모두 이 범위를 적었다 — [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112), [SEGAN](https://ar5iv.labs.arxiv.org/html/1703.09452)
- SEGAN 논문은 PESQ를 "wide-band version recommended in ITU-T P.862.2"로 계산했고, Loizou 책의 구현을 사용했다고 명시한다 — [SEGAN](https://ar5iv.labs.arxiv.org/html/1703.09452)

### Inferences
- 매핑 함수 (원문 미확인, 일반적으로 알려진 계수):
  - P.862.1: y = 0.999 + 4/(1+exp(−1.4945x+4.6607))
  - P.862.2: y = 0.999 + 4/(1+exp(−1.3669x+3.8224))
  - 이 계수로 계산하면 WB MOS-LQO는 raw −0.5→약 1.04, raw 4.5→약 4.64이고, NB MOS-LQO는 약 1.02~4.55이다. 즉 **WB 상한은 약 4.64**이며, 3.0은 척도 중간을 조금 넘는 값이다.
  - 같은 raw 값에서는 WB 매핑이 오히려 더 높은 값을 준다(raw 2.0: WB ≈ 2.01, NB ≈ 1.63, 직접 계산). 그런데도 실제 WB 점수가 낮은 이유는 WB 입력 필터와 7 kHz 대역에서 계산되는 disturbance 때문이다. 이것은 추론이다.
- 팀과 VoiceBank-DEMAND 논문은 모두 ludlows `pesq` 또는 ITU 코드 계열의 Corr.2 미적용 P.862.2 WB를 쓰는 것으로 보인다. 그렇다면 척도 자체는 비교 가능하다. 다만 챌린지 주최측이 정확히 어떤 구현을 쓰는지는 팀이 확인해야 한다.
- Loizou MATLAB 1판(P.862 raw)을 쓰면 WB와 전혀 다른 숫자가 나온다. 논문 수치를 인용할 때 "PESQ 2.x"가 어떤 PESQ인지 반드시 확인해야 한다.

### Gaps
- ITU-T P.862.2 본문과 Corrigendum 2 원문은 직접 읽지 못했다(매핑 계수는 원문 미확인).
- P.862.2 vs P.862.1 평균차 0.41의 부호(WB가 낮은지)는 추출 텍스트에서 확인하지 못했다. DNS 데이터에서는 WB가 NB보다 낮다.

## Q2. noisy 입력의 PESQ-WB가 입력 SNR과 잡음 종류에 따라 어떻게 변하나 (팀 1.47 vs 공개 데이터셋)

### Takeaway
팀 데이터의 noisy WB 1.47은 VoiceBank-DEMAND noisy(1.97)보다 0.5 낮고, DNS no-reverb noisy(1.58)보다도 0.11 낮다. 팀 데이터가 공개 벤치마크보다 **어려운 조건**(0 dB 포함, 23종 잡음, 3 s 클립)이라는 뜻이다. 같은 방법이라도 팀 데이터에서는 절대 점수가 더 낮게 나올 것으로 예상해야 한다.

### Cited Findings
- VoiceBank-DEMAND test noisy: WB PESQ 1.97 (CSIG 3.35, CBAK 2.44, COVL 2.63, SSNR 1.68 dB, STOI 0.91) — [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112), [SEGAN](https://ar5iv.labs.arxiv.org/html/1703.09452)
- VB-DMD noisy 파일별 분포: WB PESQ 1.97 ± 0.75 (표준편차가 커서 파일 간 편차가 크다) — [PESQetarian (arXiv 2406.03460)](https://arxiv.org/html/2406.03460v1)
- DNS 2020 synthetic no-reverb noisy: WB 1.582 / NB 2.454, with-reverb: WB 1.822 / NB 2.753 — [FullSubNet](https://ar5iv.labs.arxiv.org/html/2010.15508)
- VoiceBank-DEMAND 테스트 SNR이 2.5/7.5/12.5/17.5 dB라는 것은 과제 설명의 전제이며 원문 미확인이다. DNS 테스트 SNR 범위(대략 0–25 dB)도 원문 미확인이다.
- P.862.3 응용 지침은 앞뒤 무음 0.5 s 이상, 레퍼런스 내 활성 음성 3.2 s 이상을 권고한다. VB-DMD 파일 중 POLQA가 지원되는 비율은 41–57%에 그쳤다 — [PESQetarian](https://arxiv.org/html/2406.03460v1)

### Inferences
- 팀 noisy를 SNR별로 보면 0 dB 1.17, 15 dB 1.75로 SNR 5 dB당 약 0.1–0.35씩 오르는 볼록한 형태다. VB-DMD는 평균 SNR이 약 10 dB이고 최고 17.5 dB 구간을 포함해 평균 1.97이다. 팀 데이터는 0 dB 구간 포함과 저 SNR 쪽으로 기운 분포 때문에 평균이 0.5 낮다(추론).
- 팀 데이터의 3 s 클립은 P.862.3 권고(활성 음성 3.2 s 이상, 앞뒤 무음 0.5 s)를 충족하지 못할 가능성이 높다. 짧은 파일에서는 점수 분산이 커질 수 있다(추론).
- 잡음 종류별 PESQ-WB의 정량 비교 자료는 찾지 못했다(Gaps 참조).

### Gaps
- 잡음 종류별(babble, 비정상 잡음 등) noisy PESQ-WB 표를 원문으로 확인하지 못했다.
- VB-DMD noisy의 SNR별 PESQ-WB 분해 수치를 찾지 못했다.

## Q3. DL 시스템 기준점 (VoiceBank-DEMAND, DNS)

### Takeaway
VB-DMD(noisy 1.97)에서 WB PESQ 약 3.0에 도달한 것은 PHASEN(2.99), DEMUCS(3.07), MetricGAN+(3.15) 같은 2019–2021년 대형 DL 모델이다. 현재 SOTA는 3.4–3.5(CMGAN 3.41, MP-SENet 3.50)이다. DNS(noisy 1.58)에서는 FullSubNet이 2.78, DTLN이 약 3.04로 보고되었다. 즉 **WB 3.0은 "noisy보다 쉬운 데이터셋에서의 본격적인 DL 수준"** 이다.

### Cited Findings
- VB-DMD (WB PESQ, 원 표: CMGAN Table I) — [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112)
  - Noisy 1.97 / SEGAN 2.16 / MetricGAN 2.86 / TSTNN 2.96 / PHASEN 2.99 / DEMUCS 3.07 / SE-Conformer 3.13 / PFPL 3.15 / MetricGAN+ 3.15 / DB-AIAT 3.31 / DPT-FSNet 3.33 / **CMGAN 3.41**
- MP-SENet: VB-DMD에서 PESQ 3.50 (abstract) — [MP-SENet arXiv 2305.13686](https://arxiv.org/abs/2305.13686)
- 단순 MSE 학습 NCSN++ 기반 모델: VB-DMD WB PESQ 2.78 ± 0.74 — [PESQetarian](https://arxiv.org/html/2406.03460v1)
- DNS 2020 synthetic no-reverb (WB / NB) — [FullSubNet](https://ar5iv.labs.arxiv.org/html/2010.15508)
  - Noisy 1.582 / 2.454, NSNet 2.145 / 2.873, Sub-band 2.369 / 3.052, Full-band 2.731 / 3.256, FullSubNet 2.777 / 3.305, DTLN 3.04(대역 표기 불확실)
  - Conv-TasNet, DCCRN-E, PoCoNet 수치는 페이지 변환 손실로 열(WB/NB) 배정이 불분명하다(원문 미확인)
- DeepFilterNet 2/3의 VB-DMD 수치(~3.0–3.2)는 이번 조사에서 원문을 확인하지 못했다(원문 미확인)

### Inferences
- DNS에서 WB 2.78(FullSubNet)을 얻은 모델도 noisy 대비 Δ는 +1.2 수준이다. noisy가 1.47인 팀 데이터에서 2.996은 이보다 큰 Δ(+1.53)에 해당한다(추론).

### Gaps
- DeepFilterNet 2/3, DNS 2022/2023 challenge 시스템의 WB PESQ 원문 수치를 확인하지 못했다.

## Q4. 고전 기법 vs DL의 ΔPESQ-WB, 그리고 1위 팀의 Δ ≈ +1.5

### Takeaway
VB-DMD에서 고전 Wiener(a priori SNR, Scalart 1996, Loizou 구현)의 Δ는 **+0.25**(1.97→2.22)에 그친다. 팀 고전 파이프라인의 Δ +0.49(1.47→1.96)는 이미 공개된 고전 기준점보다 크다. 반면 WB 2.996은 Δ ≈ **+1.53**으로, VB-DMD에서 CMGAN(+1.44)이나 MP-SENet(+1.53)와 같은 크기다. 이번 조사에서는 이 정도 Δ를 보고한 비학습(non-ML) 문헌을 찾지 못했다.

### Cited Findings
- VB-DMD WB PESQ: Noisy 1.97 → Wiener(a priori SNR, Scalart & Filho 1996, Loizou 책 구현) 2.22. 같은 표에서 SEGAN은 2.16이었다 — [SEGAN](https://ar5iv.labs.arxiv.org/html/1703.09452)
  - Wiener의 CSIG는 3.23으로 noisy(3.35)보다 오히려 낮았다. 왜곡이 늘었다는 뜻이다.
- DL Δ (VB-DMD WB): MetricGAN+ +1.18, CMGAN +1.44, MP-SENet +1.53, 단순 MSE 모델 +0.81 — [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112), [MP-SENet](https://arxiv.org/abs/2305.13686), [PESQetarian](https://arxiv.org/html/2406.03460v1)
- DL Δ (DNS no-reverb WB): NSNet +0.56, FullSubNet +1.20 — [FullSubNet](https://ar5iv.labs.arxiv.org/html/2010.15508)
- Hu & Loizou (2008, IEEE TASLP 16(1))는 NOIZEUS에서 스펙트럼 차감, subspace, 통계 모델, Wiener 4계열 13개 알고리즘을 평가했다. 이 연구는 주관 점수와 객관 척도의 상관을 다루며, 개별 PESQ 개선 수치는 이번에 확인하지 못했다 — [ISCA Interspeech 2006 (hu06)](https://www.isca-archive.org/interspeech_2006/hu06_interspeech.html), [NOIZEUS](https://ecs.utdallas.edu/loizou/speech/noizeus/)
- OM-LSA를 기준선으로 둔 비교에서 DNN이 PESQ는 더 높고 segSNR은 때로 더 낮았다는 보고가 있다(수치 원문 미확인) — [NTNU 석사논문](https://ntnuopen.ntnu.no/ntnu-xmlui/bitstream/handle/11250/2445657/14453_FULLTEXT.pdf?sequence=1)

### Inferences
- 팀 고전 Δ +0.49는 VB-DMD Wiener Δ +0.25의 약 두 배다. noisy가 더 낮아 개선 여지가 더 큰 점을 감안해도 고전 기법으로는 상위권이라고 볼 수 있다(추론).
- 1위 2.996은 공개 고전 기준점보다 약 3–6배 큰 Δ이고, VB-DMD SOTA DL과 같은 Δ다. 더구나 그보다 어려운 데이터(noisy 1.47)에서 얻은 값이다. 학습 기반 모델을 쓰지 않았다면 Q5의 metric 특이적 효과나 데이터 누설 같은 비정상 요인을 의심할 만한 크기다(추론, 확증 아님).
- 2위 2.758(Δ +1.29)도 DNS의 FullSubNet(+1.20) 수준이다. 반면 2.03–2.11 군집(Δ +0.56–0.64)은 고전 기법 범위와 맞는다(추론).

### Gaps
- MMSE-STSA, logMMSE, OM-LSA, IMCRA 등 고전 기법의 VB-DMD나 DNS WB PESQ를 1차 출처로 확인하지 못했다. Wiener 2.22만 확인했다.
- Δ ≥ +1.0을 보고한 비학습 기법 문헌은 찾지 못했다(검색 범위 한계, "없다"는 증명은 아님).

## Q5. PESQ는 metric 특이적 트릭에 취약한가? 효과 크기는?

### Takeaway
그렇다. PESQ를 직접 최적화하면 청취 품질이 noisy보다 나쁜데도 VB-DMD WB 3.82가 나왔다. 또 **신호의 첫 샘플 하나를 큰 값으로 바꾸는 것만으로** WB 3.46 ± 0.71이 나왔다고 보고되었다(리더보드 4위 수준). 원인은 PESQ의 level alignment(제곱합 기반)가 이상치에 민감하다는 데 있다.

### Cited Findings
- PESQetarian (de Oliveira, Welker, Richter, Gerkmann, Interspeech 2024), VB-DMD — [arXiv 2406.03460 HTML](https://arxiv.org/html/2406.03460v1)
  - PESQ 손실만으로 학습한 모델: WB PESQ 3.82 ± 0.57. 그러나 POLQA 1.46, SI-SDR −19.8 dB, DNSMOS OVRL 2.06으로 모두 noisy(1.97 / POLQA 3.11 / SI-SDR 8.4 / DNSMOS 2.69)보다 나빴고, 청취 실험에서 최하위였다.
  - PESQ-SDR 변형: WB PESQ 3.26. 시작 부분에 큰 click이 생겨 나머지가 들리지 않을 정도이며, SI-SDR −70.6 dB, WER 60.4%였다.
  - **Click trick**: 첫 샘플만 고정값(c = 666)으로 바꾸면 테스트셋 PESQ 3.46 ± 0.71. 저자들은 리더보드 4위 수준이라고 썼다.
  - 원인: level 추정에 쓰는 power(제곱합)가 click 같은 이상치에 매우 민감해 disturbance가 과소 추정된다. 또 index 0의 click은 Hann 창에 의해 0이 곱해져 disturbance 계산에 들어가지 않는다. level 추정을 85-percentile 기반으로 바꾸면 이 트릭에 면역이 되었다(torch-pesq 기준, PESQ와 r = 0.973).
- CMGAN 저자들은 MetricGAN+가 PESQ 3.15이면서 SSNR이 1 dB 미만이라고 측정했다. 판별자가 PESQ만 올리고 다른 척도를 희생한다는 가설을 제시했다. time loss를 제거하면 PESQ는 3.45로 오르고 SSNR은 떨어졌다 — [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112)
- PESQ 비미분성 때문에 MetricGAN은 학습된 surrogate로 PESQ를 블랙박스 최적화한다 — [MetricGAN (arXiv 1905.04874)](https://pdf.arxiv.org/pdf/1905.04874)
- PESQ는 원래 코덱과 채널 왜곡용으로 설계되었고 잡음 제거 아티팩트용은 아니라는 지적이 있다(2차 요약, 원문 미확인) — [Griffith JASA 2021](https://maxwell.ict.griffith.edu.au/spl/publications/papers/jasa21_aaron.pdf)

### Inferences
- 비학습 파이프라인이라도 PESQ 계산 경로(level alignment, 창 경계, 무음 구간 처리, 시간 정렬)를 겨냥한 후처리는 이론상 큰 점수 상승을 낼 수 있다. Click trick의 +1.49(1.97→3.46)는 1위 팀과 팀 사이의 차이(약 1.0)보다 크다(추론). 챌린지 규정상 허용되는지, 결과가 들어서 정상인지는 별개 문제다.
- 저대역 제거, 대역 제한, 출력 레벨 조정, 잔여 잡음 shaping 각각의 효과 크기를 정량화한 1차 문헌은 이번에 찾지 못했다. PESQ는 내부에서 레벨을 정규화하므로 전체 이득 조절 자체의 효과는 작을 것으로 예상되지만, 이는 추론이다.

### Gaps
- 대역 제한, 저주파 제거, 잔여 잡음 shaping이 PESQ-WB에 미치는 효과의 정량 수치(1차 출처)를 찾지 못했다.
- Click trick 3.46이 ludlows `pesq`(공식 C 기반)로 측정된 값인지, torch-pesq로 측정된 값인지는 추출 텍스트만으로 확정하지 못했다. 문맥상 공식 PESQ 리더보드 비교이므로 공식 구현으로 보이지만 원문 확인이 필요하다.

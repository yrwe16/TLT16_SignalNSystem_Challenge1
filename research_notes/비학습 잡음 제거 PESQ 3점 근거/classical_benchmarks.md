# 비학습(고전) 단일채널 음성 향상 알고리즘의 공개 벤치마크 PESQ 수치

조사일: 2026-11-17. 표기 규칙: **WB** = ITU-T P.862.2 (wideband), **NB** = P.862 (raw) 또는 P.862.1 (MOS-LQO). 변형이 논문에 명시되지 않은 경우 "변형 미기재"로 적었다. 원문 표를 직접 읽지 못한 수치는 "원문 미확인"으로 표시했다.

참고 비교 대상(사용자 과제): 16 kHz, 3 s, 23종 잡음, 입력 SNR 0/5/10/15 dB, WB PESQ. noisy 1.47, 팀 고전 파이프라인 1.96 (+0.49), 타 팀 2.996.

---

## 1. VoiceBank-DEMAND (Valentini 2016, 16 kHz, WB PESQ)에서 고전 기법 수치

### Takeaway
VoiceBank-DEMAND 테스트셋(noisy WB PESQ 1.97, 입력 SNR 2.5/7.5/12.5/17.5 dB)에서 원문 표로 확인한 고전 기법의 최고값은 **MMSE-LSA 2.38**과 Hirsch 잡음추정 기반 Wiener 계열 2.39 정도다. 개선 폭은 +0.2~+0.42에 그친다. Wiener(Scalart–Filho, Loizou 구현)는 2.22~2.23, MMSE-STSA는 2.19이다. 2.9 이상은 모두 지도학습 DL 모델에서만 나온다(Demucs 2.95, Speaker-Aux Transformer 2.99).

### Cited Findings

**정리 표 (VoiceBank-DEMAND 824개 테스트 파일, 16 kHz, WB PESQ P.862.2, 입력 SNR 2.5/7.5/12.5/17.5 dB, DEMAND 잡음 5종, 테스트 화자 2명)**

| 방법 | 종류 | PESQ (WB) | CSIG | CBAK | COVL | SSNR | Noisy 대비 | 출처 |
|---|---|---|---|---|---|---|---|---|
| Noisy (무처리) | – | 1.97 | 3.35 | 2.44 | 2.63 | 1.68 | 0 | SEGAN Table 1 |
| Wiener (a priori SNR 기반, Scalart & Filho 1996; Loizou 교재 구현) | 고전 | 2.22 | 3.23 | 2.68 | 2.67 | 5.07 | +0.25 | SEGAN Table 1 |
| Wiener (Loizou 2013) | 고전 | 2.23 | – | – | – | – | +0.26 | ICLR 2024 Table 3 |
| MMSE (Ephraim & Malah 1984, STSA) | 고전 | 2.19 | 3.16 | 2.55 | 2.61 | – | +0.22 | MetricGAN-U Table 1 / ICLR 2024 Table 3 |
| MMSE-LSA (Ephraim & Malah 1985) | 고전 | **2.38** | 2.90 | 2.89 | 2.55 | 8.22 | +0.41 | Per-Frequency Fluctuations Table 1 |
| MCRA 잡음추정 (Cohen) | 고전 | 1.80 | 2.23 | 2.36 | 1.91 | 5.17 | −0.17 | 동 Table 1 |
| IMCRA 잡음추정 (Cohen) | 고전 | 1.92 | 2.49 | 2.53 | 2.13 | 5.89 | −0.05 | 동 Table 1 |
| MCRA2 | 고전 | 1.97 | 2.39 | 2.50 | 2.08 | 5.92 | 0 | 동 Table 1 |
| Martin (Minimum Statistics) | 고전 | 2.12 | 2.48 | 2.61 | 2.21 | 6.37 | +0.15 | 동 Table 1 |
| Doblinger | 고전 | 2.21 | 2.55 | 2.66 | 2.29 | 6.48 | +0.24 | 동 Table 1 |
| Hirsch (histogram) | 고전 | 2.21 | 2.67 | 2.66 | 2.35 | 6.26 | +0.24 | 동 Table 1 |
| Connected Frequencies | 고전 | 2.21 | 2.73 | 2.66 | 2.38 | 6.18 | +0.24 | 동 Table 1 |
| MMSE-LSA, 앞뒤 무음 trim 시 | 고전 | 1.81 | 2.87 | 2.55 | 2.29 | 5.59 | – | 동 Table 2 |
| SEGAN (2017) | DL 지도 | 2.16 | 3.48 | 2.94 | 2.80 | 7.73 | +0.19 | SEGAN Table 1 |
| Network-prior "Ours" (비지도, 학습 없음, 단 NN 사용) | NN 비지도 | 2.39 | 3.08 | 2.84 | 2.67 | 7.27 | +0.42 | Per-Frequency Table 1 |
| Speaker Aux + Transformer | DL 지도 | 2.99 | 4.15 | 3.42 | 3.57 | – | +1.02 | Per-Frequency Table 1 (인용) |
| Demucs (Défossez 2020) | DL 지도 | 2.95 | – | – | – | – | +0.98 | ICLR 2024 Table 3 |
| CNN-Transformer | DL 지도 | 2.79 | – | – | – | – | +0.82 | ICLR 2024 Table 3 |
| BLSTM (MSE) | DL 지도 | 2.71 | 3.94 | 3.28 | 3.32 | – | +0.74 | MetricGAN-U Table 1 |
| NyTT (noisy-target training) | DL 약지도 | 2.30 | – | – | – | – | +0.33 | MetricGAN-U Table 1 |
| MetricGAN-U (full) | DL 비지도 | 2.45 | – | – | – | – | +0.48 | MetricGAN-U Table 1 |
| Clean (상한) | – | 4.64 | – | – | – | – | – | ICLR 2024 Table 3 |

세부 근거:
- SEGAN Table 1: Noisy 1.97 / Wiener 2.22 / SEGAN 2.16 (PESQ). PESQ는 "wide-band version recommended in ITU-T P.862.2"를 사용했고, 824개 테스트 파일에서 계산했다. Wiener는 "Wiener method based on a priori SNR estimation [36]"이며 Loizou 교재 [1] 구현이다. 테스트셋 조건은 DEMAND 잡음 5종 × SNR 17.5/12.5/7.5/2.5 dB이고, 48→16 kHz로 다운샘플했다. — [Pascual et al., SEGAN, arXiv:1703.09452](https://arxiv.org/pdf/1703.09452)
- SEGAN 주관평가 MOS(1~5)는 Noisy 2.09, Wiener 2.70, SEGAN 3.18이었다. 객관 PESQ에서는 Wiener가 SEGAN보다 높았다. — [SEGAN](https://arxiv.org/pdf/1703.09452)
- "Speech Denoising by Accumulating Per-Frequency Modeling Fluctuations" Table 1은 비지도 기법 12종을 VoiceBank-DEMAND에서 평가했다(PESQ는 P.862.2 [24] 인용 → WB). 저자는 "MMSE-LSA가 비지도 방법 중 SSNR과 CBAK 최고"라고 했고, 30년 전 고전법이 비지도 방법들을 앞선다고 결론지었다. MMSE-LSA는 클립 앞부분 무음으로 잡음을 추정하므로, 무음을 trim하면 1.81로 떨어진다. — [arXiv:1904.07612](https://arxiv.org/pdf/1904.07612)
  - 주의: PDF 텍스트 추출에서 표의 행 레이블과 숫자 정렬이 어긋났다. 숫자 행 순서(MCRA→IMCRA→MCRA2→Martin→Doblinger→Hirsch→Connected Freq→Wiener→MMSE-LSA→DAP→Ours)로 재구성했고, 다음 두 가지로 검증했다. ① Wiener 행(3.23/2.68/2.67/2.22/5.07)이 SEGAN 표의 Wiener와 정확히 일치한다. ② 본문의 "MMSE-LSA 최고 SSNR·CBAK", "Ours CSIG 2위" 서술과 숫자가 맞는다. DAP 행은 1.99이다.
- MetricGAN-U Table 1: Noisy 1.97, MMSE [Ephraim–Malah] 2.19, Wiener [Loizou] 2.22, BLSTM(MSE) 2.71, MetricGAN-U (full) 2.45, NyTT 2.30. — [Fu et al., MetricGAN-U, arXiv:2110.05866](https://arxiv.org/pdf/2110.05866)
- ICLR 2024 Table 3 (VoiceBank-DEMAND): Clean 4.64, Noisy 1.97, MMSE (Ephraim & Malah 1984) 2.19, Wiener (Loizou 2013) 2.23, Demucs 2.95, CNN-Transformer 2.79. 이 논문은 DNS1 테스트셋에서 고전 기법을 DNSMOS로만 평가했고 PESQ는 없다. — [arXiv:2402.16321](https://arxiv.org/pdf/2402.16321)
- 2차 출처(벤치마크 요약)도 "No enhancement ~1.97, Classic Wiener 2.22"로 동일하게 정리한다. — [EmergentMind VoiceBank+DEMAND](https://www.emergentmind.com/topics/voicebank-demand-dataset-6a395fe3-bd1f-41ee-919b-0986fce1d1f3)

### Inferences
- VoiceBank-DEMAND에서 원문으로 확인된 고전 기법 최고치는 WB 2.38(MMSE-LSA)이고 개선 폭은 약 +0.4다. 입력 SNR이 2.5~17.5 dB로 과제(0~15 dB)보다 2.5 dB 높은데도 이 수준이다.
- 사용자 팀의 결과(noisy 1.47 → 1.96, +0.49)는 VoiceBank에서 보고된 고전 기법 최고 개선폭(+0.41)과 같은 수준이거나 약간 높다. 고전 방법으로서 이미 상위권 개선폭이다.
- PESQ 2.99~3.0은 VoiceBank에서도 지도학습 DL(Demucs 2.95, Speaker-Aux Transformer 2.99)이 도달하는 수준이다. 게다가 noisy 기준점이 1.97로 과제의 1.47보다 0.5 높다. 과제에서 2.996은 noisy 대비 +1.53으로, 문헌의 어떤 고전 기법 개선폭보다 3배 이상 크다.
- subspace/KLT, Kalman, 고전 spectral subtraction의 VoiceBank WB PESQ는 원문 표를 찾지 못했다(Gaps 참조).

### Gaps
- VoiceBank-DEMAND에서 spectral subtraction(Boll/Berouti), subspace/KLT, Kalman, OM-LSA(전체 OM-LSA+IMCRA 시스템)의 PESQ를 보고한 원문 표는 이번 조사에서 확인하지 못했다. 위 Per-Frequency 논문의 MCRA/IMCRA 행은 "잡음추정기 + (아마도) 공통 게인"의 조합으로 보이며, Cohen의 OM-LSA 전체 시스템 수치인지는 원문 미확인이다.
- 각 논문의 MMSE/Wiener는 대부분 Loizou 교재 MATLAB 구현을 그대로 썼고 파라미터 튜닝이 없다. 튜닝된 고전 시스템의 VoiceBank 수치는 원문 미확인이다.

---

## 2. DNS Challenge, NOIZEUS, CHiME 등 다른 벤치마크에서의 고전 기법 수치

### Takeaway
CHiME-4에서 OM-LSA는 PESQ 1.267→1.514(변형 미기재)이다. DNS Challenge 테스트셋에서 고전 기법(Log-MMSE, Wiener)은 최근 논문에서 DNSMOS로만 보고되며, PESQ 수치는 확인하지 못했다. NOIZEUS(8 kHz, NB)의 알고리즘별 PESQ 표는 원문을 확보하지 못했다.

### Cited Findings
- **CHiME-4 (단일채널 처리)**: Noisy SDR 5.80 dB / PESQ 1.267. OM-LSA는 SDR 8.50 dB / PESQ 1.514(+0.25)이고, 같은 표의 DL(CNN-BLSTM)은 1.829, SDR-PESQ 손실 모델은 1.953이다. 샘플링레이트와 PESQ 변형(NB/WB)은 논문에 기재되어 있지 않다. — [Kim & Smaragdis, End-to-End Multi-Task Denoising, arXiv:1901.09146](https://arxiv.org/html/1901.09146v2)
- **DNS Challenge 1 (2020) 테스트셋**: synthetic no-reverb 150클립과 reverb 150클립으로 구성되며, SNR은 0~20 dB이다. — [TokenSE, arXiv:2604.12246](https://arxiv.org/pdf/2604.12246)
  - 이 논문은 Log-MMSE를 고전 baseline으로 썼고 "Log-MMSE approach provides limited improvement over the unprocessed speech"라고 평가했다. 다만 PESQ가 아닌 DNSMOS P.835만 보고한다. — [arXiv:2604.12246](https://arxiv.org/pdf/2604.12246)
  - ICLR 2024 논문도 DNS1 real/no-reverb/reverb 셋에서 Wiener(Loizou)를 DNSMOS로만 평가했다(예: Real에서 noisy OVRL 2.238 → Wiener 2.313). — [arXiv:2402.16321](https://arxiv.org/pdf/2402.16321)
- **NOIZEUS** (Hu & Loizou): IEEE 문장 30개, 실제 잡음 8종, 8 kHz. 13개 알고리즘(spectral subtractive, subspace, statistical-model, Wiener 4계열)을 P.835 주관 평가(SIG/BAK/OVRL)로 비교했다. 주관 결과 요약은 다음과 같다. MMSE-SPU, logMMSE, logMMSE-ne, pMMSE, MB, Wiener-as가 음성 왜곡이 가장 적었다. WT, RDC, KLT는 일부 조건에서만 좋았다. — [Hu & Loizou 2007, Speech Communication (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2098693); [NOIZEUS 페이지](https://ecs.utdallas.edu/loizou/speech/noizeus/)
  - Hu & Loizou 2008(IEEE TASLP 16(1):229–238)은 객관 지표와 주관 점수의 상관을 평가했다. PESQ가 SIG/BAK/OVRL 모두와 가장 높은 상관을 보였다. 알고리즘별 PESQ 표는 원문 미확인이다. — [Interspeech 2006 동반 논문](https://www.isca-archive.org/interspeech_2006/hu06_interspeech.html)
- **PROSE (NOIZEUS, 8 kHz, NB P.862)**: 30개 파일, 입력 SNR −5~20 dB에서 LSA, Wiener, BNMF 등과 비교했다. 결과는 PESQ "gain" 그래프로만 제시된다. 본문은 "5 dB 미만에서는 LSA가 나머지보다 약 0.05 높은 PESQ gain을 보였다"고 기술한다. 그래프 수치를 보면 PESQ gain은 대략 0.2~0.6 범위인데, 이는 그래프 판독이라 정확하지 않다. — [PROSE, arXiv:1710.03975](https://arxiv.org/pdf/1710.03975)
- **Duan et al. Interspeech 2012** (Loizou 구현의 Wiener-as, log-MMSE, KLT, MB 비교): −10~0 dB의 비정상 잡음(키보드, 카지노 등)을 다뤘다. 검색 스니펫상 0 dB 키보드 잡음에서 Wiener-as 1.03, log-MMSE 1.13, KLT 0.93(NB로 추정)이다. 원문 표는 직접 읽지 못했으므로 원문 미확인이다. — [Duan et al. 2012](https://www.mit.edu/~paris/pubs/duan-interspeech2012.pdf)

### Inferences
- 데이터셋이 바뀌어도 고전 기법의 PESQ 개선 폭은 일관되게 +0.2~+0.45 수준이다(VoiceBank +0.22~+0.41, CHiME-4 +0.25). 비정상 잡음(키보드, 사이렌, 알람 등)에서는 개선이 더 작거나 음수가 되는 경우가 보고된다.
- 최근 DL 논문들이 DNS 셋에서 고전 기법을 PESQ가 아닌 DNSMOS로만 보고하는 경향이 있다. 그래서 DNS 셋의 고전 WB PESQ 수치는 공개 자료로 확보하기 어렵다.

### Gaps
- DNS Challenge synthetic no-reverb 셋에서 고전 기법(spectral subtraction, Wiener, Log-MMSE, OM-LSA)의 WB/NB PESQ 수치는 찾지 못했다.
- NOIZEUS에서 Loizou 13개 알고리즘의 SNR별(0/5/10/15 dB) NB PESQ 표는 원문 미확인이다. 교재 *Speech Enhancement: Theory and Practice*(2판, 2013)의 평가 장과 Hu & Loizou 2008 원문을 직접 확인해야 한다. 교재는 유료이고 PDF 접근이 불가했다.
- TIMIT+NOISEX 조건의 고전 기법 PESQ는 이번 조사 범위 내 호출 한도로 확인하지 못했다.

---

## 3. Loizou 교재 / Hu & Loizou 2007의 NOIZEUS 평가: 최상위 고전 기법의 NB PESQ (0/5/10/15 dB)

### Takeaway
Hu & Loizou 2007(Speech Communication 49)은 PESQ가 아닌 **P.835 주관 평가**이고, 0/5/10/15 dB 전 구간이 아니라 **잡음 4종 × SNR 2개(5, 10 dB)** 조건이다. 알고리즘별 NB PESQ 수치는 원문 미확인이다.

### Cited Findings
- 주관 평가 설계는 4계열 13개 알고리즘, 실제 잡음 4종, SNR 2개, ITU-T P.835(SIG/BAK/OVRL)이다. — [ISCA Interspeech 2006, Hu & Loizou](https://www.isca-archive.org/interspeech_2006/hu06_interspeech.html); [Hu & Loizou 2007 (UTD PDF)](https://ecs.utdallas.edu/loizou/cimplants/quality_spcom07.pdf)
- 전반적으로 품질이 우수한 계열은 statistical-model 기반(logMMSE, MMSE-SPU, pMMSE)과 MB(multiband spectral subtraction), Wiener-as였다. — [PMC2098693](https://pmc.ncbi.nlm.nih.gov/articles/PMC2098693)
- 별도 JASA 2007 명료도 연구에서는 5 dB에서 KLT와 Wiener-as가 모든 조건에서 비슷하게 좋았고, logMMSE-SPU는 car 잡음을 제외하면 대부분 좋았다. 이 연구는 PESQ가 아닌 명료도 지표다. — [Hu & Loizou 2007 JASA](https://ecs.utdallas.edu/loizou/cimplants/intel_jasa07.pdf)

### Inferences
- Loizou 계열 평가는 8 kHz NB 조건이다. NB PESQ(P.862 raw 또는 P.862.1 MOS-LQO)는 같은 신호에서 WB P.862.2보다 일반적으로 높게 나온다. 따라서 NOIZEUS 수치를 과제(WB)와 직접 비교하면 안 된다.

### Gaps
- 0/5/10/15 dB 각 SNR별 최상위 고전 알고리즘 NB PESQ 값은 원문 미확인이다. 교재 표나 Hu & Loizou 2008 원문 확보가 필요하다.

---

## 4. 0–15 dB 평균에서 PESQ ≥ 2.99에 도달한 단일채널 고전 기법이 있는가?

### Takeaway
이번 조사에서 **그런 보고는 하나도 찾지 못했다.** 원문으로 확인한 단일채널 고전 기법의 WB PESQ 최고치는 VoiceBank-DEMAND(입력 SNR 2.5~17.5 dB, 과제보다 쉬운 조건)에서 2.38~2.39다. 2.99는 VoiceBank에서 지도학습 Transformer(Speaker-Aux) 수준이다.

### Cited Findings
- VoiceBank-DEMAND 고전 최고치: MMSE-LSA 2.38(WB), Wiener 2.22~2.23, MMSE-STSA 2.19. — [arXiv:1904.07612](https://arxiv.org/pdf/1904.07612); [SEGAN](https://arxiv.org/pdf/1703.09452); [MetricGAN-U](https://arxiv.org/pdf/2110.05866); [ICLR 2024](https://arxiv.org/pdf/2402.16321)
- 같은 셋에서 PESQ 2.99는 "Speaker Aux"(transformer + speaker auxiliary network, 지도학습) 수치이고, Demucs는 2.95다. — [arXiv:1904.07612](https://arxiv.org/pdf/1904.07612); [ICLR 2024](https://arxiv.org/pdf/2402.16321)
- 비지도 DL(MetricGAN-U)조차 2.45, noisy-target 학습(NyTT)은 2.30이다. — [MetricGAN-U](https://arxiv.org/pdf/2110.05866)
- CHiME-4 OM-LSA는 1.514다. — [arXiv:1901.09146](https://arxiv.org/html/1901.09146v2)

### Inferences
- 고전 기법 논문에서 3점 이상의 PESQ가 보인다면 원인은 대개 다음 중 하나일 가능성이 높다.
  1. 높은 입력 SNR(15~20 dB 이상)만 따로 보고한 경우. 고 SNR에서는 noisy 자체가 이미 높다.
  2. NB PESQ(P.862 / P.862.1) 수치인 경우. NB는 WB보다 높게 나오는 경향이 있다.
  3. 백색·정상 잡음처럼 쉬운 잡음만 쓴 경우.
  4. oracle 잡음 PSD나 oracle SNR을 쓴 경우.
  5. 다채널(빔포밍) 결과인 경우.

  이 다섯 가지는 일반적 추론이며, 개별 원문 사례로 검증하지는 않았다.
- 과제 조건(noisy WB 1.47, 23종 비정상 잡음 포함)에서 2.996은 noisy 대비 +1.53이다. 문헌상 고전 기법 개선폭(+0.2~+0.45)의 3배 이상이고, VoiceBank의 최상위 지도학습 DL 개선폭(+1.0)보다도 크다. 따라서 비학습 기존 알고리즘으로 "통상" 도달 가능한 수준이라는 근거는 공개 문헌에서 찾을 수 없다.

### Gaps
- 다채널 고전 기법(MVDR, GSC 등) 수치는 이번 조사에서 수집하지 않았으므로 단일채널과 비교할 수 없다.
- 고전 기법 중 3점 이상을 보고한 개별 논문을 찾아 "왜 높았는지" 사례를 제시하지는 못했다. 그런 논문 자체를 이번 검색에서 발견하지 못했다.

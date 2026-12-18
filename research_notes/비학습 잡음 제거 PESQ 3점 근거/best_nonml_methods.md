# 비학습(non-ML) 음성 잡음 제거 최상위 방법과 PESQ 3점 근거 조사

> 범위: 2000–2026년 발표된 비학습 단일채널 방법 위주. 비교 대상 챌린지 조건은 16 kHz 단일채널, 3초, 23종 잡음, 입력 SNR 0/5/10/15 dB, 평가는 PESQ-WB(P.862.2) 파일 평균. 팀 현재 성적 1.96(잡음 입력 1.47), 타 팀 2.996.
> 표기: [WB]=P.862.2 wideband, [NB]=P.862 narrowband, [?]=논문에 버전 미기재. "원문 미확인"은 원 논문을 직접 읽지 못한 수치.
> 조사 한계: 도구 호출 약 15회 이내로 진행해, 요청 목록 중 일부(HRNR, IMCRA, So & Paliwal, RPCA 등)는 수치를 직접 확인하지 못했다. 해당 항목은 각 Gaps에 적었다.

## 1. 고전적 단일채널 비학습 방법(Wiener, MMSE-LSA/OM-LSA, 위상 인지, 변조 영역 Kalman)이 보고한 PESQ

### Takeaway
직접 확인한 비학습 단일채널 결과 중 PESQ-WB가 3.0 근처에 이른 것은 없다. 가장 비교하기 좋은 공개 기준인 VoiceBank-DEMAND(입력 SNR 2.5–17.5 dB)에서 고전 Wiener 필터는 WB 2.22(잡음 입력 1.97, +0.25)였다. 위상 인지 및 변조 영역 Kalman 방법은 logMMSE 대비 +0.05~+0.25 정도의 "개선폭"만 보고하며, 그마저 대부분 NB이거나 버전이 기재되지 않았다.

### Cited Findings
- **SEGAN 논문(Pascual et al., Interspeech 2017)의 Wiener 기준선(a priori SNR 기반 Wiener) [WB]**: VoiceBank-DEMAND 테스트셋(잡음 5종, SNR 17.5/12.5/7.5/2.5 dB, 단일채널, 16 kHz). PESQ: Noisy 1.97, Wiener 2.22, SEGAN(DL) 2.16. CBAK: 2.44, 2.68, 2.94. SSNR: 1.68, 5.07, 7.73. 논문은 PESQ를 "ITU-T P.862.2 wide-band 버전"으로 명시했다(PDF 원문 텍스트에서 직접 확인). — [arXiv 1703.09452](https://arxiv.org/pdf/1703.09452)
- **Wang & Brookes, "Model-Based Speech Enhancement in the Modulation Domain"(IEEE/ACM TASLP 2018) [? / P.862 원판 인용이라 NB로 추정]**: TIMIT core test, 16 kHz, F16 잡음과 street 잡음, 전역 SNR −10~15 dB, 단일채널. 결과는 그림으로만 제시된다. 본문에 따르면 F16 잡음에서 MDKR(제안)이 MDKM보다 약 +0.1, logMMSE보다 약 +0.2 높고, MDKFC(So & Paliwal 계열의 colored-noise 변조 Kalman)는 logMMSE보다 약 +0.05 높다. IRM을 학습한 DNN은 MDKFC와 비슷했다. 절대값 표는 없다. — [arXiv 1707.02651](https://arxiv.org/pdf/1707.02651v3)
- **Gerkmann & Krawczyk, 위상 인지 진폭 추정기(IEEE SPL 2013) [? NB로 추정, 원문 표 미확인]**: 위상을 반영하면 babble 잡음에서 기존 진폭 추정기보다 PESQ-MOS가 최대 +0.5 오를 수 있다고 보고했다. 다만 이것은 깨끗한 위상을 아는(oracle) 경우다. 위상을 추정하는 blind 설정에서는 유성음 구간에서 약 +0.25 개선이다. 같은 글은 이전 위상 재구성 방법이 잡음 위상 대비 PESQ를 최대 +0.1 올렸다고 인용한다. — [Gerkmann & Krawczyk SPL 2013 PDF](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-in-journals-pdf/2013-gerkmann-krawczyk-ieee-signal-processing-letters.pdf) (검색 요약으로만 확인, 원문 표 미확인)
- **Krawczyk & Gerkmann, STFT 위상 재구성(TASLP 2014)**: 기본주파수만으로 시간·주파수 방향 위상을 재구성한다. 진폭을 개선하지 않아도 "여러 SNR에서 품질 지표가 개선된다"고 보고했지만, 결과가 약간 합성음처럼 들릴 수 있다고 적었다. 정확한 PESQ 수치는 원문 미확인이다. — [Krawczyk & Gerkmann TASLP 2014 PDF](https://uol.de/fileadmin/user_upload/mediphysik/ag/speech/download/paper/krawczyk_gerkmann_phase_reconstruction_taslp14.pdf)
- **Krawczyk, Rehr & Gerkmann(EUSIPCO 2013)**: 위상 민감 추정과 위상 비민감 추정을 결합하면 진폭만 추정할 때보다 PESQ가 개선된다고 보고했다. 수치는 원문 미확인이다. — [EUSIPCO 2013 PDF](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-for-conf-pdf/2013-krawczyk-rehr-gerkmann-eusipco-marrakech-morocco-sep2013.pdf)
- **Nicolson & Paliwal(JASA 2021)의 구분**: Wiener 필터는 a priori SNR에만 의존하는 선형 이득이다. MMSE-STSA와 MMSE-LSA는 a priori와 a posteriori SNR 모두에 의존하는 비선형 이득이다. — [Nicolson & Paliwal JASA 2021](https://maxwell.ict.griffith.edu.au/spl/publications/papers/jasa21_aaron.pdf) (검색 요약 기준)

### Inferences
- VoiceBank-DEMAND의 입력 SNR(2.5–17.5 dB)은 이 챌린지(0–15 dB)와 비슷하다. 하지만 잡음 입력 PESQ-WB는 1.97로, 챌린지 입력 1.47보다 훨씬 쉬운 조건이다. 그런 데이터에서도 고전 Wiener는 2.22에 그쳤다. 따라서 "비학습 단일채널로 WB 3.0" 주장은 공개 문헌에서 뒷받침되지 않는다.
- 팀의 개선폭(1.47→1.96, +0.49)은 VB-DEMAND의 고전 Wiener 개선폭(+0.25)보다 이미 크다. 위상 인지나 변조 Kalman 같은 최신 비학습 기법도 logMMSE 대비 +0.05~+0.25 수준이다. 이를 모두 더해도 1.96에서 2.99까지 필요한 +1.0에는 크게 못 미칠 것으로 판단한다.
- 같은 신호에서도 NB PESQ(P.862)는 WB(P.862.2)와 수치가 다르다. 그래서 NB나 버전 미기재 논문의 "PESQ 3점대" 주장을 이 챌린지(WB)로 그대로 옮기면 안 된다.

### Gaps
- HRNR(Plapous, Marro & Scalart 2006), TSNR, Cohen OM-LSA/IMCRA(2001–2003), Hendriks/Gerkmann unbiased MMSE noise PSD(2010–2012), So & Paliwal 변조 영역 Kalman(2011)의 원 논문 PESQ 표는 이번 조사에서 직접 확인하지 못했다(원문 미확인). 이 논문들은 대부분 NOIZEUS(8 kHz) 또는 TIMIT에서 NB PESQ를 썼던 것으로 기억하지만, 확인되지 않아 수치를 싣지 않는다.
- 고전 방법(MMSE-LSA, OM-LSA, MS/IMCRA)을 VoiceBank-DEMAND에서 WB로 나란히 비교한 표는 찾지 못했다. 팀이 보유한 Train/Validation에서 직접 재는 편이 더 확실하다.
- 비학습 RPCA, 베이지안/변분 방법, 비학습 NMF 변형의 WB PESQ는 이번 호출 예산 안에서 확인하지 못했다.

## 2. "학습 없음/비지도" 표방 방법(딥 프라이어, 비지도 diffusion 등): 경계 사례

### Takeaway
"비지도" 확산 기반 SE(UDiffSE, DEPSE, DiffUSEEN 등)는 VoiceBank-DEMAND에서 PESQ 3.2~3.43을 보고한다. 그러나 (a) 깨끗한 음성으로 학습한 신경망(NCSN++ 약 5.2M 파라미터) prior를 쓰므로 팀 규칙상 명백히 ML이다. (b) 이 표의 잡음 입력 PESQ가 3.01이어서 WB(통상 1.97)가 아니라 NB 등 다른 척도일 가능성이 크다. 따라서 이 챌린지에는 적용되지 않는다.

### Cited Findings
- **Ayilo, Sadeghi, Serizel, Alameda-Pineda, "Diffusion-based Frameworks for Unsupervised Speech Enhancement"(arXiv 2601.09931, 2026)의 Table I [? 논문에 NB/WB 미기재]**:
  - VoiceBank-DEMAND(테스트 SNR 2.5/7.5/12.5/17.5 dB): Input PESQ 3.01. RemixIT(비지도, 비생성) 2.10. RVAE 3.19. UDiffSE 3.35. UDiffSE+ 3.29. DEPSE-TL 3.41. DiffUSEEN 3.43. ParaDiffUSE-EN 3.41. 지도 학습 SGMSE+ 3.51, Conv-TasNet 3.42(모두 matched 조건).
  - WSJ0-QUT(SNR −5/0/5 dB): Input 1.83. RVAE 2.33. UDiffSE 2.20. DiffUSEEN 2.33. ParaDiffUSE-EN 2.61. 지도 Conv-TasNet 2.86.
  - clean speech prior는 WSJ0 또는 VB의 깨끗한 음성으로 처음부터 학습한 NCSN++ score 모델이다. 잡음 모델은 per-file NMF이거나(ParaDiffUSE) DEMAND/QUT로 학습한 diffusion prior다.
  — [arXiv 2601.09931v2](https://arxiv.org/html/2601.09931v2)
- 같은 계열의 DEPSE(posterior transition modeling)도 diffusion posterior sampling에 NMF 잡음 모델을 결합한다. — [Moonlight 리뷰(2차 자료)](https://www.themoonlight.io/review/posterior-transition-modeling-for-unsupervised-diffusion-based-speech-enhancement)

### Inferences
- 이 표의 VB-DEMAND Input 3.01은 SEGAN 논문의 WB 1.97과 크게 다르다. 따라서 3.4대 수치는 WB 척도가 아닐 가능성이 높다(추정이며, 논문이 버전을 밝히지 않았다).
- 이 방법들은 "학습된 모델 + per-file NMF"를 함께 쓰므로 팀 규칙(학습 모델 금지, per-file NMF 금지)을 두 번 위반한다. 참고용 경계 사례로만 분류한다.
- 같은 표에서 학습 prior 없이 잡음 쪽만 비지도인 RemixIT는 VB에서 2.10이었다. "비지도" 표시만으로 높은 PESQ가 보장되지 않는다.

### Gaps
- Deep Image Prior 계열(학습되지 않은 신경망을 파일별로 최적화하는 방법)의 음성 SE WB PESQ는 이번 조사에서 확인하지 못했다.

## 3. 다채널 고전 빔포밍(MVDR, MWF)과 PESQ ≥ 3

### Takeaway
CHiME-3 계열에서 찾은 다채널 결과의 PESQ는 2~2.8 범위였다. 3.0 이상을 보고한 비학습 MVDR/MWF 결과는 찾지 못했다. 어느 쪽이든 단일채널 챌린지에는 적용되지 않는다.

### Cited Findings
- CHiME-3 test set: BeamformIt(비학습 delay-and-sum) PESQ 2.19, MESSL+LSTM(학습 포함) 2.80. — [arXiv 2012.03388](https://arxiv.org/pdf/2012.03388v1.pdf) (검색 요약 기준, 원문 표 미확인)
- 마스크 기반 MVDR(마스크는 학습 모델이 추정, 6마이크): CHiME-3 real eval에서 PESQ 1.57→2.49. — [arXiv 2012.02191](https://arxiv.org/pdf/2012.02191) (검색 요약 기준, 원문 미확인)
- TU Graz의 CHiME-3 후처리 필터: CHiME-3 기준선 대비 PESQ 상대 +18.28%(절대값 아님). — [graz.elsevierpure.com PDF](https://graz.elsevierpure.com/files/2741686/pfeifenberger.pdf) (검색 요약 기준)

### Inferences
- 다채널은 공간 정보를 쓰는데도 실제 잡음 환경에서 WB 3.0을 넘기 어렵다. 단일채널 비학습으로 3.0을 기대하기는 더 어렵다.

### Gaps
- 시뮬레이션 조건(정확한 RIR과 noise covariance를 아는 oracle MVDR)의 PESQ는 확인하지 못했다. 그런 조건에서는 3 이상이 나올 수도 있지만 근거는 없다.

## 4. Oracle/이상적 조건(oracle Wiener, IRM)의 PESQ 상한

### Takeaway
VoiceBank-DEMAND나 이와 유사한 조건에서 oracle IRM/Wiener의 WB-PESQ를 표로 제시한 1차 출처는 이번 조사에서 찾지 못했다. 팀은 깨끗한 참조 음성을 갖고 있으므로 Train 셋에서 oracle Wiener(IRM, α=2)와 oracle 잡음 PSD + MMSE-LSA를 직접 계산하는 편이 가장 확실한 상한 근거다.

### Cited Findings
- SiSEC 2018은 oracle 시스템을 "필터링 성능의 상한"으로 정의한다. IRM에서 α=2인 경우가 Wiener 필터, α=1인 경우가 magnitude ratio mask다. — [arXiv 1804.06267](https://arxiv.org/pdf/1804.06267)
- IRM, cIRM, PSM, ORM의 PESQ를 비교한 연구가 있지만 −3 dB 혼합에서 측정했고 VoiceBank가 아니다. 그 연구에서는 cIRM(위상 포함)이 IRM보다 품질 개선이 크다. — [arXiv 1709.00917](https://arxiv.org/pdf/1709.00917) (검색 요약 기준, 원문 표 미확인)
- Gerkmann & Krawczyk(2013)에 따르면 깨끗한 위상(oracle)을 알면 진폭 추정기보다 PESQ-MOS가 최대 +0.5 오른다. 위상 정보만으로 얻을 수 있는 상한의 대략적 크기다. — [SPL 2013 PDF](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-in-journals-pdf/2013-gerkmann-krawczyk-ieee-signal-processing-letters.pdf)

### Inferences
- 팀의 잡음 PSD/SNR 추정을 oracle로 바꾼 값(예: 진짜 잡음 PSD + 현재 LSA 이득)과 현재 1.96의 차이가 "추정 오차 때문에 잃는 몫"이다. 이 차이가 1.0보다 작다면 현재 구조(진폭만 다루는 이득 함수)로는 2.99에 도달하는 것이 원리적으로 불가능하다는 직접 증거가 된다.

### Gaps
- VB-DEMAND나 DNS 조건의 oracle IRM WB-PESQ 수치를 담은 1차 출처는 확인하지 못했다(조사 예산 내 미발견).

## 5. 챌린지(DNS, CHiME 등)에서 비DL 출품작의 상위권 여부

### Takeaway
INTERSPEECH 2020 DNS Challenge는 학습 기반 NSNet을 기준선으로 썼고, 28개 출품(19팀) 중 비DL 출품작이 상위권에 오른 기록은 원문에서 확인되지 않았다. 고전 SE는 비정상 잡음 억제에서 DL에 밀린다는 것이 주최 측의 전제였다.

### Cited Findings
- DNS 2020의 기준선은 RNN(GRU) 기반 NSNet이다. 주최 측은 NSNet이 "기존(conventional) SE 방법보다 개선됨"을 대규모 주관 평가로 보였다고 적었다. 출품은 28개(19팀)였다. 순위는 P.808 MOS로 매겼고, PESQ로 매기지 않았다. — [arXiv 2005.13981](https://arxiv.org/pdf/2005.13981) (PDF 원문 텍스트 확인)
- 블라인드 잡음 세트의 P.808 MOS는 2.85였고, Phase 2 최고 팀(NRT)은 MOS 3.52(dMOS +0.67)였다. 주최 측은 이 팀이 DL을 썼는지 밝히지 않았다. — [arXiv 2005.13981](https://arxiv.org/pdf/2005.13981) (검색 요약 기준. 표는 PDF 텍스트 추출에서 누락되어 원문 표 미확인)
- DNS 3부터는 평가가 P.835로 바뀌었다. — [arXiv 2101.01902](https://arxiv.org/pdf/2101.01902.pdf) (검색 요약 기준)

### Inferences
- DNS, CHiME 등 주요 챌린지 상위권은 사실상 모두 학습 기반이다. 이 챌린지에서 2.996을 기록한 타 팀도 학습 모델을 썼거나, 비학습이라도 문헌에 없는 매우 특수한 처리(예: 데이터 특성 활용)를 했을 가능성이 높다. 이것은 추정이다.

### Gaps
- CHiME, REVERB, Clarity, L3DAS에서 비DL 출품작의 순위와 점수는 이번 조사에서 확인하지 못했다(REVERB 2014에는 비DL 다채널 출품이 많았던 것으로 기억하지만 원문 미확인).

## 종합 판단(요약)
- 확인된 비학습 단일채널 방법 중 WB PESQ ≥ 2.99를 보고한 것은 없다. 가장 직접 비교할 수 있는 기준은 VB-DEMAND의 Wiener [WB] 2.22(잡음 1.97)다.
- PESQ 3 이상을 보고한 사례는 세 가지로 나뉜다. (a) 학습 prior를 쓰는 "비지도" diffusion(규칙 위반이며 척도도 NB 또는 미기재 가능성), (b) 위상이나 잡음을 oracle로 가정한 상한, (c) DL 모델이다.
- 팀의 개선폭 +0.49는 고전 방법으로서는 이미 높은 편이다. 남은 후보(위상 인지 진폭 추정, 고조파 모델 기반 위상 재구성, 변조 영역 Kalman)의 문헌상 이득은 각각 +0.05~+0.25 수준이다. 이를 더해도 2.99에는 이르지 못할 가능성이 크다.

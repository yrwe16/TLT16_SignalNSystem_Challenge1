# 비학습 잡음 제거는 PESQ-WB 3점에 닿지 못한다

**결론부터 말한다. 공개 문헌에서 ML/DL 없이 단일채널 잡음 제거로 PESQ-WB(P.862.2) 2.99 이상을 "보통" 받는 알고리즘은 찾지 못했다.** 원문 표로 확인한 고전 기법 최고치는 VoiceBank-DEMAND에서 MMSE-LSA의 **WB 2.38**이다. 이 데이터의 잡음 입력은 WB 1.97로, 우리 챌린지(WB 1.47)보다 쉽다. 고전 기법의 개선폭은 데이터셋이 바뀌어도 **+0.2~+0.45**에 머문다. 우리 파이프라인의 개선폭(Train WB 1.47→1.963, +0.49)은 이미 그 상단이다. 반면 1위 2.9959는 잡음 입력 대비 약 **+1.53**이다. 이는 VoiceBank-DEMAND의 최신 지도학습 DL(MP-SENet +1.53, CMGAN +1.44)과 같은 크기다. 더 어려운 데이터에서 나온 값이라는 점까지 감안하면 더 크다. 우리 자체 오라클도 같은 방향을 가리킨다. 참 잡음 주기도를 넣어도 WB 2.378이다. 즉 "잡음을 완벽히 아는 진폭 이득"으로도 3점에 0.6 모자란다. "PESQ 3점대 고전 기법"이라는 말이 보이면 NB 척도, 높은 SNR만 보고, oracle 정보, 학습 prior 중 하나일 가능성이 크다. 현실적인 비학습 목표는 WB 2.0~2.2 범위로 본다(추론). 3점 문제를 우리 데이터로 결론 내는 측정은 이틀 안에 할 수 있다.

## 척도가 다르면 "3점"도 다른 숫자다

PESQ에는 세 가지 점수가 있다. P.862 raw, P.862.1(NB MOS-LQO), P.862.2(WB MOS-LQO)다. 같은 신호에서도 값이 다르다. 16 kHz 시험에서 P.862.2와 P.862.1은 **평균 0.41, RMSE 0.61** 차이가 났다 ([Navigating PESQ, arXiv 2505.19760](https://arxiv.org/html/2505.19760v2)). 잡음 음성에서는 WB가 NB보다 훨씬 낮다. DNS 2020 synthetic no-reverb의 잡음 입력은 **WB 1.582 / NB 2.454**였다. 차이가 0.87이다 ([FullSubNet, arXiv 2010.15508](https://ar5iv.labs.arxiv.org/html/2010.15508)). 품질이 좋아지면 차이가 줄어든다. FullSubNet 출력은 WB 2.777 / NB 3.305로 차이가 0.53이었다(같은 출처).

그래서 NB나 버전 미기재 논문의 "PESQ 3점"을 WB로 옮기면 안 된다. 좋은 예가 비지도 diffusion 표다. 이 표는 VoiceBank-DEMAND 잡음 입력을 **3.01**로 적었다(NB/WB 미기재) ([Ayilo et al., arXiv 2601.09931](https://arxiv.org/html/2601.09931v2)). 같은 데이터의 WB 값은 1.97이다 ([SEGAN, arXiv 1703.09452](https://arxiv.org/pdf/1703.09452)). 따라서 그 표의 UDiffSE 3.35, DiffUSEEN 3.43은 WB가 아닐 가능성이 크다(추론). 게다가 이 방법들은 깨끗한 음성으로 학습한 NCSN++ prior와 per-file NMF를 쓴다. 우리 팀 규칙을 두 번 어긴다. 경계 사례로만 본다.

구현 차이는 상대적으로 작다. python `pesq`(ludlows)와 ITU C 코드는 둘 다 Corrigendum 2 미적용 P.862.2이고 **RMSE 0.03**으로 거의 같다 ([Navigating PESQ](https://arxiv.org/html/2505.19760v2)). Corrigendum 2를 적용하면 값이 크게 바뀐다(RMSE 0.56, 최대 1.30, 같은 출처). VoiceBank-DEMAND 논문들과 우리 점수는 같은 계열 척도로 보인다. 다만 주최 측의 정확한 구현은 확인하지 않았다. WB MOS-LQO 상한은 약 4.64다. 매핑 계수는 원문 미확인이다(노트 계산). VoiceBank-DEMAND clean의 WB 4.64가 이를 뒷받침한다 ([arXiv 2402.16321](https://arxiv.org/pdf/2402.16321)).

## 고전 기법은 쉬운 데이터에서도 WB 2.4를 넘지 못했다

가장 직접 비교할 수 있는 공개 기준은 VoiceBank-DEMAND다. 16 kHz, 824개 파일, 입력 SNR 2.5/7.5/12.5/17.5 dB, DEMAND 잡음 5종이다. 아래 값은 모두 WB(P.862.2)다.

| 방법 | 종류 | PESQ-WB | 잡음 입력 대비 | 출처 |
|---|---|---|---|---|
| 잡음 입력 | – | 1.97 | 0 | [SEGAN](https://arxiv.org/pdf/1703.09452) |
| MMSE-STSA (Ephraim–Malah 1984) | 고전 | 2.19 | +0.22 | [MetricGAN-U](https://arxiv.org/pdf/2110.05866) |
| Wiener (a priori SNR, Loizou 구현) | 고전 | 2.22 | +0.25 | [SEGAN](https://arxiv.org/pdf/1703.09452) |
| Martin minimum statistics + 공통 이득 | 고전 | 2.12 | +0.15 | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) |
| MCRA + 공통 이득 | 고전 | 1.80 | −0.17 | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) |
| **MMSE-LSA (Ephraim–Malah 1985)** | 고전 | **2.38** | **+0.41** | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) |
| MMSE-LSA, 앞 무음 trim | 고전 | 1.81 | −0.16 | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) |
| MetricGAN-U (비지도 DL) | DL | 2.45 | +0.48 | [MetricGAN-U](https://arxiv.org/pdf/2110.05866) |
| Demucs | 지도 DL | 2.95 / 3.07 | +0.98 / +1.10 | [arXiv 2402.16321](https://arxiv.org/pdf/2402.16321) / [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112) |
| Speaker-Aux Transformer | 지도 DL | 2.99 | +1.02 | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) |

arXiv 1904.07612 표는 PDF 추출에서 행과 숫자가 어긋나 노트에서 재구성했다. Wiener 행이 SEGAN 표와 정확히 일치해 정렬을 검증했다. Demucs는 두 표가 2.95와 3.07로 다르다. 원인은 원문 미확인이다.

이 표에서 세 가지를 읽는다. 첫째, **WB 2.99는 VoiceBank-DEMAND에서 지도학습 DL이 처음 도달한 선**이다. 둘째, 같은 이득이라도 잡음 추정기에 따라 1.80~2.21로 0.4 차이가 난다. 셋째, MMSE-LSA는 앞부분 무음을 잘라내면 2.38에서 **1.81**로 떨어진다. 클립 앞의 잡음 구간이 초기 추정에 결정적이라는 뜻이다. 3초 클립을 다루는 우리에게 직접 관련된 사실이다.

다른 데이터에서도 그림은 같다. CHiME-4 단일채널에서 OM-LSA는 1.267→1.514(+0.25, NB/WB 미기재)였다 ([arXiv 1901.09146](https://arxiv.org/html/1901.09146v2)). NOIZEUS(8 kHz, NB)에서 PROSE 그래프의 PESQ 이득은 대략 0.2~0.6이다. 그래프 판독이라 부정확하다 ([PROSE, arXiv 1710.03975](https://arxiv.org/pdf/1710.03975)). 0 dB 키보드 잡음에서는 logMMSE 1.13, Wiener-as 1.03 수준이다(NB 추정, 원문 미확인) ([Duan et al. 2012](https://www.mit.edu/~paris/pubs/duan-interspeech2012.pdf)). 다채널도 3점을 보장하지 않는다. CHiME-3에서 비학습 BeamformIt은 2.19였다(검색 요약 기준, 원문 미확인) ([arXiv 2012.03388](https://arxiv.org/pdf/2012.03388v1.pdf)). 대회 기록도 같다. DNS 2020은 학습 기반 NSNet을 기준선으로 두었다. 주최 측은 NSNet이 기존 SE 방법보다 낫다고 적었다 ([arXiv 2005.13981](https://arxiv.org/pdf/2005.13981)). 비DL 출품작이 상위권에 오른 기록은 확인하지 못했다.

검색 범위에는 한계가 있다. HRNR, TSNR, OM-LSA/IMCRA 전체 시스템, So & Paliwal 변조 Kalman, subspace/KLT의 WB 표는 원문 미확인이다. "없다"를 증명한 것은 아니다. 그러나 확인된 모든 수치가 같은 범위에 몰려 있다.

## DL 개선폭 "+1.0"은 구세대 수치이고, 최신은 +1.44~+1.53이다

노트끼리 수치가 엇갈린다. classical_benchmarks 노트는 "VoiceBank 최상위 지도학습 DL 개선폭(+1.0)"이라고 적었다. pesq_scale_conditions 노트는 MP-SENet 3.50, CMGAN 3.41을 적었다. 노트의 원 수치로 다시 계산했다.

| 시스템 | VB-DEMAND PESQ-WB | 잡음 입력 1.97 대비 | 출처 |
|---|---|---|---|
| Demucs | 2.95 (또는 3.07) | +0.98 (또는 +1.10) | [arXiv 2402.16321](https://arxiv.org/pdf/2402.16321), [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112) |
| Speaker-Aux Transformer | 2.99 | +1.02 | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) |
| PHASEN | 2.99 | +1.02 | [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112) |
| MetricGAN+ | 3.15 | +1.18 | [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112) |
| CMGAN | 3.41 | +1.44 | [CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112) |
| MP-SENet | 3.50 | +1.53 | [arXiv 2305.13686](https://arxiv.org/abs/2305.13686) |

산술은 두 노트 모두 맞다. 문제는 라벨이다. **+1.0은 Demucs, Speaker-Aux, PHASEN 같은 2019~2020년 모델의 개선폭이다. "최상위"가 아니다.** 현재 최상위 지도학습 DL의 개선폭은 **+1.44(CMGAN)~+1.53(MP-SENet)**이다. 이 보고서는 이 값을 쓴다. 참고로 DNS 2020 no-reverb(잡음 입력 WB 1.582)에서 FullSubNet은 WB 2.777로 **+1.20**이었다 ([FullSubNet](https://ar5iv.labs.arxiv.org/html/2010.15508)). 단순 MSE로 학습한 NCSN++ 모델은 VB-DEMAND에서 WB 2.78로 +0.81이었다 ([PESQetarian, arXiv 2406.03460](https://arxiv.org/html/2406.03460v1)).

## 2.996이 뜻하는 것: DL급 개선폭을 더 어려운 데이터에서 냈다(추론)

이 절은 전부 추론이다. 1위의 방법은 공개되지 않았다. 또 상위 팀이 ML 금지 규칙을 따르는지도 우리는 모른다. 우리 "ML 금지"는 팀 규칙이다.

리더보드를 Train 잡음 입력 WB 1.47 기준 개선폭으로 바꾸면 다음과 같다. 숨은 셋의 잡음 입력 값은 모르므로 Train 값으로 대신했다.

| 순위 | 숨은 셋 PESQ-WB | 1.47 대비 (근사) | 문헌상 같은 크기 |
|---|---|---|---|
| 1위 | 2.9959 | +1.53 | MP-SENet(VB, +1.53), CMGAN(+1.44) |
| 2위 | 2.7579 | +1.29 | FullSubNet(DNS, +1.20), MetricGAN+(+1.18) |
| 군집 | 2.03~2.11 | +0.56~+0.64 | 고전 기법 상단(+0.25~+0.49) 약간 위 |
| 우리 (9위) | 1.9652 | +0.50 | MMSE-LSA(VB, +0.41) |

같은 개선폭이라도 우리 데이터에서는 더 어렵다. 잡음 입력이 1.47로 VB-DEMAND(1.97)보다 0.5 낮다. 0 dB 구간이 있고 잡음이 23종이다. 따라서 1위 2.996은 **최신 지도학습 DL과 같거나 더 큰 개선**을 뜻한다. 2위도 본격 DL 수준이다. 2.03~2.11 군집만 고전 기법으로 설명할 수 있다.

설명 가능한 시나리오는 세 가지다. 첫째, 학습 모델(사전학습 SE 모델 포함)을 썼다. 가장 단순한 설명이다. 둘째, 문헌에 없는 데이터 특성을 활용했다. 예를 들면 잡음 종류나 클립 구조의 규칙성이다. 셋째, PESQ 측정 경로의 취약점이 점수를 부풀렸다. 다음 절에서 다룬다. 우리 오라클이 첫째와 둘째 사이를 가른다. 참 잡음 주기도를 줘도 2.378이다(팀 내부 측정, WB). 즉 잡음 정보를 완벽히 얻는 것만으로는 진폭 이득 구조에서 3점이 나오지 않는다. 3점에는 음성 쪽 정보(칸별 음성 파워)가 필요하다. 이상적 비율 마스크(IRM)가 WB 3.4~4.4인 것이 그 증거다(팀 내부 측정). 음성 쪽 정보를 대량으로 학습하는 것이 바로 DL이다.

## PESQ에는 알려진 취약점이 있다: 원인 후보일 뿐, 따라 할 대상이 아니다

PESQ는 신호 품질과 무관한 조작에 크게 반응할 수 있다. 이것은 공개된 사실이다. PESQetarian 논문은 VB-DEMAND에서 두 가지를 보였다 ([de Oliveira et al., Interspeech 2024, arXiv 2406.03460](https://arxiv.org/html/2406.03460v1)). PESQ만 손실로 학습한 모델은 **WB 3.82**를 받았다. 그러나 POLQA 1.46, SI-SDR −19.8 dB로 잡음 입력보다 나빴고 청취 시험에서 최하위였다. 또 **첫 샘플 하나만 큰 고정값으로 바꾸면 WB 3.46 ± 0.71**이 나왔다. 저자들은 이를 리더보드 4위 수준이라 적었다. 원인은 PESQ의 레벨 정렬이 제곱합을 써서 이상치에 민감하다는 점이다. 첫 샘플의 click은 Hann 창에서 0이 곱해져 disturbance 계산에서 빠진다. 레벨 추정을 85-percentile로 바꾸면 이 트릭이 막혔다(torch-pesq 기준). 3.46이 공식 구현으로 잰 값인지는 원문으로 확정하지 못했다. CMGAN 저자들도 MetricGAN+가 PESQ 3.15이면서 SSNR이 1 dB 미만이라고 지적했다 ([CMGAN](https://ar5iv.labs.arxiv.org/html/2209.11112)).

이 사실은 이상하게 높은 점수의 **대안 설명 하나**로만 기록한다. 1위 팀이 이렇게 했다는 증거는 없다. **우리 팀은 이 방법을 쓰지 않는다.** 이유는 세 가지다. 실제 음질을 떨어뜨린다. 잡음 제거라는 챌린지의 취지를 어길 가능성이 높다. 결과물이 청취 검증을 통과하지 못한다. 상위 점수가 이런 효과로 의심되면 조교(TA)에게 문의할 사안이다. 우리가 복제할 사안이 아니다.

## 우리 팀에 주는 의미: 목표는 2.0~2.2, 결론은 측정으로 낸다

**현실적인 비학습 목표 범위는 숨은 셋 WB 2.0~2.2다(추론).** 근거는 셋이다. 우리 개선폭은 이미 문헌 고전 기법의 상단이다. 참 잡음 주기도 오라클이 2.378이다. 그런데 이 오라클은 주기도의 산포(약 5.6 dB)까지 아는 값이라 어떤 PSD 추정기도 닿을 수 없다(이전 라운드 분석). 그리고 2.03~2.11 군집이 이 범위에 있다. 남은 거리를 SNR별로 보면 우리 개선폭은 0/5/10/15 dB에서 +0.28/+0.44/+0.52/+0.57이다(팀 내부 측정, WB). 0 dB 구간 개선이 가장 작다.

문헌이 뒷받침하는 비학습 지렛대와 보고된 이득은 다음과 같다. 대부분 NB이거나 버전 미기재다. 기준선도 우리보다 약하다. 그래서 우리 데이터의 WB 이득은 이보다 작을 것으로 본다.

| 지렛대 | 보고된 이득 | 척도 | 출처 | 우리 상태 |
|---|---|---|---|---|
| Wiener → MMSE-LSA | +0.16 (2.22→2.38) | WB, VB-DEMAND | [SEGAN](https://arxiv.org/pdf/1703.09452), [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) | 적용됨 |
| 잡음 추정기 선택 | 같은 이득에서 최대 0.41 차이 | WB, VB-DEMAND | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) | SPP 적용됨 |
| 앞 무음으로 초기 잡음 추정 | trim 시 −0.57 | WB, VB-DEMAND | [arXiv 1904.07612](https://arxiv.org/pdf/1904.07612) | 점검 대상 |
| 위상 인지 진폭 추정 (blind) | 유성 구간 약 +0.25 | NB 추정, 원문 표 미확인 | [Gerkmann & Krawczyk 2013](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-in-journals-pdf/2013-gerkmann-krawczyk-ieee-signal-processing-letters.pdf) | 미시도 |
| 위상 인지 (oracle 위상) | 최대 +0.5 (babble) | NB 추정, 원문 표 미확인 | 같은 출처 | 상한 참고 |
| 변조 영역 Kalman ξ | logMMSE 대비 약 +0.2 (F16) | 미기재, 그림 판독 | [Wang & Brookes, arXiv 1707.02651](https://arxiv.org/pdf/1707.02651v3) | 미시도 |
| 고조파 기반 위상 재구성 | "개선"만 보고, 수치 원문 미확인 | – | [Krawczyk & Gerkmann 2014](https://uol.de/fileadmin/user_upload/mediphysik/ag/speech/download/paper/krawczyk_gerkmann_phase_reconstruction_taslp14.pdf) | 미시도 |

이 이득을 모두 더해도 +1.0에는 크게 못 미친다(추론). 이 지렛대들은 2.0~2.2 목표 안에서 의미가 있다.

질문을 우리 데이터로 결론 내는 측정은 다섯 가지다. 모두 Train의 깨끗한 참조 음성으로 할 수 있다. 첫째, **oracle Wiener(IRM, α=2)와 magnitude ratio mask(α=1)**를 SNR별로 잰다. SiSEC 2018이 이 둘을 필터링 상한으로 정의한다 ([arXiv 1804.06267](https://arxiv.org/pdf/1804.06267)). 기존 IRM 3.4~4.4 값을 같은 정의로 고정하는 작업이다. 둘째, **음성 PSD 오라클**을 잰다. 잡음 추정은 지금 그대로 두고, LSA의 ξ에만 참 음성 파워 |S|²/λ_N을 넣는다. 이 값이 3을 넘으면 3점은 "음성 모델 문제"다. 넘지 못하면 현재 이득 구조로는 원리적으로 불가능하다. 셋째, **평활한 참 잡음 PSD 오라클**을 잰다(예: 0.95/0.05 재귀 평균) ([Chinaev et al., ICASSP 2012](https://groups.uni-paderborn.de/nt/pubs/2012/ChKrDaHa12.pdf)). 이것이 잡음 추정으로 실제 얻을 수 있는 상한이다. 넷째, 둘째와 셋째를 합친 **두 오라클 동시** 값을 잰다. 다섯째, 우리 출력과 잡음 입력의 **NB(P.862.1)와 WB를 함께** 잰다. 그러면 논문 속 NB "3점"을 우리 WB로 환산할 수 있다.

## 결론

질문의 답은 "아니다"다. 다만 이유가 중요하다. 고전 기법이 약해서만이 아니다. 우리 오라클이 보여 주듯, 3점의 열쇠는 잡음 쪽이 아니라 음성 쪽 정보에 있다. 잡음을 완벽히 알아도 2.38이고, 음성까지 알면 3.4 이상이다. 비학습 방법이 음성 쪽 정보를 얻는 수단은 위상, 고조파, 변조 영역 모델 같은 손으로 만든 음성 모델뿐이다. 그 문헌상 이득은 0.1~0.25 단위다. 따라서 1위와의 차이 1.0을 좁히는 경쟁은 비학습 규칙 아래에서는 성립하지 않는다(추론).

실질적인 판단은 이렇다. 우리 목표는 1위가 아니라 2.03~2.11 군집을 넘는 것이다. 그 거리는 약 +0.07~+0.15로, 문헌상 지렛대로 닿을 수 있는 범위다. 음성 PSD 오라클 측정 하나로 남은 이득이 잡음 쪽인지 음성 쪽인지 정해진다. 그 결과로 다음 라운드의 투자 방향을 고르면 된다.

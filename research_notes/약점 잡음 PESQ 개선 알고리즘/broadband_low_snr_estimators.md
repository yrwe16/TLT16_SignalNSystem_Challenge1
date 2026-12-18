# Non-ML single-channel estimators for stationary broadband noise at low SNR (PESQ-WB focus)

Scope note: our system is 16 kHz, STFT 32 ms / 8 ms hop, MMSE-LSA + bidirectional decision-directed (DD) a priori SNR, good noise PSD. Train PESQ-WB ~1.61-1.62 on aircraft_cockpit / broadband_noise / hf_channel. A true-noise-periodogram oracle reaches only 1.77-1.83, while an ideal ratio mask (noisy phase) reaches 3.4-3.8. So the open question is the per-cell speech power / gain, not the noise PSD.

Marking used below:
- **[VERIFIED]**: the statement was checked in this session against the full text or abstract linked next to it.
- **[UNVERIFIED]**: the statement comes from background knowledge or a secondary summary and was not checked against the primary text in this session. Check it before relying on it.

Search budget: about 20 tool calls. Several primary PDFs could not be read (they are compressed, and the Plapous ICASSP 2005 PDF host refused the connection). So many exact PESQ tables are listed as gaps. Nothing here was invented.

## Q1. Better a priori SNR / speech presence without learning (TSNR/HRNR, Kalman/AR, subspace, perceptual and beta-order, MAP, 2-D smoothing, SPU)

### Takeaway
All the classical a priori SNR and gain-function refinements report gains over DD with Ephraim-Malah STSA or LSA. But none of the sources found reports **PESQ-WB** gains of +0.2 or more over a well-tuned LSA on stationary broadband noise at 0-10 dB. Most report segSNR, cepstral distance (CD), Itakura-Saito distance, NB PESQ or listening tests. The most promising non-ML families for a "structure-aware" speech estimate are:
- (a) HRNR (harmonic regeneration), which feeds a harmonic prior into the a priori SNR;
- (b) Kalman filtering with AR/LPC speech models, especially the modulation-domain KF, which beat Log-MMSE and OMLSA in NB-PESQ on white and F16 noise.

Both inject speech structure that DD lacks, which matches our diagnosis.

### Cited Findings

**TSNR and HRNR (Plapous, Marro & Scalart 2006)**
- Citation [VERIFIED]: C. Plapous, C. Marro, P. Scalart, "Improved Signal-to-Noise Ratio Estimation for Speech Enhancement," IEEE TASLP 14(6):2098-2108, 2006 (DOI 10.1109/TASL.2006.872621 [UNVERIFIED DOI]) — [catalog](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi.dedup.....070ba5f7dbe77a42a4e409ec4c66efc2)
- TSNR principle: step 1 computes the DD a priori SNR and gain G_DD. Step 2 re-estimates the a priori SNR for the *current* frame as ξ_TSNR(k,l) = |G_DD(k,l)·Y(k,l)|² / λ_N(k,l). This removes the one-frame delay ("reverberation") of DD and preserves onsets and offsets — [Plapous et al. summary](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi.dedup.....070ba5f7dbe77a42a4e409ec4c66efc2); [ScienceDirect/ISC record](https://search.isc.ac/inventory/49/788386.htm)
- HRNR principle: take the TSNR output s_hat(t) and apply a nonlinearity (half- or full-wave rectification, s_harmo = NL(s_hat)). This regenerates harmonics that the gain suppressed. A new a priori SNR is formed as ξ_HRNR = [ρ·|G_TSNR·Y|² + (1−ρ)·|S_harmo|²] / λ_N, and a Wiener gain is applied — [same sources](https://search.isc.ac/inventory/49/788386.htm). The ρ mixing form and the Wiener final gain are [UNVERIFIED]; they come from memory of the paper.
- Reported results: HRNR is better than TSNR in **CD and segmental SNR** under all noise conditions. Listeners always preferred HRNR to TSNR, with larger gains for street and car noise than for babble. **No PESQ was found in the accessible text** — [secondary summary of Plapous 2006](https://core.ac.uk/download/72805701.pdf)
- Patent: TSNR/HRNR are covered by France Telecom patents [VERIFIED existence, claims not read]:
  - [US7359838B2 "Method of processing a noisy sound signal..."](https://patents.google.com/patent/US7359838)
  - [EP1789956B1](https://patents.google.com/patent/EP1789956B1/en%01rdf_load_stackoverflow)
- Code: a MATLAB File Exchange entry "Wiener filter for Noise Reduction and speech enhancement" (#24462, by P. Scalart) implements DD, TSNR and HRNR — [MathWorks FEX](https://www.mathworks.com/matlabcentral/fileexchange/24462-wiener-filter-for-noise-reduction-and-speech-enhancement). The author and contents are [UNVERIFIED]; the FEX BSD-style licence is [UNVERIFIED].
- Later use with Log-MMSE: a Univ. of Baghdad paper combines Log-MMSE with HRNR and evaluates PESQ and STOI on stationary and non-stationary noise. It reports "acceptable" PESQ. Its numbers and baseline are not confirmed; it is low-tier evidence — [Iraqi J. Sci.](https://www.ijs.uobaghdad.edu.iq/index.php/eijs/article/download/11171/6712/143868)

**Kalman filtering with AR/LPC speech models**
- Modulation-domain Kalman filter (MDKF; Dionelis & Brookes, "Phase-Aware Single-Channel Speech Enhancement with Modulation-Domain Kalman Filtering," IEEE/ACM TASLP 2018, arXiv 1708.02171) — [arXiv](https://arxiv.org/pdf/1708.02171) [VERIFIED from full-text extraction]
  - Principle: the STFT amplitude (or log-amplitude) trajectory in each frequency bin is modelled as an AR process across frames, and a KF tracks it. Variants:
    - "ST": speech-only tracking;
    - "SNT": also tracks the noise log-spectrum;
    - "SNPT": also tracks phase.
  - The model uses the phase-factor distribution, where the cos of the speech/noise phase difference α ∈ [−1,1]. Assuming α ∈ [−1,1] beats additive-power (α=0) "by a large margin" in PESQ, and the benefit is largest at low SNR.
  - Evaluation: PESQ is ITU-T P.862 (**narrowband PESQ**) plus composite SIG/BAK/OVRL. Noises are car, babble, **F16** and **white**.
  - Results: on white noise, ST beats **Log-MMSE and OMLSA in ΔPESQ for −10 < SNR ≤ 30 dB**. On F16, ST also beats both baselines over most of the SNR range. Results are given only as figures; the text shows no numeric per-SNR gaps.
  - Example from the text: at 20 dB white noise, ST's frequent-best and frequent-worst ΔPESQ are 1.41 and 0.79.
  - Composite ΔOVRL (Table II, three SNR levels):

    | Method | ΔOVRL |
    |---|---|
    | SNPT | 0.23 / 0.49 / 0.61 |
    | Log-MMSE | 0.06 / 0.22 / 0.34 |
    | OMLSA | −0.11 / 0.19 / 0.43 |

  - Oracle-noise variant: babble median ΔPESQ at 15 dB = 1.08.
  - Caveat: the AR coefficients of the modulation-domain model are estimated per segment from noisy data in the main variants. I did not confirm that no trained prior is involved in every variant [UNVERIFIED]; check before adopting under the no-ML rule.
- Iterative and LPC-improved KF: Griffith (Paliwal group) papers report that an iterative KF with improved LPC estimation beats conventional iterative and non-iterative KF, MMSE-STSA and phase spectrum compensation (PSC) in PESQ on NOIZEUS. The classic iterative LPC (Lim-Oppenheim/Gibson) yields musical residual noise after 3-4 iterations — [Griffith IS2010 KF paper](https://maxwell.ict.griffith.edu.au/spl/publications/papers/is10_kalman.pdf) (from a search summary; numbers not read).
  - Note: later Griffith papers (e.g. "DeepLPC") use DNN-estimated LPC, which is excluded under our no-ML constraint — [DeepLPC](https://maxwell.ict.griffith.edu.au/spl/publications/papers/ieeeaccess21_sujan_deeplpc.pdf)

**Subspace methods**
- Hu & Loizou, "A generalized subspace approach for enhancing speech corrupted by colored noise," IEEE TSAP 11(4):334-341, 2003. It is a non-unitary transform from simultaneous diagonalization of the speech and noise covariances, with built-in prewhitening. It generalizes Ephraim & Van Trees (1995, white noise) — [ISC record](https://manuscript.isc.ac/Inventory/49/801493.htm); [dblp](https://dblp.uni-trier.de/rec/journals/taslp/HuL03.html)
- Griffith comparative evaluation: for the **white noise** case, KLT gave the best objective quality scores, but its ASR performance was poor — [Paliwal et al. comparative evaluation (typeset mirror)](https://typeset.io/pdf/comparative-evaluation-of-speech-enhancement-methods-for-1gpxvvso6c.pdf) (secondary summary; the exact metric and numbers were not read).
- Hu & Loizou 2007 ran a P.835 subjective comparison of 13 algorithms in four classes: spectral subtractive, subspace (KLT, pKLT), statistical-model (incl. logMMSE, MMSE-SPU) and Wiener-type. It used NOIZEUS (car, street, babble, train noise at 5 and 10 dB; the noise list is [UNVERIFIED]) — Speech Commun. 49(7-8):588-601, DOI 10.1016/j.specom.2006.12.006 — [Bohrium record](https://www.bohrium.com/paper-details/subjective-comparison-and-evaluation-of-speech-enhancement-algorithms/812029508877025280-2586)
  - [UNVERIFIED, background knowledge]: in that study logMMSE, MMSE-SPU, logMMSE-SPU and Wiener-as had the best overall quality (OVRL). Subspace methods were not better than logMMSE overall. That would mean no class beat LSA by a wide margin in overall quality on stationary car noise.
- Hu & Loizou 2008, "Evaluation of Objective Quality Measures for Speech Enhancement," IEEE TASLP 16(1), DOI 10.1109/TASL.2007.911054: PESQ had the highest correlation with SIG, BAK and OVRL, and segSNR was judged unsuitable — [ivysci record](https://www.ivysci.com/en/articles/690699__Evaluation_of_Objective_Quality_Measures_for_Speech_Enhancement)

**Perceptual and beta-order estimators**
- Loizou, "Speech enhancement based on perceptually motivated Bayesian estimators of the magnitude spectrum," IEEE TSAP 13(5):857-869, 2005, DOI 10.1109/TSA.2005.851929. It defines three cost classes:
  - weighted-Euclidean, which implicitly models masking;
  - one that emphasizes spectral peaks;
  - one that penalizes residual noise.

  The masking-type estimators performed best, with less residual noise — [Marquette ePublications](https://epublications.marquette.edu/electric_fac/49); [dblp](https://dblp.org/rec/journals/taslp/Loizou05). The PESQ numbers were not retrieved. A 2015 EURASIP JASP paper notes that the weighted-Euclidean estimator gave the best overall performance in Loizou's study — [Springer](https://link.springer.com/10.1186/s13634-015-0270-6)
- You, Koh & Rahardja, "β-order MMSE spectral amplitude estimation for speech enhancement," IEEE TSAP 13(4):475-486, 2005, DOI 10.1109/TSA.2005.848883:
  - Principle: estimate E[A^β | Y]^{1/β}. β=1 gives STSA, and β→0 gives LSA. β is fixed or adapted from frame SNR.
  - Evaluation: NOISEX-92 noises with objective distortion measures and listening tests. It reports more noise reduction and better recovery of weak speech components.
  - No PESQ-WB was found — [dblp](https://dblp.uni-trier.de/rec/journals/taslp/YouKR05.html); [EUSIPCO 2009 Laplacian β-order](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2009/contents/papers/1569192064.pdf)
  - The follow-up (APSIPA 2009) makes β a function of local and frame SNR plus speech-presence uncertainty — [Hokkaido repo](https://eprints.lib.hokudai.ac.jp/dspace/handle/2115/39808)

**MAP and joint MAP estimators**
- Lotter & Vary, "Speech enhancement by MAP spectral amplitude estimation using a super-Gaussian speech model," EURASIP JASP 2005:7, 1110-1126, DOI 10.1155/ASP.2005.1110, open access CC-BY 2.0. It gives closed-form MAP amplitude and joint MAP amplitude/phase estimators with a parametric super-Gaussian amplitude prior (parameters μ, ν). It reports outperforming Ephraim-Malah — [Springer](https://link.springer.com/article/10.1155/ASP.2005.1110)
  - Relevance: this is the same family as the generalized-gamma estimators (Erkelens 2007) that already **failed** for us, so expected gain is low (inference).

**Temporal / 2-D smoothing and non-local means**
- NLM on speech: NLM suffers under-averaging where amplitude and frequency change abruptly, and is less effective on speech than on images — [Srinivas et al., Interspeech 2018](https://www.isca-archive.org/interspeech_2018/srinivas18_interspeech.html)
- NLM applied to EMD intrinsic mode functions has been evaluated on white, factory and babble noise. It is not spectrogram-domain and not compared with LSA — [Turk J Elec Eng](https://aj.tubitak.gov.tr/elektrik/issues/elk-20-28-1/elk-28-1-23-1901-86.pdf)
- A Technion causal a priori SNR estimator reports lower LSD and better PESQ than DD — [Technion publication 460](https://ece.technion.ac.il/wp-content/uploads/2021/01/publication_460-1.pdf). The method details and PESQ type were not read.

### Inferences
- TSNR is essentially "DD with no delay". Our *bidirectional* DD already removes most of the DD lag, so TSNR alone is likely redundant.
- HRNR is the distinct, untested ingredient. It fills in suppressed harmonics through a time-domain nonlinearity. This directly targets the low-SNR between-frame loss of weak harmonics, which an IRM keeps and LSA kills.
- Our measured gap (oracle-noise 1.8 vs IRM 3.5) says DD-type ξ estimation is the limiter. Methods that only change the gain *shape* (β-order, perceptual costs, MAP super-Gaussian, generalized-gamma) leave ξ unchanged. Our failed generalized-gamma test fits this, so expect ≤ +0.05 from that whole family.
- Methods that change **ξ via a speech model** are the ones with headroom: HRNR's harmonic prior, KF/AR temporal prediction, and the MDKF phase-factor model.
- The MDKF is the only non-ML candidate found with evidence (NB PESQ, figures only) of beating Log-MMSE and OMLSA on **white and F16 (aircraft) noise**. It is closest to our cockpit and broadband cases.

### Gaps
- No PESQ (NB or WB) numbers from Plapous 2006 were retrievable. The ICASSP 2005 PDF at cairn.enssat.fr refused the connection.
- No exact ΔPESQ table for MDKF vs Log-MMSE on white or F16 noise (figures only).
- No source found reporting PESQ-WB for TSNR, HRNR, subspace, β-order or Loizou-2005 estimators.
- No PESQ evidence found for total-variation-regularized gains or spectrogram-domain NLM against LSA.
- The Breithaupt cepstral-smoothing patent number (US 8271271) given in the brief was not verified in this session.
- Multiple-hypothesis SPU beyond OM-LSA/IMCRA (e.g. Gerkmann-Breithaupt-Martin fixed-prior SPP) was not researched in this pass.

## Q2. Phase-aware amplitude estimators and phase reconstruction — PESQ-WB evidence?

### Takeaway
The phase-aware amplitude estimator (Gerkmann & Krawczyk 2013) shows about +0.35 PESQ-MOS (oracle clean phase) and about +0.25 (blind, voiced frames only) over a phase-blind MMSE amplitude estimator. That evidence is **NB PESQ at 8 kHz, in babble noise**. The 2014 phase-reconstruction follow-up gives about +0.3 in voiced speech, but its gains shrink over complete signals, and it causes switching artifacts. That is consistent with our null result. No PESQ-WB/16 kHz evidence on broadband noise was found.

### Cited Findings
- Gerkmann & Krawczyk, "MMSE-Optimal Spectral Amplitude Estimation Given the STFT-Phase," IEEE SPL 20(2):129-132, 2013 — [Oldenburg PDF](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmannKrawczyk_amplitudeGivenPhase_SPL2013.pdf); [Hamburg PDF](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-in-journals-pdf/2013-gerkmann-krawczyk-ieee-signal-processing-letters.pdf) [VERIFIED from full-text extraction]:
  - Setup: **fs = 8 kHz**, 32 ms segments, 50% overlap, unbiased-MMSE noise PSD, DD a priori SNR, babble noise at various SNRs.
  - Baseline: the MMSE-optimal (super-Gaussian, parameter μ) amplitude estimator of Erkelens et al.
  - With the true clean phase, the extra PESQ-MOS gain is "almost 0.35". Also using the clean phase for reconstruction gives more than 0.5.
  - Blind (f0 estimated on noisy speech, phase reconstructed): about 0.25 PESQ-MOS gain **in voiced speech only**.
  - The authors say the phase helps "distinguish outliers in the noise from speech", which reduces annoying residual-noise outliers.
- Krawczyk & Gerkmann, "STFT Phase Reconstruction in Voiced Speech for an Improved Single-Channel Speech Enhancement," IEEE/ACM TASLP 22(12), 2014 — [PDF](https://uol.de/fileadmin/user_upload/mediphysik/ag/speech/download/paper/krawczyk_gerkmann_phase_reconstruction_taslp14.pdf) [VERIFIED from full-text extraction]:
  - Setup: 32 ms frames, 4 ms shift (7/8 overlap), sqrt-Hann windows; PESQ is P.862 (narrowband).
  - Gains with blind f0: female voiced speech more than +0.4 PESQ; both genders about +0.3 PESQ and up to 3 dB fwSNRseg. Gains shrink when complete signals are scored.
  - The paper itself says amplitude enhancement gives higher PESQ than phase-only processing, especially as SNR rises. Phase-only processing produces "unpleasant switching" because noise is only reduced in voiced parts.
  - It shows noise reduction between harmonics in **white Gaussian noise at 0 dB** (f0 = 222 Hz) as an illustration, not as a PESQ result.
- Gerkmann et al. 2012 (IEEEI) and Krawczyk-Rehr-Gerkmann EUSIPCO 2013 are related phase-aware works — [IEEEI 2012](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-for-conf-pdf/2012-gerkmann-krawczyk-rehr-ieee-convention-of-electrical-and-electronics-engineers-in-israel-eilat-israel-nov2012.pdf); [EUSIPCO 2013](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-for-conf-pdf/2013-krawczyk-rehr-gerkmann-eusipco-marrakech-morocco-sep2013.pdf)
- MDKF (Q1) includes phase tracking (SNPT). Speech phase KF tracking is "effective at high SNRs", with the phase-tracking contribution mainly for 5 < SNR ≤ 30 dB — [arXiv 1708.02171](https://arxiv.org/pdf/1708.02171)

### Inferences
- We tried phase *reconstruction* (Krawczyk-Gerkmann 2014) below 600 Hz with no gain. What we have **not** tried is using a reconstructed phase only as *side information inside the amplitude estimator* (the 2013 SPL estimator), with the noisy phase kept for synthesis. The 2014 paper notes that this variant avoids the artifacts of using the reconstructed phase for synthesis.
- The evidence is NB/8 kHz and voiced-only, so the expected PESQ-WB gain on full clips is well below +0.25. It is plausibly +0.05-0.1 [speculative inference].
- Griffin-Lim-style iterative phase reconstruction: no PESQ-WB evidence on noisy-speech enhancement was found in this pass.

### Gaps
- No PESQ-WB/16 kHz numbers for any phase-aware non-ML estimator.
- No result on white, pink or aircraft noise for the 2013 estimator.
- Griffin-Lim / consistent-STFT enhancement (e.g. Le Roux) PESQ evidence was not retrieved.

## Q3. Comb filtering / harmonic-model / sinusoidal enhancement of voiced speech at low SNR

### Takeaway
Primary non-ML harmonic-model work (Jensen & Hansen 2001; HRNR 2006; phase reconstruction 2014) shows preference-test or CD/segSNR gains at 5-20 dB in broadband noise. **No PESQ-WB gains over LSA were found.**

### Cited Findings
- Jensen & Hansen, "Speech enhancement using a constrained iterative sinusoidal model," IEEE TSAP 9(7):731-740, 2001 — [ISC record](https://manuscript.isc.ac/Inventory/49/749462.htm); [dblp](https://dblp.dagstuhl.de/rec/journals/taslp/JensenH01.html):
  - Principle: sinusoidal model of speech in **additive broadband noise**, with smoothness constraints on the parameters via spectral envelope surface (SES) smoothing.
  - Result: in a subjective AB preference test (G.729-coded outputs) it was preferred over traditional schemes for SNRs of 5-20 dB.
- Jensen & Hansen 2005 follow-up, "sinusoidal model with auto-LSP constraints" (IEEE TSAP, Oct 2005) — [UT Dallas PDF](https://personal.utdallas.edu/~jxh052100/Publications/JP-37-IEEE-SAP-Jensen-Hansen-SineAutoLSP-Oct2005.pdf) (not read).
- HRNR (Q1) is the most "LSA-compatible" harmonic method: it only alters ξ — [Plapous 2006](https://search.isc.ac/inventory/49/788386.htm)

### Inferences
- For PESQ-WB at 16 kHz, harmonic regeneration only within the ξ estimate (HRNR-style) is lower risk than full resynthesis. Sinusoidal resynthesis tends to produce "metallic" artifacts that PESQ penalizes [UNVERIFIED general knowledge].

### Gaps
- No adaptive comb-filter PESQ results found.
- No harmonic+noise resynthesis PESQ results found at 16 kHz.

## Q4. Non-causal / offline time-frequency smoothing of gains or SNR

### Takeaway
No primary source found shows spectrogram NLM or TV-regularized gains beating LSA in PESQ on stationary broadband noise. The NLM literature notes it is weak for speech. Our own cepstro-temporal smoothing test (Breithaupt 2008) was null.

### Cited Findings
- NLM limits for speech — [Srinivas et al. 2018](https://www.isca-archive.org/interspeech_2018/srinivas18_interspeech.html)
- A spectro-temporal varying approach for speech enhancement is patented — [US 8352257](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8352257) (claims not read).

### Inferences
- The available evidence gives no reason to expect +0.2 PESQ-WB from smoothing alone. It is best treated as a regularizer on top of a model-based ξ (HRNR/KF) rather than as the main lever.

### Gaps
- 2-D a priori SNR smoothing and TV-regularized gain papers with PESQ numbers were not found within the search budget.

## Q5. Which methods report PESQ gains of +0.2 or more over LSA on white/pink/cockpit/F16 noise at 0-10 dB?

### Takeaway
**None was found with PESQ-WB evidence.** With NB PESQ, the closest candidates are:

| Method | Reported gain | Conditions | Caveat |
|---|---|---|---|
| MDKF (Dionelis & Brookes 2018) | ΔPESQ above Log-MMSE and OMLSA on white and F16, −10 to 30 dB | NB PESQ | Gap size readable only from figures. In composite ΔOVRL, SNPT beats Log-MMSE by about 0.17-0.27 across the three SNRs |
| Phase-aware amplitude estimator (Gerkmann & Krawczyk 2013) | +0.25 PESQ-MOS (blind) | Voiced frames only, babble, 8 kHz | The baseline is a super-Gaussian MMSE amplitude estimator, not LSA |

### Cited Findings
- MDKF vs Log-MMSE and OMLSA (white, F16) — [arXiv 1708.02171](https://arxiv.org/pdf/1708.02171)
- Phase-aware estimator +0.25 / +0.35 / +0.5 — [Gerkmann & Krawczyk 2013](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmannKrawczyk_amplitudeGivenPhase_SPL2013.pdf)
- Phase reconstruction about +0.3 voiced, less on full signals — [Krawczyk & Gerkmann 2014](https://uol.de/fileadmin/user_upload/mediphysik/ag/speech/download/paper/krawczyk_gerkmann_phase_reconstruction_taslp14.pdf)

### Inferences
Suggested priority for our pipeline (speculative, ranked by fit to the "ξ is the bottleneck" diagnosis and by implementation cost):
1. **HRNR-style harmonic regeneration of ξ** on top of the current LSA. It is cheap (a time-domain rectifier plus one extra STFT) and has public MATLAB code (Scalart FEX). Patents US7359838/EP1789956 exist, so check them for challenge use.
2. **Phase-aware amplitude estimator using a reconstructed phase as side information only** (keep the noisy phase for synthesis).
3. **Modulation-domain Kalman filter / AR temporal prediction of ξ per bin.** This has the best stationary-noise evidence (white, F16), but is the costliest. Confirm it uses no trained prior.

Reaching PESQ-WB ≥ 1.9 from 1.62 (+0.28) exceeds what any single published non-ML method demonstrably delivers at 16 kHz on these noises. Even our own true-noise oracle tops out at 1.77-1.83.

### Gaps
- No PESQ-WB / 16 kHz / NOISEX white, pink or F16 comparison against LSA was found for any candidate.
- Loizou's book tables (Speech Enhancement: Theory and Practice, 2nd ed. 2013) and the Hendriks/Gerkmann/Jensen 2013 monograph were not accessed; they may contain such NB-PESQ tables.
- Loizou's MATLAB code that accompanies the book (logmmse, klt, pklt, wiener_as, etc.) exists per background knowledge [UNVERIFIED]; its licence was not checked.

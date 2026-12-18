# Class 2: broadband noise whose level fluctuates within tens of ms (water, shower, rain, crowd/traffic bursts): non-ML noise estimation and suppression for PESQ-WB at 16 kHz

Scope and verification note. This session used about 20 tool calls. Full text was read and checked for four papers: Chinaev et al. 2012, Gerkmann & Hendriks 2012, Hendriks, Jensen & Heusdens 2009, and Wang & Brookes 2018. For two more, Breithaupt, Gerkmann & Martin 2007 and 2008, only the parameter tables and method text were checked. For every other paper only the abstract or search metadata was available, and those are marked accordingly. HAL, Springer, ScienceDirect, Southampton and Curtin returned 403 or bot walls, so Li et al. 2016 and Paliwal et al. 2010/2012 are **abstract-level only**. Anything tagged **[UNVERIFIED]** comes from background knowledge and was not checked against a source in this session. Anything tagged **[INFERENCE]** is my own reasoning.

This builds on the earlier notes, which are not repeated here: `reports/약점 잡음 PESQ 개선 알고리즘.md` and `research_notes/약점 잡음 PESQ 개선 알고리즘/nonstationary_tonal_noise.md`. Those notes found that generic trackers freeze inside speech, that water's oracle is 2.37 against our 1.55, and they proposed a shape × level model, which has since failed at −0.08.

---

## Q1. Which noise PSD estimators are designed to track fast-varying noise during speech, and which report PESQ gains on non-stationary noise?

### Takeaway
Only two classical estimators update the noise PSD *inside* speech-dominated cells by design, both by modelling the speech explicitly. The first is the DFT-subspace / high-resolution-periodogram family (Hendriks, Jensen & Heusdens 2008/2009), which uses the speech harmonic structure. The second is the MAP postprocessor of Chinaev et al. 2012, which uses a first-pass speech PSD. The verified PESQ evidence is narrowband only and comes from 8 kHz or TIMIT signals. Hendriks 2009 gives about +0.3 to +0.4 NB-PESQ over Minimum Statistics on modulated white noise and passing cars, and about 0 on babble-like and stationary noise. Chinaev 2012 gives a "small" gain of under 0.1 over IMCRA. No paper compares either one against the SPP tracker we already use (Gerkmann-Hendriks), and none tests noise that fluctuates on a scale of tens of ms. Every test signal was modulated at 0.5 Hz or less.

### Cited Findings

**Gerkmann & Hendriks 2012, our current core (checked, full text).** Title: "Unbiased MMSE-Based Noise Power Estimation With Low Complexity and Low Tracking Delay", IEEE TASLP 20(4), 2012, DOI 10.1109/TASL.2011.2180896.
- A posteriori SPP: P(H1|y) = [1 + (P(H0)/P(H1))(1+ξ_H1) exp(−|y|²/σ̂²_N(l−1) · ξ_H1/(1+ξ_H1))]^−1, with P(H1)=P(H0)=0.5. The optimal fixed 10·log10 ξ_H1 is **15 dB**, derived by assuming the true a priori SNR is uniform between −∞ and 20 dB. We use 10 dB.
- Stagnation guard: P̄(l) = 0.9 P̄(l−1) + 0.1 P(H1|y). If P̄ > 0.99, the SPP is clamped to at most 0.99.
- Evaluation: stationary white noise, white noise modulated at **f_mod = 0.5 Hz**, street traffic, and babble. The measures are LogErr split into over- and underestimation, segSNR, speech SNR and noise reduction. **No PESQ is reported.** The bias-compensated MMSE estimator (Hendriks 2010) overestimates slightly more (LogErr_ov) than the SPP version. On traffic noise, MS beats the SPP method on segSNR. Relative processing time: MS 4.8, MMSE-BC 3.3-4.5, SPP 1.0.
- Sources: [Oldenburg PDF](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmann_unbiasedMMSE_TASL2012.pdf); [Hamburg PDF](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-in-journals-pdf/2012-gerkmann-hendriks-ieee-transactions-on-audio-speech-and-language-processing.pdf)
- The same paper says the original MMSE-BC estimator (Hendriks, Heusdens & Jensen, ICASSP 2010) **behaves like a VAD-gated tracker**. It updates only when |y|² < σ̂²_N, because its a priori SNR is a limited ML estimate. That is why it needs the bias factor B and a 0.8 s minimum "safety net". Its smoothing factor is α_pow = 0.8. — [same PDF](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmann_unbiasedMMSE_TASL2012.pdf). Implication: MMSE-BC is not a candidate for tracking inside speech. It is the same family we already run.

**Hendriks, Jensen & Heusdens 2009, high-resolution periodogram tracker (checked, full text).** Title: "Low Complexity DFT-Domain Noise PSD Tracking Using High-Resolution Periodograms", EURASIP JASP 2009, article 925870, DOI 10.1155/2009/925870.
- Principle: voiced speech inside one 32-ms DFT band is a sum of only a few complex exponentials. A longer "super-frame" with a finer DFT (HR-DFT, Q = P·K) resolves those few exponentials. The remaining HR bins in the band hold noise only and can be used to update the noise PSD *while speech is present*.
- Detection rule: a HR bin q in band k is noise-only if |y_HR(q,i)|² < th = −σ̂²_N(k,i−1)·ln P_fa, with **P_fa = 0.001**.
- Estimate: σ̂²_N(k,i) = (1 / (B(|M|)·|M|)) · Σ_{q∈M(k,i)} |y_HR(q,i)|². Here M is the set of noise-only HR bins and B(|M|) corrects the upward bias from speech leakage of neighbouring bins. B is a small table trained offline on white noise at 10 dB SNR. The estimate is then smoothed with α = 0.9.
- When |M| = 0 the previous estimate is held. A safety net enforces σ̂²_N ≥ the minimum of |y|² over about 1 s.
- Settings (8 kHz): K = 256 (32 ms, 50 % overlap, sqrt-Hann), Q = 1024, Hann super-frame. The best super-frame length is **70-100 ms**; 640 samples (80 ms) was used. LogErr versus super-frame length is bowl-shaped: too short loses resolution, too long breaks stationarity.
- **PESQ table (NB P.862, 8 kHz)**, 0/5/10/15 dB input SNR:
  - Modulated white: MS 1.59/1.98/2.34/2.68; DFT-subspace 1.97/2.33/2.60/2.86; HR method 1.92/2.29/2.60/2.86.
  - Passing cars: MS 2.09/2.40/2.72/3.00; subspace 2.39/2.67/2.92/3.14; HR 2.40/2.70/2.95/3.15.
  - Passing train: MS 1.87/2.26/2.62/2.93; HR 1.97/2.36/2.69/2.96.
  - Modulated pink: MS 1.75; HR 1.97 at 0 dB.
  - Party noise: MS 1.62; HR 1.66 at 0 dB (≈0).
  - Waves at the beach: MS 1.75; HR 1.85 at 0 dB.
  - Pink: MS 1.91; HR 1.95.
  - Order of table columns, inferred from the noise list in Table 2: pink, white, party, waves, circle saw, train, cars, modulated white, modulated pink.
- The modulation was 1 + 0.5 sin(2π m f_mod/f_s) with f_mod ramping from 0 to 0.5 Hz, about 10 dB/s at most. That is far slower than water. Cost: the HR method is about 11.5× cheaper in operations and 13.5× faster than the DFT-subspace method, and in the same range as MS.
- Sources: [SpringerOpen PDF](https://asp-eurasipjournals.springeropen.com/counter/pdf/10.1155/2009/925870.pdf); [TU Delft](https://repository.tudelft.nl/record/uuid:29b2988f-111d-4cee-ad39-cd084941cb27)

**Hendriks, Jensen & Heusdens 2008, DFT-subspace tracker (abstract-level).** Title: "Noise Tracking Using DFT Domain Subspace Decompositions", IEEE TASLP 16(3):541-553, 2008, DOI 10.1109/TASL.2007.914977.
- Method: for each time-frequency point, build an L×M correlation matrix from the time series of noisy DFT coefficients in that bin. The eigenvalues of the noise-only subspace update the noise PSD even during speech. L = M = 7 per the 2009 paper. Cost is about (K/2+1)·2.67·L³ operations per frame.
- Results: several dB segSNR gain on gradually changing noise, and preferred in listening tests. — [VDE](https://www.vde-verlag.de/proceedings-en/453120041.html); [TU Delft thesis](https://sps.ewi.tudelft.nl/pubs/hendriks2008phd.pdf); Interspeech 2007 version [IS070110](https://sps.ewi.tudelft.nl/pubs/IS070110.pdf)

**Chinaev, Krueger, Tran Vu & Haeb-Umbach 2012, MAP-B postprocessor (checked, full text).** Title: "Improved noise power spectral density tracking by a MAP-based postprocessor", ICASSP 2012.
- Principle: the observation Y = X + N is treated as a Gaussian of known speech variance σ²_X plus unknown noise variance. A MAP update with a scaled-inverse-χ² conjugate prior (dof ν, scale) estimates the noise variance **even when speech dominates the bin**.
- With speech present, the MAP estimate ν is the positive root of g(ν) = 2(ν−a)ν² + (ν₀+2)(ν−b)(σ²_X+ν)². The terms are a ≈ |y|² − σ̂²_X and b = ν₀σ̂²_{N,l}/(ν₀+2). The root is bracketed by b_D = min(max(0,a), b) and b_U = max(a, b) and found by bisection plus Newton. Equation reconstructed from garbled PDF text; check exponents against the original.
- Non-stationarity is handled by holding the dof constant at ν₀. **ν₀ = 40 corresponds to a time constant of 0.164 s** at 16 kHz with a 512-sample Hamming window and 75 % overlap, i.e. 32 ms / 8 ms, exactly our framing. That is the only parameter.
- Pipeline: IMCRA → DD a priori SNR → first OM-LSA → σ̂²_X → MAP-B → σ̂²_N → second OM-LSA.
- Evaluation: TIMIT at 16 kHz with white, babble and factory-1 noise from NOISEX, plus "triangular WGN" (level ramped at ±2 dB/s over 3 s), at −5 to 15 dB.
- Result: lower LogErr than IMCRA for all noises at SNR ≤ 5 dB, and lower variance of the log error everywhere. The PESQ gain over IMCRA is "favourable, though small" for non-stationary noise; the figure axis runs from 0.0 to 0.1. PESQ reference is P.862 narrowband. The PESQ gain was not compared against an SPP tracker.
- Source: [Paderborn PDF](https://groups.uni-paderborn.de/nt/pubs/2012/ChKrDaHa12.pdf). Base method: Krueger & Haeb-Umbach, "MAP-based estimation of the parameters of non-stationary Gaussian processes from noisy observations", ICASSP 2011, pp. 3596-3599 (cited in Chinaev; not read).

**Li, Girin, Gannot & Horaud 2016, regional statistics (abstract-level).** Title: "Non-Stationary Noise Power Spectral Density Estimation Based on Regional Statistics", ICASSP 2016, pp. 181-185.
- Four features of past and present periodograms over a window of about **0.2 s**, within which the noise is assumed stationary, drive the SPP. The noise PSD is updated recursively with an SPP-controlled smoothing factor. The authors claim good tracking "even for abruptly increasing noise level".
- I could not obtain the features, equations or PESQ numbers. The PDF was blocked on HAL and CORE. — [researchr](https://researchr.org/publication/LiGGH16); [HAL hal-01250892](https://hal.archives-ouvertes.fr/hal-01250892); [CORE](https://core.ac.uk/download/49439582.pdf); [INRIA page](https://team.inria.fr/perception/research/noise-psd/)

**Rangachari & Loizou 2006 [parameters UNVERIFIED].** Speech Communication 48(2):220-231, DOI 10.1016/j.specom.2005.08.005.
- Continuous minimum tracking. The per-bin speech-presence decision compares the ratio of smoothed power to the tracked minimum against frequency-dependent thresholds; from memory the thresholds are about 2 below 1 kHz, 2 for 1-3 kHz and 5 above 3 kHz. The speech-presence indicator is smoothed (from memory α_p ≈ 0.2) and drives a time-varying smoothing α_s = α_d + (1−α_d)·p, with α_d ≈ 0.85.
- It is known to overestimate somewhat. The evidence is listening tests; no WB PESQ was found. — [dblp](https://dblp.org/rec/journals/speech/RangachariL06); [thesis PDF](https://ecs.utdallas.edu/loizou/thesis/sundar_ms_thesis.pdf)

### Inferences
- [INFERENCE] **No published classical tracker targets 10-100 ms level fluctuation.** The fastest verified time constants are 0.16 s (Chinaev, ν₀ = 40) and 70-100 ms super-frames (Hendriks 2009). Every test signal varies at 0.5 Hz or less (about 10 dB/s or less). Water, shower and rain bursts fall outside that regime. Literature PESQ deltas are therefore at best indirect evidence for class 2.
- [INFERENCE] **Our "8 dB per-frame error" mixes two different things.** Even a *perfect* estimate of the noise **PSD** E|N|² differs from the noise **periodogram** |N|² by the scatter of an exponential random variable. The standard deviation of 10·log10 of an exponential variable is 10/ln10 · π/√6 ≈ **5.6 dB**, with a mean offset of −2.5 dB (Euler-γ). So roughly √(8² − 5.6²) ≈ 5.7 dB is level-tracking error and the rest cannot be reduced by any PSD estimator. The 2.37 oracle uses the periodogram, so it is an upper bound that is out of reach.
- **Action:** re-run the oracle with a *smoothed* true noise PSD. Two options are Chinaev's reference σ²_N(l) = 0.95σ²_N(l−1) + 0.05|N(l)|² (from Chinaev eq. 13, used in the Taghia/Chinaev evaluations), or a 3×3 time-frequency box average of |N|². This gives the attainable ceiling for class 2 and shows whether chasing level tracking is worth it.
- [INFERENCE] Of the two "track inside speech" families, MAP-B fits our offline pipeline best. We already have a bidirectional-DD LSA first pass that yields σ̂²_X = ξ̂·σ̂²_N or |Ĝ·Y|², and offline we can run MAP-B **forward and backward** and average. Its main failure mode is the quality of σ̂²_X:
  - If σ̂²_X is underestimated, which happens at speech onsets and in low-ξ harmonics, speech power is pushed into σ̂²_N. That is the same leakage we saw before.
  - If σ̂²_X is overestimated, which happens with residual noise in a noise-dominated first pass, noise is under-tracked.
  - Mitigation: use a *conservative* σ̂²_X, for example the larger of the first-pass estimate and a harmonic-model estimate on voiced frames.
- [INFERENCE] The HR-periodogram idea works only where speech is *sparse inside one 31.25-Hz band*, i.e. voiced speech below about 2-3 kHz. Above that, and in fricatives, M is either empty or full of speech, and the safety net takes over. For water, whose energy is broad and often high-frequency, the benefit would be concentrated in the low and mid bands during voiced frames. That is where PESQ weighting is highest and where our tracker currently freezes.

### Gaps
- No PESQ-WB numbers for any of these trackers. No head-to-head of HR-periodogram or MAP-B against the Gerkmann-Hendriks SPP tracker.
- Li et al. 2016: features and results not obtained.
- Taghia et al. ICASSP 2011 (the benchmark cited by Chinaev, pp. 4640-4643): results not obtained.
- The 2021 EURASIP derivative-HPF estimator (DOI 10.1186/s13636-021-00220-9): still behind the paywall.

---

## Q2. Modulation-domain approaches as a way to separate slow speech modulations from faster noise fluctuations

### Takeaway
Modulation-domain enhancement is non-ML and reports better quality than acoustic-domain MMSE. Paliwal's group did this with subtraction and MMSE on modulation magnitudes. Wang & Brookes did it with a Kalman filter on spectral amplitudes, at **exactly our 32 ms / 8 ms framing**, and reported about +0.2 PESQ over logMMSE on F16 noise and smaller gains on street noise. None of these papers estimates the *noise* better under fast level changes: their noise statistics still come from conventional trackers or noise-only segments. Their value for class 2 is mainly as a better speech estimator and temporal smoother, not as a noise estimator.

### Cited Findings

**Paliwal, Wójcicki & Schwerin 2010, modulation spectral subtraction (MSS) (abstract-level).** Title: "Single-channel speech enhancement using spectral subtraction in the short-time modulation domain", Speech Communication 52:450-475, 2010.
- Spectral subtraction is applied to the short-time modulation magnitude spectrum, i.e. a second STFT along time of each acoustic-bin trajectory.
- **Modulation frames of 180-280 ms** trade musical noise against temporal slurring.
- Reported: better quality than acoustic-domain MMSE on an objective measure and in formal listening tests, and no musical noise. Noise types and PESQ variant were not visible.
- Sources: [Griffith repository](https://research-repository.griffith.edu.au/items/3b72c100-e361-54ce-be56-f8bf08f2a248); [dblp](https://dblp.uni-trier.de/rec/journals/speech/PaliwalWS10.html); Interspeech 2009 precursor: [ISCA](https://www.isca-archive.org/interspeech_2009/paliwal09_interspeech.html)

**Paliwal, Schwerin & Wójcicki 2012, modulation-magnitude MMSE (abstract-level).** Speech Communication 54(2):282-305, DOI 10.1016/j.specom.2011.09.003. Reported: better noise suppression than acoustic MMSE, better quality than MSS, no musical noise and no spectral smearing. — [Griffith](https://research-repository.griffith.edu.au/items/984b1bdc-f5c0-524e-9d8c-2e34dae45727); [Interspeech 2011](https://www.isca-archive.org/interspeech_2011/paliwal11_interspeech.html)

**Wang & Brookes 2018, modulation-domain Kalman filter with speech *and noise* dynamics (checked, full text).** Title: "Model-Based Speech Enhancement in the Modulation Domain", IEEE/ACM TASLP 26(3), March 2018.
- Each bin's speech amplitude trajectory and noise amplitude trajectory is modelled as an AR (LPC) process in the modulation domain. A "Gaussring" mixture prior is used, i.e. Gaussians on a circle in the complex plane, giving an MMSE amplitude estimate.
- The speech model is fitted on a **logMMSE pre-cleaned** signal. That is a two-pass structure and **no training** is involved.
- Settings: 16 kHz, acoustic frame **32 ms, hop 8 ms**. Speech modulation frame 64 ms with 8 ms hop. **Noise modulation frame 64 ms with 16 ms hop.** LPC order p = 3 (speech) and q = 4 (noise). Hamming window.
- Results: on F16 noise, the MDKR variant gives about **+0.1 PESQ over MDKM and about +0.2 over logMMSE** at mid SNRs, and MDKFC gives about +0.05 over logMMSE. On street noise, MDKR is about +0.1 over MDKM at 10 dB and similar at high SNR.
- The paper does not say whether this is PESQ-NB or WB; the signals are 16 kHz. The DNN baseline was the only learned component, and it is not part of the method.
- Source: [arXiv 1707.02651v3](https://arxiv.org/pdf/1707.02651v3)

**Related, not read:** "Bayesian noise estimation in the modulation domain" (Dionelis & Brookes, about 2018) appears to estimate the *noise* PSD with a modulation-domain model. It is the most relevant title in this family, but every host returned 403. — [Southampton eprint](https://eprints.soton.ac.uk/417448/); [Curtin](https://espace.curtin.edu.au/handle/20.500.11937/60895)

### Inferences
- [INFERENCE] **The modulation-frequency separation premise is weak for class 2.** Speech syllabic modulation sits at about 2-8 Hz. Water and rain level fluctuation at tens of ms sits at about 10-50 Hz modulation frequency, and crowd/traffic bursts at about 1-5 Hz overlap speech. A modulation-domain high-pass would separate water level wobble from speech only partly, and it would attack speech onsets, which carry modulation energy above 10 Hz. MSS's 180-280 ms frames would *average out* the fast noise fluctuation rather than track it. It behaves as a stationary-in-modulation noise model, which may actually suit water if water's *modulation spectrum* is stationary even though its level is not. That is testable: compute the per-band modulation spectrum of training water noise and check its stability over the 3 s.
- [INFERENCE] The most transferable piece is **Wang & Brookes's noise AR model on amplitude trajectories** (q = 4, 64 ms window, 16 ms hop). It predicts the noise amplitude in frame n from frames n−1…n−4, which is a principled "interpolate the noise level through speech" mechanism. Offline, it can be run forward and backward. Cost is high: one Kalman filter with a Gaussring mixture per bin.

### Gaps
- PESQ numbers for MSS and modulation MMSE, and their noise types, were not seen.
- No modulation-domain paper evaluates water, rain or crowd noise.
- The Dionelis & Brookes noise-estimation paper was not retrieved.

---

## Q3. Measuring the noise level inside speech frames without leakage: per-cell SPP, spectral valleys, voicing, two-pass residual estimation

### Takeaway
"Noise from the residual of a first-pass enhancement" exists in published form as Chinaev's MAP-B. It is the cleanest verified recipe: first pass → σ̂²_X → noise variance MAP-estimated given σ̂²_X. The reported gain was a small NB-PESQ gain over IMCRA. The "spectral valley" idea is formalised as the HR-periodogram noise-only-bin test (P_fa = 0.001 threshold plus a bias table). Plain iterative Wiener re-estimation is known to turn the residual musical. No verified paper uses per-cell SPP with *pooled cross-frequency* level estimation for broadband noise. That remains our own design space, and the earlier failure of our shape × level model points to specific fixes.

### Cited Findings
- **Two-pass, Chinaev 2012:** the noise PSD is "estimated even if speech is dominant in the time-frequency bin", given "an initial estimate of the speech power", as a postprocessor to a first enhancement stage. Settings and results are listed under Q1. — [Paderborn PDF](https://groups.uni-paderborn.de/nt/pubs/2012/ChKrDaHa12.pdf)
- **Spectral-valley sampling, Hendriks 2009:** noise-only HR bins are those below −σ̂²_N·ln(0.001). The bias from neighbouring speech leakage is corrected by B(|M|), trained offline once on *white noise*; note the paper's own phrase "offline training procedure". When no bin qualifies the estimate is held, with a 1 s minimum safety net. — [SpringerOpen](https://asp-eurasipjournals.springeropen.com/counter/pdf/10.1155/2009/925870.pdf)
- **Iterative Wiener feedback:** re-estimating noise from a first-pass output improves over iterations, but after an iteration the residual becomes "musical and tonal" and different parameters are needed per iteration. This is an informal practitioner write-up and low-quality evidence. — [vocal.com](https://vocal.com/?p=38655)
- **Speech-PSD bias between harmonics:** the coarse speech-PSD estimates in a Hamburg dissertation's MLSE approach overestimate speech *between harmonics*. In a residual-based noise estimate, that would cause noise *underestimation* in exactly the valleys where noise is measured. — [Hamburg dissertation](https://ediss.sub.uni-hamburg.de/bitstream/ediss/7984/1/Dissertation.pdf) (search snippet only)
- **Fixed-prior SPP decouples noise estimation from the speech estimator:** this is why GH12 prefers it, so any two-pass coupling re-introduces that dependence deliberately. — [GH12](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmann_unbiasedMMSE_TASL2012.pdf)

### Inferences (implementable designs, all [INFERENCE] unless cited)

1. **MAP-B on top of our current pipeline, a direct port of Chinaev.**
   - σ̂²_X(k,l) = the first-pass LSA output power. A more conservative variant is max(|Ĝ_LSA·Y|², ξ̂_DD·σ̂²_N).
   - Per bin, solve g(ν) = 0 with ν₀ ≈ 20-40, i.e. time constant 0.08-0.16 s at an 8 ms hop. Lower ν₀ tracks water faster but adds variance.
   - Run forward and backward and combine with a geometric mean. Re-run the LSA with the new σ̂²_N.
   - Cost: O(K·L) with a few Newton steps.
   - Key risk: speech leakage at onsets where the first pass has suppressed speech. Gate MAP-B updates with the per-cell posterior SPP of the *first* pass, e.g. use a small effective ν where SPP > 0.9.

2. **Pooled per-frame level from per-cell low-SPP cells, a fix for the failed shape × level model.**
   - The failure, a quantile of |Y|²/S above 2 or 4 kHz that overestimated noise, has two likely causes:
     - (a) Speech fricatives and onsets above 2-4 kHz are dense in exactly the cells used.
     - (b) A quantile of a ratio is biased relative to the mean of an exponential, and the bias correction was missing or wrong.
   - Proposed alternative: use cells with per-cell posterior SPP < 0.2 (computed with the *previous-iteration* noise estimate) **in all bands**, not just HF. Compute g(l) as a **truncated-exponential-corrected mean**.
   - If cells are selected by |Y|²/(g·S) < c, then E[x | x < c] = 1 − c·e^{−c}/(1 − e^{−c}) times the true mean. For c = 1, the factor is 0.418; for c = 2, it is 0.687.
   - Divide by this analytic factor; it replaces Hendriks's trained B table and needs no training data. Weight cells by (1 − SPP).
   - Then smooth g(l) bidirectionally with a short time constant (about 16-24 ms) and iterate 2-3 times.
   - Pooling about 50-200 cells per frame reduces the 5.6 dB periodogram scatter to under about 1 dB, so level tracking at the frame rate becomes feasible *if* the shape S is stable.
   - Check shape stability first: per-frame correlation of the log spectrum of the true noise with its 3-s mean, on Train water files.

3. **Voicing-restricted valley sampling.**
   - In voiced frames (YIN confident), sample noise only from bins halfway between harmonics, at (h+0.5)·f0 ± 1 bin. Use only bins below about 3 kHz where harmonics are resolved at 31.25 Hz spacing, and apply the truncated-exponential correction from item 2.
   - This is exactly what failed as "harmonic tunnelling" with +9 dB leakage.
   - The Hendriks result suggests the leakage comes from *resolution*: 32-ms frames with a Hann window put the main lobe at ±2 bins. The fix is to sample valleys from a **longer-window (64-100 ms) HR spectrum**, as Hendriks does.
   - Restrict to f0 > 150 Hz, where valleys are at least 2.4 bins wide at the 32 ms resolution. Male voices below about 120 Hz have essentially no clean valleys at our resolution.

4. **Stop-loss rule for all of the above.** Never let a re-estimated σ̂²_N exceed the first-pass σ̂²_N by more than X dB in cells whose first-pass SPP > 0.9, with X ≈ 3 tuned on Train. Overestimation inside speech is what PESQ punishes; the earlier report's analysis says removed speech energy is cheap and only up to about ±4 dB.

### Gaps
- No paper found that formalises "noise periodogram = |Y|² − |Ŝ|², then smooth" with PESQ results. Chinaev's MAP-B is the principled version of it.
- No verified per-cell SPP + cross-band pooled level estimator for broadband noise.

---

## Q4. Robust temporal smoothing of the gain or noise estimate for fluctuating noise, with PESQ evidence

### Takeaway
The best-documented non-ML smoothing is **cepstral smoothing**. It is applied either to the gain (Breithaupt, Gerkmann & Martin, SPL 2007) or to the a priori SNR (selective cepstro-temporal smoothing, ICASSP 2008), and it specifically targets non-stationary and babble outliers. The verified evidence is segSNR, noise reduction and informal or formal listening, **not PESQ**. Parameters are fully specified and cheap to implement.

### Cited Findings
- **Cepstral smoothing of the gain (SPL 2007, checked).**
  - Method: take the gain G(k,l), compute its cepstrum, and recursively smooth the cepstral bins over time. Low quefrencies (envelope) and the pitch bin get little smoothing; the rest are smoothed strongly. This removes short-lived spectral gain peaks that produce musical noise and is especially aimed at babble, whose filtered log-histogram shows heavy outliers.
  - Parameters: DD α = 0.94 (versus 0.97 for the reference without smoothing), cepstral smoothing β = 0.8, pitch-bin smoothing 0.4.
  - Evidence: log-histograms and a listening test; no PESQ.
  - Source: [Oldenburg PDF](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/breithaupt_gerkmann_martin_cepstralSmoothing_spl2007.pdf)
- **Selective cepstro-temporal smoothing (CTS) of the a priori SNR (ICASSP 2008, checked parameter table).**
  - β_const(q) = 0.5 for q ∈ {0..2}, 0.7 for q ∈ {3..19}, 0.97 for q ≥ 20. The pitch range Q_pitch gets β_pitch = 0.2.
  - ξ_min = −25 dB, G_min = −17 dB, f0 upper bound 300 Hz.
  - The log-domain bias is corrected by 0.5 × Euler γ instead of the full γ.
  - Reported "consistent improvements" over DD in segSNR, noise reduction and speech SNR on white, babble and other noises over 320 TIMIT sentences. Informal listening judged it clearer. **No PESQ.**
  - Source: [Hamburg PDF](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-for-conf-pdf/2008-breithaupt-gerkmann-martin-ieee-int-conf-acoustics-speech-signal-processing-lasvegas-nv-usa-apr2008.pdf)
- A later patent application notes that CTS of the speech power gives consistent segSNR, noise-reduction and distortion gains *if a bias correction is applied*. — [uspto.report 20100014695](https://uspto.report/patent/app/20100014695)
- **Chinaev 2012:** a lower variance of the log noise-estimation error (LEv) is directly tied to fewer musical tones. MAP-B reduced LEv for all noises and SNRs. — [Paderborn PDF](https://groups.uni-paderborn.de/nt/pubs/2012/ChKrDaHa12.pdf)

### Inferences
- [INFERENCE] For class 2 the trade-off is the reverse of the usual one. Smoothing the *noise estimate* in time loses the fast level changes that the oracle exploits. Smoothing the *gain* in time at high quefrency keeps residual noise more stationary, which is cheaper for PESQ according to the earlier report's analysis of the scorer.
- Recommended split:
  - Keep σ̂²_N fast, with a time constant of 20-50 ms.
  - Apply cepstral smoothing to G, or CTS to ξ, with the cepstral bins q ≥ 20 at β ≈ 0.9-0.97.
  - With a 512-point FFT at 16 kHz, q = 20 corresponds to 1.25 ms quefrency, i.e. spectral detail finer than about 800 Hz.
  - Protect the pitch quefrency band, roughly q = 40-230 for f0 = 70-400 Hz.
- [INFERENCE] Our bidirectional DD is already a temporal smoother of ξ. CTS replaces its time-only smoothing with smoothing that is selective in quefrency. Expected gain is uncertain and probably below +0.05 overall, but it is cheap and applies to all noise types, not just class 2.

### Gaps
- No PESQ (NB or WB) for cepstral gain smoothing or CTS was found.
- No paper on "noise-aware gain smoothing" specific to fast broadband bursts was found.

---

## Q5. Ranking by evidence × implementation cost × no-ML compliance

### Takeaway
Measure first, then build:
1. Re-run the oracle with a *smoothed* true noise PSD to learn the reachable ceiling.
2. Pooled per-frame level with analytic truncation correction, on per-cell low-SPP cells.
3. MAP-B two-pass noise re-estimation.
4. Cepstral smoothing on gain or ξ.
5. HR-periodogram valley sampling.

Modulation-domain Kalman filtering ranks last because of cost.

### Cited Findings
- Verified evidence strength, summarised from Q1-Q4:
  - HR periodogram: NB-PESQ +0.3 to +0.4 over MS on modulated and passing-car noise, about 0 on party noise. [Hendriks 2009](https://asp-eurasipjournals.springeropen.com/counter/pdf/10.1155/2009/925870.pdf)
  - MAP-B: under +0.1 NB-PESQ over IMCRA. [Chinaev 2012](https://groups.uni-paderborn.de/nt/pubs/2012/ChKrDaHa12.pdf)
  - Modulation Kalman filter: about +0.2 PESQ over logMMSE on F16, variant unstated. [Wang & Brookes 2018](https://arxiv.org/pdf/1707.02651v3)
  - Cepstral smoothing and CTS: segSNR and listening only. [SPL 2007](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/breithaupt_gerkmann_martin_cepstralSmoothing_spl2007.pdf); [ICASSP 2008](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/paper-for-conf-pdf/2008-breithaupt-gerkmann-martin-ieee-int-conf-acoustics-speech-signal-processing-lasvegas-nv-usa-apr2008.pdf)
  - GH12 SPP, our baseline: no PESQ reported. [GH12](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmann_unbiasedMMSE_TASL2012.pdf)

### Inferences (ranking table, [INFERENCE])

| Rank | Candidate | Evidence | Cost | ML-compliance | Main failure mode / guard |
|---|---|---|---|---|---|
| 0 | **Smoothed-PSD oracle** (σ²_N = 0.95/0.05 recursion or 3×3 TF box of \|N\|²) | n/a (diagnostic) | trivial | yes | Shows how much of 2.37 is reachable; the periodogram oracle includes about 5.6 dB irreducible scatter |
| 1 | **Pooled frame level g(l), per-cell SPP < 0.2 in all bands, truncated-exponential bias correction, bidirectional 16-24 ms smoothing, 2-3 iterations** | none published; closest are Hendriks' bias-corrected noise-only-bin averaging and Li 2016 | low | yes (analytic correction, no training) | Shape non-stationarity; check log-spectrum correlation of true water noise first. Guard: cap overestimation to +3 dB in first-pass SPP > 0.9 cells |
| 2 | **MAP-B postprocessor** (Chinaev; ν₀ 20-40; forward/backward; σ̂²_X from first-pass LSA) | NB PESQ < +0.1 vs IMCRA; LogErr lower at SNR ≤ 5 dB | low (per-bin root finding) | yes | Speech leakage when σ̂²_X is underestimated at onsets. Guard: conservative σ̂²_X; SPP-gated ν |
| 3 | **Cepstral gain smoothing / CTS of ξ** (β 0.5/0.7/0.97, pitch 0.2, bias 0.5γ) | segSNR and listening only | low | yes | Over-smoothing of transients; protect q < 20 and pitch quefrencies |
| 4 | **HR-periodogram valley sampling** (64-100 ms super-frame, Q = 4K, P_fa = 0.001, bias table B(\|M\|)) | NB PESQ +0.3-0.4 vs MS on modulated and car noise, ≈ subspace | medium | **borderline**: B(\|M\|) comes from an offline "training" on white noise. Replace with an analytic or synthetic-noise calibration, or the truncated-exponential formula | Works only for voiced speech below about 3 kHz; male low f0; super-frame stationarity versus fast water fluctuation (bowl-shaped L2 curve) |
| 5 | DFT-subspace (eigen) tracker | segSNR and listening; NB PESQ ≈ HR method | high (7×7 SVD per bin per frame) | yes | Same as 4 at 13× the cost; no reason to prefer it |
| 6 | Modulation-domain Kalman filter (speech + noise AR, Gaussring) | about +0.2 PESQ vs logMMSE on F16, variant unclear; framing matches ours | high | yes (LPC fitted per file on a pre-cleaned signal) | Primarily a speech estimator for group-2 ξ problems, not a class-2 noise tracker |
| — | MSS / modulation MMSE (180-280 ms modulation frames) | quality > acoustic MMSE (abstract only) | medium | yes | Averages out exactly the fast level changes that matter for class 2 |
| — | Li 2016 regional statistics | claims only | low | **check**: if the feature-to-SPP mapping is fitted on data, that may count as learned | Features not retrieved |
| — | Rangachari-Loizou, MMSE-BC (Hendriks 2010) | listening only / no PESQ | low | yes | VAD-like behaviour inside speech (per GH12); same family as our current tracker |

Additional notes:
- [INFERENCE] **Licence and code.** Sources:
  - Gerkmann-Hendriks `estnoiseg` and MS `estnoisem` are in VOICEBOX. The earlier note found conflicting GPL vs LGPL claims, so check LICENSE.
  - Hendriks 2010 MMSE tracker: MATLAB File Exchange #27312.
  - No public code was found for MAP-B, the HR periodogram, CTS, or the Wang-Brookes Kalman filter. All are short enough to implement from the equations above, with MAP-B being about 30 lines.
- [INFERENCE] **Realistic expectation.** Literature deltas over a *weak* baseline (MS or IMCRA) are +0.1 to +0.4 NB-PESQ on slowly modulated noise. Our baseline is already the SPP tracker plus bidirectional fixes, and class 2 fluctuates about 10× faster than any tested noise. So for water, +0.05 to +0.15 PESQ-WB is a plausible range, provided the smoothed-PSD oracle shows that much headroom. If the smoothed oracle is close to the current 1.55-1.7, stop working on noise estimation for water and move effort to gain shaping.

### Gaps
- No verified evaluation of any classical estimator on water, rain or shower noise, or on noise with level fluctuation under 100 ms.
- No PESQ-WB numbers anywhere in this family. All verified PESQ is NB P.862 or unspecified.

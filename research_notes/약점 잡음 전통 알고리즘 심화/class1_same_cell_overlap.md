# Class 1 (stationary broadband noise overlapping speech in the same T-F cells): deeper non-ML algorithm notes

Context: 16 kHz, STFT 32 ms Hann / 8 ms hop, MMSE-LSA + bidirectional DD (alpha 0.95), per-band LSA floors, good stationary noise PSD. Train PESQ-WB: cockpit 1.65, broadband 1.65, hf_channel 1.63. With the true noise periodogram: 1.77-1.83. IRM: 3.4-3.8. Already failed: OM-LSA/IMCRA, generalized-gamma, cepstro-temporal smoothing of xi, Esch-Vary, Virag floor, voiced phase reconstruction < 600 Hz, 64 ms frames.

This round builds on `research_notes/약점 잡음 PESQ 개선 알고리즘/broadband_low_snr_estimators.md`. It adds full-text details that the earlier round lacked.

Verification markers:
- **[FULL TEXT]**: I extracted the PDF text with pdftotext in this session and read the relevant section.
- **[PATENT TEXT]**: read from the Google Patents description in this session.
- **[ABSTRACT/SEARCH]**: abstract or search snippet only.
- **[UNVERIFIED]**: background knowledge, not checked in this session.

Tool budget was about 20 calls. These sources were blocked or unreadable:
- the Plapous ICASSP 2005 PDF (connection refused, as in the earlier round);
- the HAL copy of Plapous TASLP 2006 (bot wall, not bypassed);
- the Griffith So & Paliwal KF PDFs (connection reset);
- the core.ac.uk So & Paliwal 2011 copy (HTTP 403).

## Q1. Modulation-domain enhancement (spectral subtraction, MMSE, Kalman): settings, PESQ, trained priors?

### Takeaway
The strongest non-ML evidence for class-1 noise is the modulation-domain Kalman filter of **Wang & Brookes (IEEE/ACM TASLP 2018)**, and it is the closest match to our setup:
- same conditions as ours: 16 kHz, 32 ms / 8 ms frames, F16 aircraft noise;
- no trained prior: the speech LPC comes per modulation frame from logMMSE-pre-enhanced speech;
- reported gain: about +0.2 PESQ over logMMSE at -5 to 10 dB.

The Dionelis & Brookes 2018 phase-aware MDKF (SNPT) **uses an offline-trained global speech prior**, so it violates our no-ML rule as published. Modulation spectral subtraction (Paliwal et al.) has PESQ only in figures, on 8 kHz NOIZEUS with white noise, against plain MMSE-STSA.

### Cited Findings

**A. Modulation spectral subtraction (ModSpecSub). Paliwal, Wojcicki & Schwerin, Interspeech 2009 [FULL TEXT]; journal version Speech Commun. 52(5):450-475, 2010 [ABSTRACT]**
- Pipeline. Run the acoustic STFT and take |X(n,k)|. Then, for each acoustic bin k, take a second STFT across frames: X(n,k,m) = sum_l |X(l,k)| v(n-l) e^{-j2πml/M}. Subtract in the modulation magnitude domain with a Berouti rule (Eq. 8, with over-subtraction rho, floor beta and exponent gamma). Keep the **noisy modulation phase**, inverse the modulation STFT with overlap-add to get |S^(n,k)|, then resynthesize with the noisy acoustic phase. — [Interspeech 2009 PDF](https://www.isca-archive.org/interspeech_2009/paliwal09_interspeech.pdf)
- Exact settings (2009):

  | Parameter | Value |
  |---|---|
  | Acoustic frames | 32 ms, 8 ms shift |
  | Modulation frames | 256 ms, 32 ms shift |
  | Windows | Hamming for both |
  | FFT lengths | 2N and 2M |
  | gamma | 2 (power subtraction) |
  | Spectral floor beta | 0.002 |
  | Over-subtraction rho | per Berouti et al. |
  | Synthesis | Griffin-Lim WOLA for both stages |
  | Noise modulation spectrum | simple VAD in the modulation domain; a ~500 ms noise-only lead-in is needed |

  — [same](https://www.isca-archive.org/interspeech_2009/paliwal09_interspeech.pdf)
- Evaluation: NOIZEUS, 8 kHz (telephone-filtered), **AWGN only** at 0/5/10/15 dB, PESQ (P.862 NB). "Mean PESQ" values appear only in Fig. 3.
  - The method "performs consistently well", with larger gains at low SNR. MMSE-STSA was next best, and all methods were comparable at 15 dB.
  - In the AB test (14 listeners, 5 dB AWGN), ModSpecSub was preferred over MMSE.
  - — [same](https://www.isca-archive.org/interspeech_2009/paliwal09_interspeech.pdf)
- Journal version: modulation frames of **180-280 ms** are a good compromise between musical noise and temporal slurring. — [Griffith repository record](https://research-repository.griffith.edu.au/items/3b72c100-e361-54ce-be56-f8bf08f2a248)
- MMSE in the modulation domain: Paliwal, Schwerin & Wojcicki, "Speech enhancement using a minimum mean-square error short-time spectral modulation magnitude estimator," Speech Commun. 2012, DOI 10.1016/j.specom.2011.09.003. The abstract claims better quality "without musical noise or spectral smearing". No PESQ numbers were retrieved. — [Griffith record](https://research-repository.griffith.edu.au/items/984b1bdc-f5c0-524e-9d8c-2e34dae45727); [acousti.ca](https://acousti.ca/node/52676) [ABSTRACT]
- Trained priors: none in ModSpecSub. It uses a VAD-based noise estimate only. — [Interspeech 2009](https://www.isca-archive.org/interspeech_2009/paliwal09_interspeech.pdf)

**B. Modulation-domain Kalman filter (MDKF). So & Paliwal, Speech Commun. 53(6):818-829, 2011, DOI 10.1016/j.specom.2011.02.001 [ABSTRACT]**
- Principle: in each acoustic bin, the magnitude trajectory over frames is modelled as a low-order AR (LPC) process and tracked with a KF. A low-order predictor suffices because modulation dynamics are slow.
- Results: the oracle (clean-LPC) version beat all compared acoustic- and time-domain methods on NOIZEUS. The practical version uses **MMSE-STSA pre-enhancement before LPC analysis** and was "promising". — [Griffith record](https://research-repository.griffith.edu.au/items/72e9b234-21df-576e-89ef-25cbe81e9375)
- How the colored-noise variant (MDKFC) estimates noise LPC: average the noise modulation magnitude spectrum recursively in frames classified as noise-only, then take LPC from its autocorrelation. This procedure is described by Wang & Brookes, citing So & Paliwal. — [Wang & Brookes arXiv 1707.02651](https://arxiv.org/pdf/1707.02651v3) [FULL TEXT]

**C. Wang & Brookes, "Model-Based Speech Enhancement in the Modulation Domain," IEEE/ACM TASLP 26(3), 2018, DOI 10.1109/TASLP.2017.2786863 [FULL TEXT]** — [arXiv 1707.02651](https://arxiv.org/pdf/1707.02651v3)
- Algorithms:
  - MDKM: speech-only dynamics, Gamma prior (ICASSP 2016).
  - MDKR: jointly tracks speech **and noise** amplitudes in each bin. It uses a "Gaussring" prior, a Gaussian mixture whose centres lie on a circle in the complex plane, so speech and noise add in the **complex** domain. The output is the MMSE amplitude.
- Settings (Table I):

  | Parameter | Value |
  |---|---|
  | Sampling rate | 16 kHz |
  | Acoustic frames | 32 ms, 8 ms increment |
  | Speech modulation frames | 64 ms, 8 ms increment |
  | Noise modulation frames | 64 ms, 16 ms increment |
  | Window | Hamming |
  | Speech LPC order p | 3 |
  | Noise LPC order q | 4 |

- Speech LPC source: "estimated from each modulation frame of the logMMSE-enhanced speech". Noise LPC follows the So-Paliwal procedure above. A 200-sentence TIMIT dev set was used **only to tune parameters other than the LPC orders**. There is no trained speech model, so the method is compliant.
- Clean-speech modulation LPC prediction gain is > 10 dB at most frequencies once p ≥ 2 (Fig. 6).
- Test: TIMIT core test (192 sentences), **F16 (RSG-10)** and street noise at -10 to 15 dB.
- Results (text only, no table):
  - F16: MDKR ≈ MDKM at -10 and 15 dB. At the other SNRs (-5, 0, 5, 10 dB), MDKR gives "about 0.1 over MDKM and about 0.2 over the logMMSE enhancer".
  - MDKFC (So-Paliwal) is about +0.05 over logMMSE.
  - An IRM-DNN baseline was about equal to MDKFC.
  - Street noise: MDKR is about +0.1 over MDKM at 10 dB.
- PESQ version: cites Rix et al. 2006 (overview), so **NB vs WB is not stated**.
- Baseline: logMMSE from VOICEBOX, presumably with default settings, not tuned per-band floors.

**D. Dionelis & Brookes, phase-aware MDKF, IEEE/ACM TASLP 2018, arXiv 1708.02171 [FULL TEXT]** — [arXiv](https://arxiv.org/pdf/1708.02171)
- Settings: 16 kHz TIMIT; acoustic frames 32 ms / 8 ms; **modulation frames 64 ms / 8 ms ("full overlap")**; KF state orders p = 2 (speech log-spectrum) and q = 2 (noise); speech phase AR order 1.
- Pre-processing and baselines:
  - Speech pre-cleaning: Log-MMSE.
  - Noise prior: Gerkmann-Hendriks unbiased MMSE.
  - Phase pre-cleaning: Krawczyk-Gerkmann.
  - Baselines: Log-MMSE + MMSE noise estimator, and OMLSA + IMCRA.
  - PESQ is **ITU-T P.862 (NB)**, cited explicitly as ref [45].
- **No-ML compliance problem**: "The global speech prior distribution is obtained by multiplying an offline-trained speech model by the estimated active speech level". This global prior is multiplied with the KF local prior in Eq. (59). Use it only with that prior removed, and then no published evidence covers it.
- Results (figures only):
  - White noise: ST > Log-MMSE and OMLSA for -10 < SNR ≤ 30 dB.
  - F16: ST > both for 0 < SNR ≤ 30 dB.
  - Phase-factor modelling (α ∈ [-1,1]) beats power-additive models (α = 0) "by a large margin". It beats amplitude-additive models (α = 1) mainly at low SNR.
- Cost: real-time factor 28 for the simplified ST (with 16 ms hop and 128 ms modulation frames), and 30-50 for full SNPT, on an i5 laptop.

### Inferences
- Wang & Brookes MDKR is the only full-text-verified non-ML method that reports roughly +0.2 PESQ over a logMMSE baseline on **aircraft (F16) noise at 16 kHz with our exact frame settings**. The baseline was probably an untuned VOICEBOX logMMSE, so expect much less against our tuned LSA + bidirectional DD + per-band floors. A realistic guess is +0.03 to +0.1 PESQ-WB [speculative].
- **Cheapest way to test the core idea in our pipeline: a "modulation-domain AR prior" for ξ.** This captures the Kalman benefit without the Gaussring maths:
  1. For each bin, take the current LSA output |Ŝ| (already pre-enhanced).
  2. Fit an AR(2-3) model with a mean term on log|Ŝ| over 64 ms modulation windows (8 frames, hop 1 frame), using the covariance method.
  3. Run a scalar KF forward and backward (RTS smoother, since we are offline) on log speech power. Use the observation log(max(|Y|²-λ_N, floor)), whose variance is set from the a posteriori SNR.
  4. Use the smoothed speech power / λ_N as ξ in the existing LSA gain.

  This step is my design, not a published recipe.
- ModSpecSub is unlikely to beat our LSA. Its comparison baseline is plain MMSE-STSA, and its 256 ms modulation frames cause temporal slurring, which PESQ penalizes at onsets.
- All the modulation methods need care at the 3 s clip edges: 64-256 ms windows give few frames. Pad by reflection.

### Gaps
- No numeric PESQ tables for ModSpecSub (2009/2010) or So & Paliwal 2011 (figures only, or PDFs blocked).
- Whether Wang & Brookes report NB or WB PESQ is unknown. The MDKR Gaussring update equations (Section III-IV) were not transcribed here; they are in the arXiv text.
- No code: Wang & Brookes and Dionelis & Brookes do not state that code is released. VOICEBOX holds the logMMSE baseline (`ssubmmse`) [UNVERIFIED that the MDKF code is in VOICEBOX]. No patents were found for the MDKF family (not searched in depth).

## Q2. Harmonic regeneration (HRNR, Plapous, Marro & Scalart 2006) — exact form, ρ, patent status

### Takeaway
The exact HRNR recipe is now confirmed from the patent description:
- the regenerated signal is a half-wave rectified (`max(·, 0)`) time-domain first-pass estimate;
- it is mixed into the a priori SNR with **ρ = 0.5**;
- a Wiener gain η/(1+η) is used;
- DD β = 0.98, 8 kHz, 32 ms, 50% overlap.

US7359838 is listed by Google Patents as **expired (anticipated 2025-09-14)**. No PESQ numbers for HRNR exist in the accessible literature; only CD, segSNR and preference tests are reported.

### Cited Findings
- **Patent description equations, US7359838B2 [PATENT TEXT]** — [Google Patents](https://patents.google.com/patent/US7359838B2/en):
  - DD a priori PSD: γ̂_ss(k,f) = β·|Ŝ(k−1,f)|² + (1−β)·P[|X(k,f)|² − γ̂_bb(k,f)], with P(z) = max(z, 0) and **β = 0.98**.
  - Step 2 (TSNR): γ̂_ss2 = |H_step1·X|², η2 = γ̂_ss2/γ̂_bb.
  - Harmonic regeneration: **ŝ_harmo(t) = max(ŝ1(t), 0)**, i.e. half-wave rectification of the *time-domain* first-pass output. Absolute value and threshold max/min are listed as alternatives.
  - Combined PSD: γ̂_ss_harmo(k,f) = ρ(k,f)·|Ŝ1(k,f)|² + (1−ρ(k,f))·|Ŝ_harmo(k,f)|², with **ρ = 0.5** fixed (it may vary with frequency or time). Then η_harmo = γ̂_ss_harmo/γ̂_bb.
  - Gain: Wiener **H = η/(1+η)** at every stage.
  - Noise: recursive averaging with α = 0.8825 (about 128 ms) in noise-only frames.
  - Framing: L = 256 at **8 kHz** (32 ms), Hann, 50% overlap, FFT 512 with zero-padding, filter impulse responses truncated to 256 taps.
- **Patent status** — [Google Patents](https://patents.google.com/patent/US7359838B2/en):
  - Priority 2004-09-16 (FR 0409819); PCT/FR2005/002284 filed 2005-09-14; granted 2008-04-15.
  - Assignee France Telecom, now Orange SA.
  - Status "Expired - Lifetime", anticipated expiry **2025-09-14**. This is Google's assumption, not a legal opinion.
  - EP1789956B1 has the same family and filing date, so a 20-year term gives 2025-09-14 [UNVERIFIED for EP; not checked].
  - Claim 1 covers deriving a second signal "containing harmonics at the same positions as the useful signal" from the first estimate.
- **Reported results** (TASLP 2006, abstract and secondary summary): HRNR beats TSNR in CD and segSNR under all noise conditions. The gain is larger for street and car than for babble, and it increases with SNR. Listeners preferred HRNR. — [ISC record](https://search.isc.ac/inventory/49/788386.htm); [secondary summary](https://core.ac.uk/download/72805701.pdf) [ABSTRACT/SEARCH]
- Variant: "biased HRNR" (Tokuyama, EA2018) adds a bias to trade off distortion against musical noise. — [EA2018-82 PDF](https://masakunehp.github.io/pdf/EA2018-82.pdf) [SEARCH only]
- Code: MathWorks FEX #24462 (Scalart) implements DD, TSNR and HRNR. — [FEX](https://www.mathworks.com/matlabcentral/fileexchange/24462-wiener-filter-for-noise-reduction-and-speech-enhancement) [UNVERIFIED contents/licence]

### Inferences — fitting it into our pipeline
1. First pass: run the current pipeline (bidirectional DD + LSA with floors) and get ŝ1(t) by ISTFT.
2. Rectify: ŝ_h(t) = max(ŝ1(t), 0). Rectification creates a DC/LF component and broadband distortion. Remove the DC per frame, or high-pass at about 80 Hz, before the STFT [my addition].
3. Take the STFT with the same frames: S_h(k,l).
4. Compute ξ_h = [ρ·|G1·Y|² + (1−ρ)·|S_h|²] / λ_N with ρ = 0.5 as the start point. Try ρ ∈ {0.5, 0.7, 0.85}, and possibly ρ → 1 above about 3-4 kHz, where harmonics are not resolved at 16 kHz.
5. Gain: keep our **LSA** gain with ξ_h and the existing floors rather than switching to Wiener. Our LSA tuning (bidirectional DD, floors) is already optimized.

Risks:
- Rectifying the residual noise also produces energy in noise-only cells. If ρ is too small, this raises ξ and leaves more noise. Apply the regenerated term only where the first-pass ξ1 exceeds a threshold, or gate it by speech presence / voicing [my addition].
- At 16 kHz with broadband (not lowpass) noise, the regenerated high harmonics are mostly noise-driven.
- Expected gain: small, +0.02 to +0.06 PESQ-WB [speculative]. The cost is low: one extra ISTFT/STFT, which is the cheapest test among all candidates.

### Gaps
- No PESQ (NB or WB) for HRNR in any primary source accessible here. The TASLP 2006 full text (HAL inria-00450766) was bot-walled.
- Whether TASLP 2006 used a different ρ or a frequency-dependent ρ than the patent embodiment was not verified.

## Q3. Phase-aware amplitude estimation (Gerkmann & Krawczyk, SPL 2013) with a blind phase

### Takeaway
The estimator is a closed-form MMSE estimate of compressed amplitudes given the clean phase. Its input-output curve gives less attenuation when the noisy phase matches the predicted speech phase, and more attenuation for "noise outliers". The blind gain is about +0.25 NB PESQ in **voiced frames only**, on babble at 8 kHz. Synthesis keeps the noisy phase in the blind result.

### Cited Findings [FULL TEXT] — [Oldenburg PDF](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmannKrawczyk_amplitudeGivenPhase_SPL2013.pdf)
- Model:
  - Y = S + N, with complex Gaussian noise: p(r, φ_Y | a, φ_S) = (r / (π σ_N²)) · exp(−(r² + a² − 2ar·cos(φ_Y − φ_S)) / σ_N²).
  - Speech amplitudes follow a χ-type prior with shape μ: p(a) = 2/Γ(μ) · (μ/σ_S²)^μ · a^(2μ−1) · exp(−μa²/σ_S²).
  - The estimate is Â = (E[A^β | r, φ_Y, φ_S])^(1/β).
  - Eq. (7), closed form with parabolic cylinder functions D:

    Â = σ_N · sqrt(ξ / (2(μ+ξ))) · [Γ(2μ+β)·D_{−(2μ+β)}(ν) / (Γ(2μ)·D_{−2μ}(ν))]^(1/β)

    with ξ = σ_S²/σ_N² and, from Eq. (8), ν = −(r/σ_N) · sqrt(2ξ/(μ+ξ)) · cos(φ_Y − φ_S).
  - The PDF extraction of Eq. (7)-(8) was garbled. I re-derived the form via Gradshteyn 3.462.1, so check the constants against the PDF before coding.
- Parameters:
  - μ = 1 and β = 0.001 approximate LSA when the phase is ignored (Fig. 1). The evaluation used μ = β = 0.5.
  - Setup: 8 kHz, 32 ms segments, unbiased MMSE noise PSD, DD ξ, babble, 20 TIMIT speakers, PESQ via Loizou's implementation (NB).
- Results:
  - Clean phase in the estimator only: almost +0.35 PESQ.
  - Clean phase also used for synthesis: > +0.5.
  - Phase estimated from clean-signal f0: 87.5% overlap needed. Phase *differences* Δφ_S, Δφ_Y were used in Eq. (8) because the IWAENC 2012 method gives only phase changes.
  - **Blind** (PEFAC f0 from noisy speech): about **+0.25 PESQ-MOS in voiced speech**.
  - The baseline is the Breithaupt-Krawczyk-Martin 2008 parameterized estimator with μ = β = 0.5, not LSA.

### Inferences — fitting it into our pipeline
- We already have voiced phase reconstruction below 600 Hz from the failed test. Reuse that phase, but **only inside the amplitude estimator**: replace the LSA gain in voiced cells, with harmonic bins up to about 4 kHz, by Eq. (7) using cos(φ_Y − φ̂_S), and keep the noisy phase for synthesis.
- Two problems:
  - Our 8 ms hop (75% overlap) is coarser than the 87.5% used in the paper, so phase-advance prediction errors grow with harmonic number.
  - Using phase differences rather than absolute phase adds noise.
- A safer variant: blend the gains as G = G_LSA^(1−w)·G_PA^w, with w from the harmonic-confidence (voicing) measure [my addition].
- Evaluate on full clips. Krawczyk-Gerkmann 2014 notes gains shrink over complete signals (from the earlier round).
- Expected: +0.02 to +0.08 PESQ-WB [speculative]. Cost: medium. D_ν(·) needs `scipy.special.pbdv`, or a lookup table over (ξ, ν).

### Gaps
- No white, pink or F16 results, and no 16 kHz or PESQ-WB results. No public reference code was found in this session.

## Q4. Time-domain LPC/AR Kalman filtering (Paliwal & Basu 1987, Gibson, iterative KF)

### Takeaway
No source found in this session shows time-domain KF beating LSA in PESQ at 0-10 dB white noise. The Griffith line says performance collapses when the LPCs come from noisy speech. Later "fixes" use DNN-estimated LPC, which is excluded. The modulation-domain KF dominates the time-domain KF in their own comparisons.

### Cited Findings
- So & Paliwal, Interspeech 2008: a long state-vector KF gives higher SNR and PESQ than scalar or short state-vector KF on NOIZEUS (white and coloured noise). It does not compare against LSA. — [ISCA PDF](https://www.isca-archive.org/interspeech_2008/so08_interspeech.pdf) [SEARCH snippet]
- So & Paliwal, Interspeech 2010 (iterative KF with improved LPC): outperforms conventional iterative and non-iterative KF, MMSE-STSA and PSC on NOIZEUS. No numbers were read (PDF connection reset). — [Griffith PDF](https://maxwell.ict.griffith.edu.au/spl/publications/papers/is10_kalman.pdf) [SEARCH]
- So & Paliwal 2011: the clean-parameter MDKF beats a **time-domain KF with clean parameters**. — [Griffith record](https://research-repository.griffith.edu.au/items/72e9b234-21df-576e-89ef-25cbe81e9375) [ABSTRACT]
- Later augmented KF (Roy, Nicolson & Paliwal) uses DeepLPC/TCN to estimate LPCs, which is ML and excluded. — [DeepLPC](https://maxwell.ict.griffith.edu.au/spl/publications/papers/ieeeaccess21_sujan_deeplpc.pdf)

### Inferences
- Drop time-domain KF for class 1. The per-sample AR(10-16) model cannot be estimated reliably at 0-5 dB broadband SNR without trained or codebook LPC (excluded). The modulation-domain version captures the useful inter-frame prior at a fraction of the parameters.

### Gaps
- No PESQ table for time-domain KF vs LSA was obtained.

## Q5. Subspace / KLT (Ephraim & Van Trees 1995; Hu & Loizou 2003)

### Takeaway
No new primary PESQ evidence was found in this round. Prior-round evidence (Hu & Loizou 2007 P.835 study) shows subspace/pKLT reduced noise most but did **not** beat logMMSE in overall quality. A Griffith comparison found KLT best in objective quality for *white* noise only, with metric and numbers unread.

### Cited Findings
- Hu & Loizou 2003, generalized subspace for colored noise, IEEE TSAP 11(4):334-341 (simultaneous diagonalization with built-in prewhitening). — [ISC record](https://manuscript.isc.ac/Inventory/49/801493.htm) [ABSTRACT, earlier round]
- Hu & Loizou 2007 subjective comparison: logMMSE and MMSE-SPU at the top for OVRL; subspace not better. — [PMC2098693](https://pmc.ncbi.nlm.nih.gov/articles/PMC2098693) (cited in our report; not re-read this round)

### Inferences
- With 16 kHz and our noise PSD already accurate, KLT's per-frame eigen-decomposition (40-80 sample vectors) adds cost and the familiar "musical/tonal" residual, with no PESQ evidence of a win over LSA. Low priority.

### Gaps
- No PESQ-WB, F16 or white numbers vs LSA retrieved.

## Q6. Speech-presence-aware combination / post-processing (soft-mask post-processing, SPP-weighted frequency smoothing of gains, two-step)

### Takeaway
No new PESQ-WB evidence was found in this round. The verified "two-step" methods are:
- TSNR: redundant with our bidirectional DD;
- HRNR (Q2);
- MDKF with logMMSE pre-cleaning (Q1).

The last one is itself a two-step scheme: the first-pass LSA is used to fit a speech-dynamics model, and the second pass re-estimates ξ. This is the structure with the best evidence.

### Cited Findings
- Both Wang & Brookes 2018 and So & Paliwal 2011 use a conventional enhancer (logMMSE / MMSE-STSA) as stage 1 *only to estimate model parameters*. Stage 2 is the model-based estimator. — [arXiv 1707.02651](https://arxiv.org/pdf/1707.02651v3); [Griffith record](https://research-repository.griffith.edu.au/items/72e9b234-21df-576e-89ef-25cbe81e9375)
- Dionelis & Brookes's noise "pre-cleaning" is a VAD-smoothed AR(1) noise update: n̂_t = α_t·n̂_{t−1} + (1−α_t)·y_t, where α_t is a sigmoid of the KF-estimated SNR. — [arXiv 1708.02171](https://arxiv.org/pdf/1708.02171)

### Inferences
- Our failed attempts (cepstral smoothing, Esch-Vary, Virag) were all *smoothing/post-filters on the same DD ξ*. The untried family is **a second pass whose ξ comes from a different speech model**: AR dynamics (MDKF), harmonic regeneration (HRNR), or a phase-consistency cue (Gerkmann-Krawczyk). These can also be combined, e.g. ξ2 = geometric mean of ξ_DD and ξ_model, gated by first-pass SPP [my design].

### Gaps
- No PESQ-WB evidence was found for SPP-weighted frequency smoothing of gains.

## Q7. Ranking: (evidence of PESQ gain over LSA) × (implementation cost) × (no-ML compliance)

### Takeaway
Ranked list, with all expected deltas speculative:

| Rank | Method | Evidence | Cost | No-ML | Expected PESQ-WB |
|---|---|---|---|---|---|
| 1 | Modulation-domain AR/Kalman ξ (Wang & Brookes MDKR, or the simplified scalar KF/RTS on log speech power) | Best: about +0.2 over logMMSE, F16, 16 kHz, same frames; PESQ type unknown | Medium (simplified) to high (full Gaussring) | Yes | +0.03 to +0.1 |
| 2 | HRNR ξ (ρ = 0.5, half-wave rectification) on top of LSA | CD/segSNR/preference only | Very low | Yes (patent likely expired 2025-09) | +0.02 to +0.06 |
| 3 | Phase-aware amplitude estimator with the existing reconstructed phase as side info | +0.25 NB, voiced-only, babble, 8 kHz | Medium | Yes | +0.02 to +0.08 |
| 4 | Modulation spectral subtraction / modulation MMSE | Figures only, vs MMSE-STSA, 8 kHz AWGN | Medium | Yes | ≈0 vs tuned LSA (slurring risk) |
| 5 | Subspace/KLT, time-domain KF | No evidence of beating logMMSE | High | Yes for KF only if LPC comes from noisy data or pre-cleaning | ≈0 |
| Excluded | Dionelis-Brookes SNPT as published (offline-trained global speech prior); DeepLPC/augmented KF (DNN) | — | — | No | — |

### Cited Findings
- See the sources in Q1-Q5: [Wang & Brookes](https://arxiv.org/pdf/1707.02651v3), [Dionelis & Brookes](https://arxiv.org/pdf/1708.02171), [US7359838B2](https://patents.google.com/patent/US7359838B2/en), [Gerkmann & Krawczyk 2013](https://uol.de/f/6/dept/mediphysik/ag/speech/download/paper/gerkmannKrawczyk_amplitudeGivenPhase_SPL2013.pdf), [Paliwal et al. 2009](https://www.isca-archive.org/interspeech_2009/paliwal09_interspeech.pdf).

### Inferences
- Even the combined top three are unlikely to exceed the true-noise oracle (1.77-1.83) by much. Judge success by closing the gap from 1.65 toward about 1.8, not by reaching 1.9.
- Suggested test order:
  1. HRNR: a one-day test.
  2. Simplified modulation-domain AR prior on log|Ŝ|, with forward-backward KF/RTS and AR(2-3) over 64 ms windows.
  3. Phase-aware gain in voiced cells.

### Gaps
- NB vs WB PESQ for the Wang & Brookes results; HRNR PESQ anywhere; EP1789956 legal status; licence of any reference code.

# Classes 3-4: separating speech from tonal, harmonic and speech-like interference (sirens/alarms, bells, animals), non-ML, aimed at PESQ-WB at 16 kHz

Scope and verification note. About 20 tool calls. I extracted and read the **full text** of three primary sources: Tashev & Malvar (stationary-tone cancellation), Nørholm/Jensen/Christensen Interspeech 2015 (harmonic chirp filters) and Klapuri ISMIR 2006 (multiple-F0 salience, iterative and joint cancellation). Those are marked **[VERIFIED-FULLTEXT]**. Items taken only from search-result summaries or abstracts are marked **[SNIPPET]**. Items from background knowledge that I did not check this session are marked **[UNVERIFIED]**. The Chalmers 2025 alarm-suppression thesis exceeded the fetch size limit and was not read. This note does not repeat the earlier note (`nonstationary_tonal_noise.md`) or the report; it goes deeper on the items those flagged as gaps.

Pipeline facts assumed below (from the assignment): fs = 16 kHz, 512-sample (32 ms) window, 128-sample (8 ms) hop, so the bin spacing is 31.25 Hz. The current tonal module uses peaks 8 dB above a 15-bin median, ±2 kHz/s frame-to-frame continuity, tracks of at least 300 ms, a 400 Hz floor, YIN-f0 multiple rejection, at least 50 % unvoiced frames along the track, and detrended std of at most 6 dB. Measured failures: YIN calls 44-47 % of siren/bell noise-only frames voiced (94 % for phone tones), low tracks were speech f0, and the envelope test dropped decaying bells (-0.04).

## Q1. Discriminating speech harmonics from interference tones without learning

### Takeaway
Replace the time-domain YIN "voiced" gate with a **spectral harmonic-support test** on a whitened spectrum (Klapuri salience, f0 restricted to 70-400 Hz). A speech f0 must be supported by several consecutive harmonics, including odd ones. A siren, bell partial or dual tone produces strong time-domain periodicity, which fools YIN, but it leaves the intermediate harmonic slots of any 70-400 Hz candidate empty. Add a harmonic-chirp consistency check (slope of harmonic l = l x slope of f0) and an AM-coherence check (speech partials share a 2-10 Hz envelope). All three are deterministic and fit inside the existing STFT.

### Cited Findings
- **Klapuri salience function [VERIFIED-FULLTEXT].** s(τ) = Σ_{m=1..M} g(τ,m)·|Y(f_{τ,m})|, with f_{τ,m} = m·fs/τ. Y is the STFT of a spectrally whitened signal. The discrete version takes the max of |Y(k)| over a small bin range κ_{τ,m} around each harmonic, using Δτ = 0.5 sample spacing. Weight: g(τ,m) = (fs/τ + α)/(m·fs/τ + β). Values: α = 27 Hz, β = 320 Hz, cancellation d = 1.0 for a 46 ms frame; α = 52 Hz, β = 320 Hz, d = 0.89 for a 93 ms frame. Using power instead of magnitude in s(τ) "led to clearly inferior" results. — [Klapuri, "Multiple fundamental frequency estimation by summing harmonic amplitudes", ISMIR 2006](https://archives.ismir.net/ismir2006/paper/000125.pdf)
- **Spectral whitening in the same paper [VERIFIED-FULLTEXT].** Hann window, zero-padded to 2x. Thirty triangular bands with centre frequencies c_b = 229·(10^{(b+1)/21.4} − 1) Hz. σ_b = sqrt((1/K)·Σ_k H_b(k)|X(k)|²). Gain γ_b = σ_b^{ν−1} with ν = 0.33, linearly interpolated over bins; Y(k) = γ(k)X(k). — [Klapuri 2006](https://archives.ismir.net/ismir2006/paper/000125.pdf)
- **Iterative estimation-cancellation [VERIFIED-FULLTEXT].** (1) Y_R ← Y, Y_D ← 0. (2) Pick τ̂ = argmax ŝ(τ) on Y_R; a fast branch-and-bound block-splitting search avoids evaluating every τ. (3) Locate partials at bin ⟨mK/τ̂⟩, estimate their frequency and amplitude, and add each partial's window-shaped magnitude, weighted by g(τ̂,m), to Y_D. (4) Y_R ← max(0, Y − d·Y_D). (5) Stop when S(j) = Σ_{i≤j} ŝ(τ̂_i)/j^γ stops increasing (γ = 0.70). The joint variant scores sets with an inhibition term and uses γ = 0.73 and I = 100 candidates. Because g ≈ 1/m, the higher partials of a detected sound are only partly cancelled. That is intentional: it removes sub- and super-harmonic ghosts without destroying other sources. — [Klapuri 2006](https://archives.ismir.net/ismir2006/paper/000125.pdf)
- **Caveat on "no learning".** In that paper Klapuri obtained the shape of g(τ,m) by brute-force optimisation on instrument mixtures, then replaced it with the 2-parameter closed form above. Using the closed form with published constants involves no training on our side. It is a fixed formula, comparable to using published PESQ constants. — [Klapuri 2006](https://archives.ismir.net/ismir2006/paper/000125.pdf)
- **Klapuri 2003 [SNIPPET].** The method iteratively estimates the most prominent F0, subtracts it and repeats on the residual. Harmonicity organises the spectrum without assuming ideal harmonicity. Spectral smoothness of the partial amplitudes is used in the subtraction step, which is how it avoids eating partials of other sources at coinciding frequencies. It is robust in noise and tolerates inharmonicity. IEEE TSAP 11(6):804-816, 2003. — [TUNI research portal](https://researchportal.tuni.fi/en/publications/multiple-fundamental-frequency-estimation-based-on-harmonicitiy-a/); [Bohrium abstract](https://www.bohrium.com/paper-details/multiple-fundamental-frequency-estimation-based-on-harmonicity-and-spectral-smoothness/812369442917842944-13733)
- **Known weakness of iterative cancellation [SNIPPET].** A wrong early estimate propagates (matching-pursuit-like cumulative error), which is what motivates joint estimation. — [EURASIP JASP 2012 article](https://link.springer.com/article/10.1186/1687-6180-2012-27)
- **Harmonic chirp model [VERIFIED-FULLTEXT].** ω_l(n) = l(ω0 + k·n), with phase θ_l(n) = l(ω0·n + ½k·n²) + φ_l and s(n) = Σ_l α_l·e^{j l(ω0 n + k n²/2)}. LCMV: h = R_x^{-1}Z(Z^H R_x^{-1}Z)^{-1}1, where Z has columns z(lω0, lk) holding the chirped Fourier vectors. APES: replace R_x by Q = R̂_x − G^H W^{-1} G, where G = mean of w(n)x^H(n) and W = mean of w(n)w^H(n); Q acts as a noise-covariance estimate with the chirp-model part removed. Evaluation: synthetic signals with f0 in [150,250] Hz, k in [0,200] Hz², L = 10, N = 200, M = 50, plus one female sentence at fs = 8 kHz with f0, k and L estimated by NLS on **clean** speech, in white noise. The chirp-APES filter gave the highest output SNR. Its gain over harmonic APES tracks |k| and is near zero when |k| is small. **No PESQ is reported, and parameters came from clean speech.** The paper cites the fan-chirp transform as giving sharper harmonic peaks for gliding f0. — [Nørholm, Jensen & Christensen, Interspeech 2015, DOI 10.21437/Interspeech.2015-408](https://www.isca-archive.org/interspeech_2015/nrholm15b_interspeech.pdf); journal extension TASLP 2016 "Enhancement and noise statistics estimation for non-stationary voiced speech", DOI 10.1109/TASLP.2016.2514492 [SNIPPET] — [AAU](https://vbn.aau.dk/en/publications/enhancement-of-non-stationary-speech-using-harmonic-chirp-filters)
- **Multi-pitch NLS (Christensen, Stoica, Jakobsson, Jensen) [SNIPPET].** "Multi-pitch estimation", Signal Processing 88(4):972-983, 2008. It proposes NLS, MUSIC-type and Capon-type estimators for a set of f0s. NLS is ML under white Gaussian noise. I found no code link in this search. — [Lund record](https://lup.lub.lu.se/record/1216205); [AAU ICASSP 2007 PDF](https://vbn.aau.dk/ws/files/62684773/icassp2007.pdf); [AAU 2008 PDF](https://vbn.aau.dk/ws/files/62680311/esp2008mpitch.pdf)
- **Grouping cues [SNIPPET].** CASA grouping cues are harmonicity, common onset/offset and correlated (amplitude or frequency) modulation; Duan et al. summarise them. McAdams (JASA 1989) showed that FM coherence segregates concurrent sounds. A caveat from an MIT thesis: when partials of competing sources overlap in frequency, beating creates amplitude fluctuations that obscure each source's own modulation. — [Duan et al. TASLP](https://labsites.rochester.edu/air/publications/DuanZhang_Separation_TASLP.pdf); [McAdams 1989](https://www.mcgill.ca/mpcl/files/mpcl/mcadams_1989_jasa.pdf); [MIT thesis](https://dspace.mit.edu/bitstream/1721.1/45911/2/320768440-MIT.pdf)
- **Modulation-domain separation [SNIPPET].** Non-negative tensor factorisation of modulation spectrograms separates sources by AM rate (Barker & Virtanen 2013). It is a per-file factorisation, so it falls under the "no per-file NMF" constraint. It is cited here only as evidence that AM rate is a usable separating cue. — [Barker & Virtanen](https://homepages.tuni.fi/tuomas.virtanen/papers/barker_ntf2013.pdf)

### Inferences
- **Why YIN fails, and the fix.** YIN measures time-domain periodicity. A steady tone at f is periodic at every lag that is a multiple of 1/f, so YIN finds a "voiced" period. Two tones, such as a phone dual tone or a hi-lo alarm with harmonics, are jointly periodic at their common period. The spectral test asks a different question: *is there energy at every harmonic slot of a 70-400 Hz candidate?* Proposed gate per frame (all thresholds to tune on Train):
  1. Whiten with Klapuri's ν = 0.33 band compression (above), using our 512-point frame. Klapuri's 46 ms constants are the closest; frequency resolution is 31.25 Hz.
  2. For f0 ∈ [70, 400] Hz on a 1 Hz grid, compute ŝ(f0) with α = 27 Hz, β = 320 Hz and M chosen so that M·f0 ≤ 4 kHz.
  3. **Support count:** for the best candidate f0*, count harmonics m = 1..8 whose peak in κ_m exceeds the local median by ≥ 6 dB. Require ≥ 3 supported harmonics **including at least one odd m ≥ 3**, and require the supported set to be contiguous apart from at most one gap. A 600 Hz siren tone "explained" by f0 = 200 or 300 Hz supports only m = 3 or m = 2 (plus its own harmonics at 1200, 1800 Hz), so it fails contiguity.
  4. **Tone exclusion before the f0 search:** run the gate on Y with the current track bins (±2 bins) zeroed. If f0* loses ≥ 50 % of its salience, the frame was "voiced" only because of the tone. Call it unvoiced for that track.
  This replaces the YIN-based "≥ 50 % unvoiced along the track" criterion with "the track bins are not needed to explain any 70-400 Hz harmonic comb". It is Klapuri step 3-4 applied once, in reverse.
- **Harmonic-chirp consistency (cheap version of Nørholm).** With frame-wise f0*(l) known, a speech harmonic at track frequency f(l) must satisfy f(l) ≈ m·f0*(l) **and** df/dl ≈ m·df0*/dl. Compute a residual r = median over the track of |f(l) − round(f/f0*)·f0*(l)| / f0*. Speech partials give r < 0.03-0.05. A siren gliding independently of any voice drifts through harmonic slots, so r is large, or the harmonic number m jumps. This is the practical use of ω_l(n) = l(ω0 + kn) without building LCMV/APES filters. The full APES filter is not recommended: it needs per-frame covariance inversion, its parameters came from clean speech in the paper, and no PESQ is reported.
- **Siren harmonics also co-vary.** A wail is itself a harmonic chirp with f0 ≈ 500-1700 Hz. Co-variation therefore does not separate siren from speech; the **f0 range** does. Speech f0 ≤ ~400 Hz, siren fundamental ≥ ~500 Hz. This matches the patent observation already cited in the earlier note: siren fundamentals sit above speech f0. Implement it as "a track is speech only if a 70-400 Hz f0 explains it with support ≥ 3".
- **AM coherence test (replaces the detrended-std test that killed bells).** For a track with log-amplitude a(l), take e_s(l), the log energy of the 300-3400 Hz band with the track bins removed (a proxy for the syllabic envelope). Band-pass both to 2-10 Hz (a 0.1-0.5 s modulation window at 125 frames/s) and compute the correlation ρ. Speech harmonics: ρ high (> 0.5) when speech is present. Siren: a(l) flat, so the band-passed variance is tiny. Bell: a(l) ≈ linear decay in dB, which removes almost entirely under a 2 Hz high-pass. Classify as **interference if var(band-passed a) < θ_v OR ρ < 0.3**. The earlier test failed because detrended std penalised a decay when the clip contains a restrike or onset. Fit **piecewise-linear in dB with breakpoints at onsets** (onset = rise ≥ 6 dB within 3 frames) before taking the residual std. [Inference, not sourced; thresholds untested.]
- **Low (<400 Hz) tracks.** Keep the 400 Hz floor for unconfirmed tracks, but allow a sub-400 Hz track if it is the fundamental of a confirmed interference harmonic series. An example is a 300 Hz buzzer with 20 harmonics, which is the Tashev buzzer-2 case below.

### Gaps
- No paper evaluates harmonic-support or chirp-consistency gating for speech vs siren/bell discrimination, and none reports PESQ. The thresholds above must be tuned on Train.
- Christensen & Jakobsson, *Multi-Pitch Estimation* (Morgan & Claypool, 2009): book not accessed. Fast NLS pitch code (Nielsen, Jensen, Christensen, "Fast fundamental frequency estimation", TASLP 2017, reportedly on GitHub) [UNVERIFIED].
- Duan, Pardo et al. "multi-pitch streaming" / harmonic separation details not extracted.

## Q2. Sirens and alarms: tracking and removal (notch, ALE, PLL/Kalman, sinusoidal subtraction)

### Takeaway
The only single-channel tone-removal paper with full details found is Tashev & Malvar's **STFT-domain adaptive tone cancellation**. It estimates a per-bin complex tone component and its frame-to-frame rotation, then *subtracts* it before a conventional suppressor. It improves SNR by 14-16 dB on buzzers and does no harm to clean speech (+0.3 dB). It handles stationary tones only. Sweeping sirens need the same subtraction driven by an explicit chirp track. Patent data give siren sweep parameters that our ±2 kHz/s tracker cannot follow for yelp.

### Cited Findings
- **Tashev & Malvar, "Stationary-tones interference cancellation using adaptive tracking" (Microsoft Research) [VERIFIED-FULLTEXT; venue and year not printed in the PDF, likely ICASSP ~2007-2008, UNVERIFIED].**
  - Model: Z_k^{(n)} = Σ_i W_T(k)·A_i·e^{−j2πnTf_i} + noise. Extrapolation: Ẑ_k^{(n)} = Ẑ_k^{(n−1)}·Ŷ_k^{(n−1)}, where Y_k is the per-bin complex "rotation speed". The rotation can differ from the bin's own centre-frequency rotation because of window leakage, and one tone is assumed to dominate each bin.
  - Cancellation: Ŝ_k = X_k − Ẑ_k. The authors note that cancellation adds an error-noise component λ_E.
  - Updates, gated by the per-bin speech-absence probability p_k:
    - Ẑ ← (1−α p)·Ẑ_prev + α p·X, with α = T/τ_Z.
    - λ_N ← (1−α p)·λ_N + α p·|X − Ẑ|².
    - Ŷ ← (1−β p)·Ŷ_prev + β p·Y_mom, with Y_mom = X^{(n)}/(X^{(n−1)} + ε) normalised to unit magnitude.
  - Settings: 16 kHz, MCLT, 320-sample block, T = 20 ms, τ_Z = τ_Y = 0.08 s, Sohn VAD for p. Initialisation: Z from the first frame, Y = e^{−j2πkT fs/K}.
  - Results (SNR improvement): white noise 0.00 dB; clean speech +0.30 dB; office noise +2.89 dB; buzzer 1 (~2600 Hz, 3 harmonics) +15.89 dB; buzzer 2 (~300 Hz, 20 harmonics) +13.79 dB. Listening showed no audible distortion of clean speech and no musical noise. Convergence takes < 0.24 s in principle; in practice it was limited by the VAD (~3.5 s to 99 %).
  - Motivation: a Gaussian-PDF suppressor (Wiener or Ephraim-Malah) turns into a notch filter on tone bins and removes the speech there. Their algorithm is intended as a **pre-processor before a gain-based suppressor**. No PESQ was reported.
  — [Microsoft Research PDF](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/Tashev_Malvar_StationaryTonesCancellation.pdf)
- **Offline line-tracking methods cited by Tashev & Malvar.** ARCAP + Kalman (Roguet et al. 1996), forward-backward Kalman with Fraser smoothing (Davy et al. EUSIPCO 1998), particle filters for TVAR spectral lines (Andrieu, Davy, Doucet, IEEE TSP 51(7), 2003), and an image-processing approach for removing stationary tones from speech (Andia, ICASSP 2006). They describe these as "suitable for off-line processing", which suits our offline 3-s clips. — [Tashev & Malvar](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/Tashev_Malvar_StationaryTonesCancellation.pdf)
- **Regalia lattice adaptive IIR notch [SNIPPET].** Notch frequency and bandwidth are tuned independently through a planar-rotation lattice all-pass. It is a globally convergent, **unbiased** single-sinusoid frequency estimator, independent of notch bandwidth. A complex-valued ANF variant tracks analytic tones and chirps faster than gradient descent, and a thesis covers chirp tracking with an adaptive bandwidth. A EUSIPCO 2013 paper notes that the settings minimising signal-tracking error differ from those minimising frequency-tracking error. — [Regalia chapter](https://www.taylorfrancis.com/chapters/mono/10.1201/9781315136653-10/adaptive-notch-filters-phillip-regalia); [EUSIPCO 2013](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2013/papers/1569732001.pdf); [complex ANF thesis](https://westminsterresearch.westminster.ac.uk/download/98dce02a6c0491282f1418a395eee61c447bd2d31dc0f5063c8adf5eb6313f84/826695/09181117.pdf); a Python example exists in [lattice-dsp docs](https://lattice-dsp.readthedocs.io/en/stable/examples/generated/adaptive_notch_tracking.html) (licence not checked).
- **Siren signal parameters, from US patents [SNIPPET; numbers differ between patents].**
  - Hi-lo: two alternating tones, e.g. 540 Hz and 660 Hz, ~0.575 s each.
  - Wail: non-linear sweep over ~800-1700 Hz with a period of ~4.92 s (~10 cycles/min).
  - Yelp: same band as wail with a period of ~0.32 s.
  - Localiser: white noise plus a 500-1800 Hz sweep with a period of ~0.384 s.
  - Another patent gives an overall band of ~400-1400 Hz. Older detectors tuned to wail missed yelp and vice versa.
  - A tracking detector design: a voltage-controlled band-pass follows the dominant pitch and rejects erratic, rapid centre-frequency changes.
  — [US 11,295,757](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11295757); [US 11,804,239](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11804239); [US 4,864,297](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4864297); [US 4,158,190](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4158190); [US 4,956,866](https://patents.google.com/patent/US4956866). Earlier note's Applied Acoustics source: wail ~500-1700 Hz, period ~4.15 s. Legal status of these patents not checked; detection patents do not cover suppression in any case.
- **Alarm suppression in emergency-call speech [SNIPPET only].** Chalmers MSc thesis, 2025: model-based filters (LPC, cepstral liftering) against alarm tones. A commercial tool (Webex) outperformed the proposed model-based filters. Numbers were not read because the file exceeded the fetch limit. — [Chalmers ODR](https://odr.chalmers.se/bitstreams/fc7b1269-bc27-4313-ade3-b0920c383459/download)
- **No reference-free single-channel siren paper with PESQ was found**, consistent with the earlier note.

### Inferences
- **Slope limits, from the patent numbers.**
  - Yelp sweeps ~900 Hz each way in ~0.16 s, so about **5.6 kHz/s** on the fundamental and ~11 kHz/s on the 2nd harmonic. At an 8 ms hop that is 45-90 Hz per hop, i.e. 1.4-2.9 bins.
  - Our ±2 kHz/s (16 Hz/hop) gate breaks yelp tracks into fragments shorter than 300 ms, so they are rejected.
  - Wail averages ~0.4-0.6 kHz/s, which is fine.
  - Hi-lo is two steady segments of ~0.575 s with a frequency jump. Each segment passes on its own, but the jump ends the track.
  - Proposals: (a) raise the gate to ~±8 kHz/s above 600 Hz, with a curvature (second-difference) limit to keep it from jumping between unrelated peaks; (b) link hi-lo segments by allowing a track to "re-join" a frequency it held within the last 1.5 s.
  - Measure the actual slope histogram on Train alarm_siren before committing.
- **Window smearing on fast sweeps.** At 5.6 kHz/s a 32 ms window spans ~180 Hz, about 6 bins, so the peak flattens and drops. It may fall below the "8 dB above median" threshold. Options:
  - Detect on a 16 ms window, either a second STFT or a zero-phase interpolation.
  - Use a **fan-chirp / chirp-compensated FFT** for the detector only. Multiply the frame by e^{−jπ·c·t²} for a small grid of c (e.g. ±2, ±4, ±8 kHz/s), keep the c that maximises peak sharpness, and record c as the track slope. Nørholm et al. cite the fan-chirp transform for exactly this sharpening effect.
- **Remove versus suppress for alarms.** Port the Tashev & Malvar recursion offline and track-driven:
  - For each confirmed interference track (frequency f(l), harmonics h·f(l)), estimate the complex tone component in the STFT: Ẑ_k(l) = A(l)·e^{jφ(l)}·W(k − f(l)/Δf), where W is the analysis window's transform.
  - Get A and φ by least squares over the ±2 track bins, **using only frames and bins where the speech-support test of Q1 fails**.
  - Interpolate or smooth A(l) and the phase increment across speech-occupied frames. This is non-causal: forward-backward smoothing over the whole clip, the Davy/Fraser idea.
  - Subtract Ẑ from X, then feed the residual to the existing LSA with the **residual-error variance** λ_E = smoothed |X − Ẑ|² (measured in noise-only frames) added to the noise PSD on those bins. This is exactly the authors' "pre-processor before suppressor" design.
  - For steady alarm tones and hi-lo segments, Tashev's per-bin (Z, Y) recursion can be used almost unchanged. Rescale the constants for an 8 ms hop: α = β = T/τ = 0.008/0.08 = 0.1, with p from our SPP. For sweeping wail and yelp the per-bin recursion cannot follow, so use the track-driven model.
- **Time-domain alternatives (ANF/ALE).** A cascade of Regalia notches can remove 1-3 steady tones. During speech, however, a notch removes any speech harmonic at that frequency, which is the same failure as a suppressor. For a chirp the notch lags unless bandwidth adapts. Offline STFT modelling dominates for our setting. Keep the ANF only as an unbiased **frequency estimator** for refining track frequency (sub-bin accuracy matters for subtraction depth). [Inference]
- **Subtraction accuracy budget.** To cancel a tone by 15 dB, the residual |Z − Ẑ|/|Z| must be ≤ 0.18. A pure frequency error δf over one 32 ms window gives a phase drift of 2π·δf·0.032 rad, so δf must be well under ~1 Hz for a 15 dB null at the window edges. Sub-bin frequency estimation (quadratic or Gaussian interpolation on the log magnitude, or ANF/NLS refinement) is therefore mandatory. For sweeping tones, model f(t) inside the frame (the chirp term) or the null collapses. This explains why Tashev reported residuals when the buzzer level changed. [Inference from standard sinusoid-estimation arithmetic]

### Gaps
- No PESQ for any tone-cancellation method. Tashev & Malvar report SNR only.
- Exact Tashev & Malvar venue and year; whether Microsoft holds a patent on it [UNVERIFIED].
- No verified data on how often our 187 alarm_siren files are wail, yelp, hi-lo, steady beeps or phone tones. This is a Train measurement task.

## Q3. Bells: modelling decaying inharmonic partials

### Takeaway
Exponentially damped sinusoid (EDS) models fitted with ESPRIT, matrix pencil or iterative estimate-and-subtract (HRLib/DAFx) are mature for musical tones. They are feasible per partial on a 3-s clip after band-pass and decimation. For our purpose, a lighter **per-track log-linear decay fit** in the STFT, plus complex subtraction or PSD prediction, captures most of the benefit. The Tashev per-bin rotation model already contains damping (|Y| < 1).

### Cited Findings
- **EDS model and ESPRIT [SNIPPET].** Each component is x(n) = Σ a_k·z_k^n with z_k = e^{(−d_k + jω_k)}. Subspace methods such as ESPRIT estimate (d_k, ω_k) more accurately and efficiently than FFT or least squares for EDS. — [arXiv 2401.01255](https://arxiv.org/pdf/2401.01255)
- **Per-partial ESPRIT after band-pass and decimation [SNIPPET].** Guitar-string analysis isolates each partial with a linear-phase FIR band-pass, decimates, and runs ESPRIT for K damped modes around each partial. Closely coupled double modes within a partial need extra handling. Church bells are known to have doublet partials, so this is relevant. — [JCAA paper](https://jcaa.caa-aca.ca/index.php/jcaa/article/download/2446/2195/2585)
- **HRLib / ESPRIT sinusoid + noise decomposition [SNIPPET].** Telecom Paris (Badeau, David et al.) decomposes audio into EDS plus AR noise. Model order comes from ESTER. An iterative M-order decomposition removes one component at a time (Boyer & Rosier, DAFx 2002). Licence of HRLib not checked. — [HRLib](https://adasp.telecom-paris.fr/resources/2010-02-19-hrlib); [DAFx 2002 Boyer & Rosier](https://www.dafx.de/paper-archive/2002/DAFX02_Boyer_Rosier_iterative_method_HEDS_model.pdf); [ESTER order selection](https://typeset.io/pdf/selecting-the-modeling-order-for-the-esprit-high-resolution-g15v8joucw.pdf)
- **Complexity [SNIPPET].** High-resolution subspace estimation is normally associated with high computational complexity, which creates an accuracy-versus-cost trade-off. — [AAU parameter extraction](https://vbn.aau.dk/ws/files/16209570/parameter_extraction_final.pdf)
- **Bell partial analysis precedent [SNIPPET].** A study of bell tones with parametric analysis exists (University of Belgrade "zvona" paper); not read. — [ipb.ac.rs](https://mail.ipb.ac.rs/~isalom/zvona/rad1.pdf)
- **Tashev & Malvar's Y_k [VERIFIED-FULLTEXT].** Y_k is a free complex per-bin multiplier estimated from X^{(n)}/X^{(n−1)}. The paper normalises Y_mom to unit magnitude, which removes the decay. Leaving the magnitude in turns the same recursion into a one-pole damped-sinusoid predictor. — [Tashev & Malvar](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/Tashev_Malvar_StationaryTonesCancellation.pdf)

### Inferences
- **Feasibility on 3-s clips.** Bell partials ring for seconds, so a 3-s clip holds one or a few strikes. Per partial, band-pass ±50 Hz, decimate to ~200-400 Hz, and run ESPRIT or matrix pencil on a Hankel matrix of about 100 x 100 with model order 1-3 (to catch doublets). That is a few ms per partial; with 10-20 partials it is negligible offline. The difficulty is **speech overlap**: ESPRIT on segments containing speech harmonics near the partial will bias (d, ω). Mitigations:
  - (a) Fit only on segments flagged speech-absent by the Q1 support test.
  - (b) Fit the decay from the strike onset up to the first speech onset, then extrapolate.
  - (c) A robust log-linear fit of track amplitude in the STFT (Huber or median of slopes) over unflagged frames gives d directly at almost no cost.
- **Recommended bell path (cheapest first).**
  1. Fix the envelope test so bells are accepted: piecewise-linear dB fit with onset breakpoints (Q1). This alone should recover the −0.04 lost.
  2. **Predict, don't measure**: the bell-partial noise PSD in speech frames is P(l) = P(l0)·10^{−s(l−l0)/10}, using the slope s fitted on clean segments.
  3. Optional complex subtraction: the frequency is constant and the phase advances by 2πf·hop. A single complex amplitude per strike plus (d, f) gives Ẑ_k(l) analytically, so subtract it and add λ_E to the PSD. This is where ESPRIT or matrix pencil precision (sub-Hz frequency, accurate d) pays off. Without it, subtraction leaves residue (see the Q2 accuracy budget).
- **Inharmonic partials** are detected by the same tonal tracker. The difference from sirens is constant frequency plus monotone decay plus a common onset across partials. A **common-onset grouping** (≥ 3 tracks starting within ±2 frames, decaying, not explained by a 70-400 Hz comb) is a strong bell signature and distinguishes bells from speech, which has harmonic onsets but syllabic offsets.

### Gaps
- No paper applies EDS/ESPRIT modelling to remove bells from speech, and none reports PESQ.
- HRLib licence and current availability unverified.

## Q4. Animal sounds: bird chirps, barks, harmonic cries

### Takeaway
I found no non-ML speech-in-animal-noise enhancement paper with objective scores. The usable pieces are: chirp/ridge detection of FM calls (fast FM, mostly > 2 kHz), the transient path from the previous report for barks, and Klapuri's iterative second-f0 estimation for harmonic cries whose f0 lies above the speech range or does not fit a speech comb.

### Cited Findings
- **FM call detection in spectrograms [SNIPPET].** A 2008 IEEE paper detects frequency-modulated calls of birds, crickets and frogs from background noise using a band threshold filter on spectrograms. — [search result record](https://searchworks.jioinstitute.edu.in/articles/edb__33883332)
- **Bird-sound denoising papers are ML-based or bird-targeted [SNIPPET].** BirdDiff (2025) uses multi-band spectral subtraction (~10.45 dB SNR gain) before a diffusion model. DVAD (2022) uses image segmentation. These enhance birds, not speech against birds. — [arXiv 2509.00318](https://arxiv.org/html/2509.00318v1); [arXiv 2210.10196](https://ar5iv.labs.arxiv.org/html/2210.10196)
- **Unsupervised FM/common-fate separation [SNIPPET].** Vibrato NTF extends NMF with local FM estimates (common fate). Per-file factorisation, so excluded by our constraints. — [arXiv 1606.00037](https://arxiv.org/pdf/1606.00037)
- **Second-pitch estimation** follows the Klapuri iterative and joint methods [VERIFIED-FULLTEXT], with candidate f0 up to 2100 Hz in the original evaluation. — [Klapuri 2006](https://archives.ismir.net/ismir2006/paper/000125.pdf)

### Inferences
- **Birds.** Chirps sweep at tens of kHz/s (my estimate, not sourced). At an 8 ms hop that is several bins per hop, so the current ±2 kHz/s continuity gate and the ≥ 300 ms track rule both reject them, because a chirp lasts 20-200 ms. A dedicated detector:
  - Ridge points > 2 kHz that are ≥ 10 dB above the local median.
  - Link with a slope gate of up to ±40 kHz/s, keeping segments ≥ 40 ms.
  - Require no 70-400 Hz comb explanation (Q1).
  - Mark ±2 bins along the ridge and add the excess power over the interpolated floor to the noise PSD.
  - Because the events are short, use suppression, not subtraction. Phase modelling of fast chirps is fragile.
  - Repeated syllables in a 3-s clip (bird song repeats) could be matched to raise confidence.
- **Barks.** Broadband, 0.1-0.3 s, with a harmonic f0 often in the speech range. This is the hardest case for the harmonic test. Route barks to the bounded transient path from the earlier report (Talmon bidirectional minima, capped G_t), not to the tonal module.
- **Harmonic cries (meows, howls, whines).**
  - Run Klapuri iterative cancellation with f0 ∈ [70, 2000] Hz. If the most salient f0 is outside the speech range, or two f0s coexist with the non-speech one persisting ≥ 300 ms, treat that source's partials (from Klapuri step 3) as interference tracks.
  - Use the Q1 AM-coherence test to decide which of two harmonic sources is speech: the speech one co-modulates with broadband (unvoiced) energy and has 4-8 Hz syllabic structure.
  - Failure mode: octave relations between the two f0s (Klapuri's smoothness and g weighting reduce, but do not remove, this).

### Gaps
- No objective-score evaluation of any non-ML method on speech + animal noise.
- Real slope distributions of bird chirps in our Train animal files are unknown. Measure them before setting gates.

## Q5. Subtracting a modelled interference vs adding its power to the noise PSD for an LSA gain: which is better for PESQ?

### Takeaway
For **stable, well-predicted tones** (steady alarms, hi-lo segments, bell partials with a good decay fit), subtraction before the suppressor is better in principle. It avoids the notch that a Gaussian suppressor carves into speech harmonics at the tone bins (Tashev & Malvar's motivation, verified), and it showed no harm on clean speech. For **fast or poorly modelled components** (yelp, bird chirps, onset regions), subtraction residue can *add* energy, and PESQ penalises added energy more than removed energy. Keep PSD/suppression there. The robust design is a hybrid: subtract the model, then add the *model-error* variance λ_E to the noise PSD.

### Cited Findings
- A suppressor with a Gaussian noise model on tone bins converts to a notch filter and removes speech at those frequencies. Subtraction of the extrapolated tone model keeps speech intact. Clean-speech test: +0.30 dB with no audible distortion. Buzzer suppression of 13.8-15.9 dB. Subtraction adds an estimation-error noise λ_E. The method is intended as a pre-processor so that the following suppressor can apply less reduction, giving less distortion and musical noise. — [Tashev & Malvar](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/Tashev_Malvar_StationaryTonesCancellation.pdf) [VERIFIED-FULLTEXT]
- Patent US 8,489,396 (suppression approach) attenuates each tonal peak only down to an interpolated floor. Spectral suppression "can reduce tonal noise but cannot eliminate it". — [USPTO 8489396](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8489396) (from the earlier note)
- PESQ asymmetry: energy added where the reference is quiet is penalised more (asymmetry factor up to 12 in A); removed energy is not counted in A; there is a ±~4 dB dead zone. — [ludlows/PESQ](https://github.com/ludlows/PESQ) (from the earlier report)
- Model-based enhancement in general introduces its own artefacts; this is a general caution. — [search result, Milner Eurospeech 1999](https://www.isca-archive.org/eurospeech_1999/milner99_eurospeech.html) [SNIPPET]

### Inferences
- **Decision rule per track:**
  - Subtract only if the model's prediction error in speech-absent frames, E_res = 10·log10(Σ|X − Ẑ|²/Σ|X|²) on track bins, is ≤ −10 dB.
  - Otherwise fall back to PSD addition: today's excess-over-floor on ±2 bins.
  - In both cases add λ_E (or the excess) to the noise PSD for the LSA.
  - When subtracting, never let |X − Ẑ| exceed |X| in a bin. Clip Ẑ to the component of X along Ẑ's direction, i.e. project: Ẑ' = max(0, Re(X·Ẑ*)/|Ẑ|²)·Ẑ, capped at 1. This guarantees subtraction never adds energy, which protects the PESQ A-term.
- **Why subtraction may matter here.** The oracle gap (alarm_siren 1.70 vs 2.28, bell 1.61 vs 2.59) was measured with the true noise *periodogram* in an LSA, i.e. with suppression, not subtraction. So the oracle shows that suppression with a perfect PSD is enough for +0.58 to +0.98. Subtraction is a way to approach that oracle when our PSD is wrong on speech-overlapped tone bins. It could also exceed the oracle on bins where a tone sits on a speech harmonic: the oracle LSA still notches those, while subtraction keeps the speech. Expected ordering for PESQ: hybrid (subtract + λ_E) ≥ PSD-excess (current) on steady tones and bells; PSD-excess ≥ subtraction on yelp and birds. All of this is unmeasured.

### Gaps
- No published PESQ comparison of tone subtraction vs tone suppression was found.

## Q6. Ranking: evidence x implementation cost x no-ML compliance

| Rank | Candidate | Target | Evidence | Cost | No-ML | Main risk |
|---|---|---|---|---|---|---|
| 1 | Replace YIN gate with whitened Klapuri harmonic-support test (70-400 Hz, ≥ 3 contiguous harmonics incl. odd, tone-exclusion check) | siren, bell, phone tones, animal | Method verified (Klapuri 2006, F0 accuracy only, music); no PESQ | Low (one salience pass per frame, ~100 candidates x 8 harmonics) | Yes (published closed-form constants) | Speech with weak harmonics (breathy, low SNR) flagged unvoiced, so speech harmonics get suppressed. Keep the existing 400 Hz floor and the excess-over-floor PSD as a damage limiter. |
| 2 | Envelope-test fix: piecewise dB-linear (onset breakpoints) + 2-10 Hz AM coherence with the speech band | bell (recover −0.04), siren | Grouping cue literature (CASA); no PESQ | Very low | Yes | Beating between a tone and a speech harmonic creates spurious AM (MIT caveat) |
| 3 | Slope-gate and window fixes for yelp/hi-lo: ±8 kHz/s with curvature limit, hi-lo re-joining, chirp-compensated (fan-chirp-like) detection | alarm_siren (187 files) | Siren parameters from patents (SNIPPET); slope arithmetic is mine | Low-medium | Yes | Tracker jumps to speech harmonics. Mitigate with test 1. |
| 4 | Track-driven complex subtraction + λ_E PSD (Tashev & Malvar generalised; energy-non-increasing projection) | steady alarms, hi-lo, bells | Verified 14-16 dB tone reduction, 0.3 dB on clean speech; no PESQ | Medium (sub-bin frequency, per-frame LS amplitude/phase, forward-backward smoothing) | Yes | Residue when the model is off: gate by E_res ≤ −10 dB |
| 5 | Bell decay prediction (robust log-linear fit; ESPRIT/matrix pencil for subtraction quality) | bell (15 files) | EDS/ESPRIT mature in music analysis; no speech/PESQ | Low (fit) / medium (ESPRIT) | Yes | Doublets, restrikes; small file count means overfit risk |
| 6 | Bird chirp detector (>2 kHz ridges, up to ±40 kHz/s, ≥ 40 ms, no comb) | animal | FM call detection exists (SNIPPET); no speech-enhancement paper | Low | Yes | Speech fricative/formant transitions above 2 kHz. Require ≥ 10 dB peakiness and no comb. |
| 7 | Klapuri iterative second-f0 for harmonic cries | animal | Verified method (music); no speech+animal eval | Medium | Yes | Octave errors; barks in speech f0 range |
| 8 | Harmonic-chirp LCMV/APES filtering of speech (Nørholm) | all voiced | Verified oSNR gains, 8 kHz, white noise, parameters from clean speech; no PESQ | High (per-frame matrix inversion, needs accurate f0 and chirp from noisy data) | Yes | Parameter errors in noise; not designed for tonal interference. Not recommended beyond the consistency check in Q1. |
| 9 | Time-domain adaptive notch (Regalia lattice/complex ANF) cascade | steady tones | Verified as frequency estimator only (SNIPPET) | Low | Yes | Notches speech harmonics; lags chirps. Use only as a frequency refiner. |

Patents and licences:
- Siren detection patents (US 11,295,757; US 11,804,239; older US 4,864,297, 4,158,190, 4,956,866) cover detection and localisation, not suppression. Their status was not checked.
- The annoyance-suppression family (US 9,589,574 etc.) and US 8,489,396 come from the earlier note, status not checked.
- No patent was found covering Klapuri salience or the Tashev & Malvar method; that does not mean none exists [UNVERIFIED].
- HRLib and lattice-dsp licences not checked. Klapuri and Tashev are papers only; no code was found.

### Takeaway
The best ratio comes from fixing the discrimination layer (ranks 1-3). It is cheap, fully non-ML and directly addresses the measured failures: YIN false-voicing of 44-94 %, dropped bells, and probable yelp fragmentation. Subtraction (rank 4) is the main new mechanism with real verified tone-removal evidence and a plausible route past the PSD approach on tone-on-harmonic bins. None of these has a published PESQ number, so each must be validated on Train/Validation.

### Cited Findings
- See the citations in Q1-Q5. No source found reports PESQ (NB or WB) for non-ML removal of sirens, bells or animal sounds from speech.

### Inferences
- Suggested experiment order: rank 2 (minutes, recovers bell), then rank 1 (replace the YIN gate and log the voiced-fraction histograms on siren/bell noise-only frames; the target is < 10 %), then rank 3 (measure the slope histogram first), then rank 4 on steady and hi-lo tracks only, then rank 5.

### Gaps
- No objective benchmark exists. The share of wail, yelp, hi-lo, beep and phone tones in our 187 alarm files is unknown and should be measured before tuning.

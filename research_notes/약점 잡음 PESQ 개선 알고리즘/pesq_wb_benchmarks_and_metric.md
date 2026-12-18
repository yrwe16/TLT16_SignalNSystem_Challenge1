# PESQ-WB benchmarks for non-ML enhancement, and how the PESQ-WB algorithm scores processed speech

Notation: "PESQ-WB" = ITU-T P.862.2 MOS-LQO (16 kHz, range ~1.04-4.64). "PESQ-NB" = P.862 raw (-0.5..4.5) or P.862.1 MOS-LQO, at 8 kHz. "raw" = the internal P.862 score before the WB logistic mapping. Section 2's findings come from reading the ludlows/PESQ C source (PyPI `pesq`, a wrapper of the ITU reference code). That is very likely the implementation the challenge scorer uses, but this was not checked against the challenge code.

## 1. Published PESQ of classic (non-ML) methods per noise type and SNR, and the non-ML vs DL gap

### Takeaway
There are few published per-noise-type PESQ-WB tables for classic methods. Most classic-method papers report narrowband PESQ, or do not say which version. On VoiceBank+DEMAND, which has milder input SNRs than our 0-15 dB, the classic baselines reach PESQ-WB ~2.2-2.3 from a noisy 1.97, a gain of about +0.25-0.37. That matches our overall gain of +0.48 at harder SNRs. A peer team in what looks like the same course challenge reports MMSE-LSA at 1.75 Validation PESQ, against our 1.954. Lifting every weak type to >= 1.9 would need about +0.3 PESQ-WB on the hardest types (water, broadband, hf_channel, cockpit). I found no published classic method that gets that kind of gain on non-stationary or broadband noise at 0-5 dB.

### Cited Findings
- **VoiceBank+DEMAND (16 kHz, PESQ-WB per P.862.2):** Noisy 1.97 / Wiener 2.22 / SEGAN 2.16. CSIG 3.35/3.23/3.48, CBAK 2.44/2.68/2.94, COVL 2.63/2.67/2.80, SSNR 1.68/5.07/7.73. The Wiener baseline is the a priori SNR Wiener filter of Scalart & Filho 1996, taken from the code in Loizou's book. The paper says PESQ is the "wide-band version recommended in ITU-T P.862.2". — [Pascual et al., SEGAN, arXiv:1703.09452](https://arxiv.org/html/1703.09452v3)
  - So a plain Wiener filter gives +0.25 PESQ-WB on VB-DEMAND, and the first GAN (SEGAN) was below it on PESQ.
- **LogMMSE (LSA) on VB-DEMAND:** PESQ 2.34, listed as a classical baseline. The paper cites OM-LSA for it, and I could not confirm where the number comes from (**unverified**). — [DOM-MUSE, Electronics 2026](https://www.mdpi.com/2079-9292/15/10/2159)
- **DL calibration on VB-DEMAND (aggregator figures, unverified):** Conv-TasNet ~2.53, Demucs ~2.93-3.07, modern lightweight models >3.4. — [IMSE, arXiv:2511.14515](https://arxiv.org/pdf/2511.14515); [Emergent Mind VB-DEMAND summary](https://www.emergentmind.com/topics/voicebank-demand-dataset-6a395fe3-bd1f-41ee-919b-0986fce1d1f3). On the same set, classic ≈ 2.2-2.3 and SOTA DL ≈ 3.3-3.6, so DL gains roughly 3-5 times as much over noisy as classic methods do.
- **NOISEX-92 white/pink/babble, IEEE sentences at 16 kHz, 0/5/10 dB, P.56 level:**

  | Noise / SNR | Noisy | MMSE-LSA | Best classic shown (Mod-SSub) |
  |---|---|---|---|
  | Babble 0 dB | 1.65 | 2.05 | 2.12 |
  | Babble 5 dB | 2.25 | 2.62 | 2.70 |
  | Babble 10 dB | 2.95 | 3.28 | 3.35 |
  | Pink 0 dB | 1.85 | 2.22 | 2.30 |
  | Pink 5 dB | 2.45 | 2.82 | 2.90 |
  | Pink 10 dB | 3.15 | 3.40 | 3.48 |
  | White 0 dB | 1.95 | 2.35 | 2.42 |
  | White 5 dB | 2.60 | 2.95 | 3.02 |
  | White 10 dB | 3.30 | 3.55 | 3.60 |

  The paper cites P.862 with range [1, 4.5] and never mentions P.862.2. Noisy white at 0 dB scoring 1.95 is much too high for PESQ-WB, so these are almost certainly **NB** scores. The numbers are also suspiciously regular, so treat them as indicative only. — [Psychoacoustic fusion framework, arXiv:2202.05272](https://arxiv.org/html/2202.05272)
  - The pattern still holds: MMSE-LSA adds about +0.35-0.40 NB at 0-5 dB and +0.25 at 10 dB. Babble gains the least relative to its starting point.
- **OM-LSA at babble 0 dB:** PESQ ≈ 2.06 (SMPO 2.01, MMSE-SPP 2.08, wavelet methods 2.11-2.25). PESQ version not stated, probably NB (**unverified**). — [slide deck "01 8445 speech enhancement"](https://www.slideshare.net/slideshow/01-8445-speech-enhancement/238919625)
- **A gain function beats LSA by ~0.3 PESQ at babble −5 dB** (TASLP 2016), read off a figure, version not stated. — [dl.acm.org TASLP.2016.2533867](https://dl.acm.org/doi/pdf/10.1109/TASLP.2016.2533867)
- **Hu & Loizou 2007, P.835 subjective test on NOIZEUS, 13 algorithms (8 kHz):** MMSE-SPU, logMMSE, logMMSE-ne, pMMSE and multi-band spectral subtraction were best for overall quality. Subspace methods (pKLT) suppressed the most noise but had poor overall quality. Only some algorithms significantly improved overall quality, mostly in car, street and train noise. **None** significantly improved overall quality in multi-talker babble. Fitted model: OVL = −0.0783 + 0.571·SIG + 0.366·BAK. The paper reports no PESQ values. — [Hu & Loizou, Speech Commun. 49:588-601 (2007), PMC2098693](https://pmc.ncbi.nlm.nih.gov/articles/PMC2098693); [NOIZEUS](https://ecs.utdallas.edu/loizou/speech/noizeus/)
- **Peer reference in the same course challenge:** a team's repository reports "MMSE-LSA, val PESQ 1.7505" as its fallback (described as wideband). — [GitHub pauljh4323/SGSYS_13thTeam_NoiseReductionChallenge](https://github.com/pauljh4323/SGSYS_13thTeam_NoiseReductionChallenge)

### Inferences
- **Same metric, different data:** a classic method typically adds +0.25-0.4 PESQ (NB or WB) over noisy at 0-10 dB on stationary or quasi-stationary noise (white, pink, car, F16-like). We add +0.48 WB overall (1.470 → 1.954), which already sits at the top of that classic range. The weak types are at +0.07-0.25 over their own noisy baselines. Those baselines were not given per type, so this is an estimate.
- **Raising water, broadband, hf_channel and cockpit from 1.54-1.62 to >= 1.9** means +0.28 to +0.36 WB, and that has to come on top of the gain we already get on those files. Even the strongest published classic results on white noise at 0 dB (+0.4 NB) do not clearly get there in WB. Babble, the closest analogue to non-stationary types like water, animal and bells, is where classic methods fail subjectively (Hu & Loizou 2007).
- **What our oracle numbers say:** with the true noise periodogram, our pipeline reaches 1.77-2.63 on the weak types. If an oracle-noise run is below 1.9 for some type (water is the likely candidate), no better noise estimator can reach 1.9 for that type. Only a different gain or post-processing rule can, which is where the PESQ levers in Section 2 come in. The IRM gap (3.4-4.4) shows that the per-bin gain itself has large headroom.
- **Realistic expectation:** >= 1.9 on every type is unlikely to be fully reached without ML. Moving the weakest types by +0.1-0.2 through PESQ-specific gain shaping (Section 2) is plausible.

### Gaps
- I found no source tabulating classic-method PESQ-WB per NOISEX type (F16, cockpit, factory, machine-gun) at 0-15 dB. The β-order MMSE papers (Plourde & Champagne) use F16 but are 8 kHz NB, and I did not obtain their tables.
- Per-noise PESQ from Hu & Loizou 2008 ("Evaluation of objective quality measures", IEEE TASL 16(1), DOI 10.1109/TASL.2007.911054) was not retrieved. From memory, PESQ correlates ρ≈0.89 with overall quality there (**unverified**).
- Not retrieved: DNS-challenge noisy and baseline PESQ-WB, the MetricGAN+ figure (≈3.15 from memory, **unverified**), and any classic results on water, sirens, bells or HF-radio noise. I found no published per-type numbers for those noise classes.

## 2. How P.862 / P.862.2 computes the score, and which artefacts it penalizes

### Takeaway
The Bark-domain comparison mostly ignores slow changes in gain and fixed, file-wide spectral tilt. It also masks per-band loudness errors of roughly ±4 dB (power) during speech. It does **not** forgive added energy where the reference is quiet: residual noise in pauses and between harmonics, musical-noise tones and bursts. That energy counts in both the symmetric and the asymmetric disturbance, frames with a quiet reference are weighted slightly more, and an L6 over 320 ms windows makes short bad stretches dominate. Content below ~100 Hz is strongly de-emphasized by the WB input filter. A floored, smooth, spectrally stable residual beats deeper but fluctuating suppression. Within a speech frame, removing a moderate amount of speech energy costs less than leaving the same amount of noise.

### Cited Findings (from the ITU reference C code as packaged in ludlows/PESQ: [repo](https://github.com/ludlows/PESQ), files `pesq/pesqmain.h`, `pesq/pesqmod.c`, `pesq/pesq.h`)

**Pipeline and constants:**
- **Level alignment:** each signal (reference and degraded separately) is scaled to `TARGET_AVG_POWER = 1E7`. The power is measured after `align_filter_dB`, a pass band of **350-3250 Hz** (−500 dB outside), over the **whole file, pauses included**. The same align filter is used in WB mode. — `fix_power_level`, pesqmain.h
- **WB input filter (P.862.2, 16 kHz):** one biquad, b=[2.740826, −5.4816519, 2.740826], a=[1, −1.9444777, 0.94597794], applied in place of the NB IRS filter. Its response, computed from those coefficients: 9.0 dB in the passband (300 Hz-7 kHz); 6.0 dB at 100 Hz (−3 dB relative), 3.6 dB at 80 Hz, −3.3 dB at 50 Hz (−12 dB relative), −19 dB at 20 Hz (−28 dB relative). In effect a 2nd-order high-pass at ~100 Hz. A DC block is also applied. — pesqmain.h, pesqmod.c `input_filter`
- **Corrected WB filter:** P.862.2 Corrigendum 2 (03/2018) says the original WB filter coefficients were wrong. They caused a systematic under-prediction of about 0.8 MOS on average. With and without C2 on the same data: RMSE 0.56, max difference 1.30. The ITU reference C code and ludlows `pesq` do **not** include C2; audiolabs `pesqc2` is the only open implementation that does. ludlows matches the ITU reference to RMSE 0.03. P.862.x was withdrawn on 5 Jan 2024 in favour of P.863. — [Navigating PESQ, arXiv:2505.19760](https://arxiv.org/html/2505.19760v2); [ITU-T P.862.2 page](https://www.itu.int/ITU-T/recommendations/rec.aspx?rec=9275)
- **Frames:** STFT of 512 samples at 16 kHz (32 ms), 50% overlap, Hann window. Hz bins are summed into 49 Bark bands (WB), scaled by `Sp_16k = 6.910853e-6`. — pesq.h, pesqmod.c `freq_warping`
- **Silent frames:** a frame is marked silent when the reference's audible power (bands above 100× the hearing threshold) is < 1E7. The flag is used only when averaging spectra for frequency-response compensation. — pesqmod.c
- **Frequency-response compensation:** per Bark band, the **reference** is multiplied by x = (avg_deg + 1000)/(avg_ref + 1000). x is clipped to [0.01, 100], i.e. ±20 dB, and the averages use only non-silent frames and bins above 100× threshold. A fixed, file-wide spectral tilt or EQ of the output is largely compensated; spectral changes that vary over time are not. — `freq_resp_compensation`
- **Per-frame gain compensation:** scale = (P_ref,audible + 5E3)/(P_deg,audible + 5E3), smoothed as 0.2·previous + 0.8·current and clipped to [3E-4, 5]. The degraded frame is multiplied by it. Broadband attenuation of a frame by up to 5× in power (~7 dB) is therefore largely undone before comparison. — pesqmod.c
- **Loudness:** modified Zwicker law with exponent 0.23 (raised slightly below 4 Bark), `Sl_16k = 0.1866`. — `intensity_warping_of`
- **Symmetric disturbance:** d = L_deg − L_ref per band, minus a dead zone m = 0.25·min(L_deg, L_ref) (set to 0 when |d| ≤ m). Frame disturbance D = pseudo-L2 over bands, weighted by Bark width (`D_POW_F = 2`). — pesqmod.c
- **Asymmetric disturbance:** the band disturbance is multiplied by h = ((P_deg + 50)/(P_ref + 50))^1.2, with h < 3 set to 0 and h capped at 12. Aggregation is pseudo-L1 over bands (`A_POW_F = 1`). Only bands where the degraded power density is ≥ ~2.5× the reference (+4 dB) add to A; **removed energy never adds to A**. — `multiply_with_asymmetry_factor`
- **Quiet-frame weighting:** both disturbances are divided by h = ((P_ref,frame + 1E5)/1E7)^0.04, then capped at 45 per frame. — pesqmod.c
- **Bad intervals:** frames with D > 30 (5 or more in a row) trigger re-alignment of the interval, and the minimum disturbance is kept. — `THRESHOLD_BAD_FRAMES`
- **Time aggregation:** L6 over 20-frame (320 ms) "syllables" with 50% hop (`D_POW_S = A_POW_S = 6`), then L2 over time (`D_POW_T = A_POW_T = 2`). The extra time weighting only applies to files longer than 1000 frames (~16 s), so not to 3-second clips.
- **Raw score:** 4.5 − 0.1·D_ind − 0.0309·A_ind.
- **WB mapping:** MOS-LQO = 0.999 + 4/(1 + exp(−1.3669·raw + 3.8224)), which spans 1.043 to 4.644. The NB P.862.1 mapping uses −1.4945/4.6607. The WB wrapper sets the raw score to −1 and returns only MOS-LQO. — pesqmain.h
- **Rix et al. 2001** (ICASSP, DOI 10.1109/ICASSP.2001.941023) is the original PESQ paper. A secondary patent description agrees on the asymmetry factor (power 1.2, < 3 → 0, > 12 clipped) and the disturbance cap. — [ResearchGate entry](https://www.researchgate.net/publication/3908525_Perceptual_Evaluation_of_Speech_Quality_PESQ_A_New_Method_for_Speech_Quality_Assessment_of_Telephone_Networks_and_Codecs); [US patent 7,313,517](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7313517)

**Derived numbers (my arithmetic from the constants above):**
- **Mapping slope:**

  | MOS-LQO | Raw score | dMOS/draw |
  |---|---|---|
  | 1.47 (our noisy) | 1.32 | 0.57 |
  | 1.54 (water) | 1.44 | 0.64 |
  | 1.60 | 1.53 | 0.70 |
  | 1.70 | 1.66 | 0.79 |
  | 1.90 | 1.89 | 0.95 |
  | 1.954 (ours) | 1.95 | 0.99 |
  | 2.5 | 2.42 | 1.28 |

  Moving water from 1.54 to 1.90 needs +0.45 raw, i.e. D_ind reduced by 4.5, or A_ind reduced by ~15, or a mix. Because the slope is flatter at low MOS, **the same raw improvement buys ~35% less MOS on the weakest types than on the average file.**
- **Dead zone:** with L_deg = k·L_ref, the disturbance is zero for 0.8 ≤ k ≤ 1.25. With loudness ∝ power^0.23, that corresponds to per-band power errors of roughly **−4.2 dB to +4.2 dB** (high-level approximation), which cost nothing during speech. In pauses (L_ref ≈ 0) the dead zone collapses, so any audible residual counts in full.
- **Asymmetry onset:** a power ratio of 3^(1/1.2) ≈ 2.5, i.e. about +4 dB above the reference in a band, after the +50 offset.
- **Quiet-frame weight:** frames with a near-silent reference get divisor 0.01^0.04 = 0.83, a ×1.20 weight. Frames with reference power 1E7 get ×1.0, and very loud frames (1E9) get ×0.83. The same disturbance therefore counts ~1.45× more in a pause than in a loud vowel. **PESQ does not discount silence; it slightly emphasizes it.**

**Other evidence on artefacts:**
- Treating speech distortion, residual-noise level and residual-noise naturalness as separate loss components raised PESQ by ~0.2 on unseen noise types (DL context). This supports residual-noise naturalness as a separate PESQ lever. — [Components loss, arXiv:1908.05087](https://ar5iv.labs.arxiv.org/html/1908.05087)
- Shaping the residual noise toward a fixed comfort-noise spectrum was proposed for listener comfort; no PESQ was reported. — [Shin et al., Interspeech 2006](https://www.isca-archive.org/interspeech_2006/shin06_interspeech.pdf)

### Inferences (levers PESQ-WB should reward; confirm each by experiment)
1. **Residual in pauses, between harmonics and in high bands is the main cost.** It feeds D with no dead zone, adds to A with up to 12× amplification, gets ×1.2 frame weight, and the L6 over 320 ms lets short bursts dominate. Candidate levers:
   - lower, but smooth, gains in speech-absent frames and bins;
   - suppressing musical noise (cepstral or temporal gain smoothing, minimum-statistics-style floors);
   - holding the floor **constant over time** so the residual stays stationary.
2. **Moderate over-suppression inside speech frames is cheap.** Per-band attenuation within about −4 dB of the clean level is invisible. Broadband per-frame attenuation up to ~7 dB is undone by the gain compensation. Removed energy never feeds A. A more aggressive gain on noise-dominated bins during speech should therefore usually raise PESQ, even at some loss in SIG-type quality. This matches the WB pattern of Wiener > SEGAN on PESQ while SEGAN wins CSIG/CBAK.
3. **Static EQ or bandwidth choices barely matter, as long as they are file-wide.** The reference is EQ-compensated by ±20 dB per band. Two cases matter:
   - Cutting below ~80-100 Hz is nearly free, because the WB pre-filter is already −12 dB (relative) at 50 Hz. Aggressive high-pass removal of cockpit, engine, wind and traffic rumble below ~100-120 Hz costs little.
   - Low-frequency noise left in place is also heavily discounted, so effort spent there gains little.
4. **Overall output level is irrelevant**, apart from clipping and int16 quantization. Each file is normalized on its 350-3250 Hz power. Strong residual noise in 350-3250 Hz makes that normalization scale the speech down, and the per-frame scale (≤5× power) then has to recover it.
5. **Comfort noise:** adding noise where the reference is silent always adds disturbance (no dead zone, asymmetric weight). Comfort noise can only help if it replaces something worse, such as musical tones by a smooth floor of lower peak Bark loudness. Added energy never helps on its own.
6. **Mapping curvature:** the mean of per-file MOS-LQO is convex-ish below ~3. A file at raw 1.4 gains less from +0.1 raw than a file at raw 2.4. For the ranking, improving mid-range files can be worth more than the weakest ones, unless the gains on weak files are large.

### Gaps
- The challenge scorer's PESQ implementation (ludlows `pesq` without C2 vs `pesqc2`) is not confirmed. C2 changes scores by up to 1.3 and would change the frequency weighting.
- I did not get the P.862.2 text itself or the corrected C2 filter coefficients. The code-level findings come from the ludlows copy of the ITU reference code.
- I found no published controlled study varying gain floor or comfort-noise level against PESQ-WB, and no published non-ML "PESQ-optimized" parameter-tuning study with numbers. The search returned only DL work (e.g. a PESQ-aware SDR+PESQ loss, [arXiv:1901.09146](https://arxiv.org/pdf/1901.09146), not read).
- The exact typical magnitude of `total_power_ref` per frame after level normalization was not computed. The ×1.20 / ×0.83 bounds are the function's limits, not measured values for our clips.
- P.862 scope notes on validity for noise-suppression systems were not checked.

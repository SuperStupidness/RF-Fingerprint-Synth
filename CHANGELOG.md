# Changelog

Newest first. Where the default output changes, the listed flag reproduces the previous output bit for bit.

## 2026-11-12

Default output unchanged.

### Added
- `--pa-quintic` now covers 89_915 (`data/pa_quintic.json`, 24 new entries). Same model and medians as at 89_433 (July runs 21-100, run-averaged aligned burst, joint cubic + quintic fit), fitted on the raw captures. The 915 quintic has the opposite sign to 433's: fleet `b5` -0.025+0.005j (433: +0.012+0.004j), radio sd 0.0031 / 0.0013, split-half r 0.997 / 0.987. It lowers the fit residual from 9.2 to 6.4 times the noise of the run average, and the joint fit moves the cubic by +0.056 (`|b|` about halves).
- On generated runs (as for 2026-11-11: 24 radios, the real run-22 payload, against real run 22), the 89_915 regrowth at 1.3-1.5 MHz goes from 0.91 dB above real to 0.27 dB above, and the middle-minus-ends excess from 0.68 dB to 0.16 dB. The cubic read barely moves (0.0023 to 0.0020 above real).
- Each radio's `b5` carries from July to the later capture session (real part r 0.94) and the 40 MS/s session (r 0.88).

## 2026-11-11

**Default output changes: the shipped data are refitted on raw captures, and the signal goes through the null-tail receive filter.** Previous output: the previous `data/` (repository history), with `SG_DATA_DIR` pointing at it. The code alone changes nothing: with the previous `data/`, output is bit for bit the same.

### Changed
- The BB60 filter's passband rise (+0.24 / +0.42 / +0.71 dB at 375 / 500 / 675 kHz) is the order-10 elliptic's own 1 dB equal ripple, not the receiver's. The real null-tail noise is flat within about 0.25 dB to 1.6 MHz. The 2026-10-04 refit divided that rise out of the captures and put it back in the generator, which was consistent but fitted the taps to a passband the receiver does not have. Its flat-passband version (`RX_FIR_FLAT`) keeps the elliptic's ripple beyond 0.9 MHz: -0.9 dB at 1.3-1.5 MHz, where the PA's regrowth is, and the real regrowth shows no such dip.
- **Shipped data refitted** (`isi_taps.json`, `srrc_ripple_per_config.json`, `pn_curves.json`, `srrc_preamble_transient.json`, `pa_gain_mod.json`). Same radios, sessions and runs as 2026-10-04, fitted on the raw captures with the null-tail filter (`data/bb60_rx_fir_tail_5msps.npy`) at the end of the fits' forward model. The ripple file records it (`"_fit_rx": "tail"`), and the generator then puts signal and noise through that filter. `rx_spur.json` and `lo_leakage.json` refit to the same values.
- Held out (fit July run 21, score run 22, 24 radios, linear response + cubic + ripple, error relative to the noise floor), new against previous: 3.49 / 8.83 / 7.10 against 3.72 / 10.42 / 7.66 at 89_433 / 89_915 / 89_2400, better for 24 of 24 radios at every band. On the later capture session, with the July fits: 3.65 / 8.84 / 7.00 against 3.98 / 10.62 / 7.77, 24 of 24.
- Generated against real (4 radios, July runs 11-30, per-symbol regression on the neighbour symbols): the ISI at lags -1 / +1 matches real within 0.15-0.23 % (previous 0.14-0.29 %), so the 2026-10-04 double count does not come back. The deterministic amplitude scatter sits +0.05 / -0.43 / -0.06 % from real at 433 / 915 / 2400 MHz (previous -0.11 / -0.55 / -0.13 %).
- The fitted PA cubic is 5 % larger at 89_433 (median `|b|` 0.192, was 0.183) and at 89_915 (0.116, was 0.110). On generated runs (24 radios, per-radio fits, the real run-22 payload, burst-averaged and read with the burst-feature fit against real run 22), the 89_433 cubic reads 0.0020 below real (scale 1.011; previous 0.0044, 1.024), and 0.0027 below with `--pa-quintic --pa-mod-shaped --leak-cal` (scale 1.014; previous 0.0053, 1.028). So `--pa-b-scale 1.025` (build_burst_dataset.py), derived on the previous data, is now about 1.014 for that recipe. The regrowth at 1.3-1.5 MHz against its neighbours moves from 0.92 dB too low to 0.14 dB too low.
- At 89_915 the cubic now reads 0.0023 above real (previous 0.0012 above), and the regrowth at 1.3-1.5 MHz sits 0.7 dB above real (previous 0.1 dB below). The cubic alone puts too much regrowth there; the previous filter's dip hid it. In the held-out fit a quintic term at 89_915 lowers the error from 8.6 to 6.7 with either filter; `--pa-quintic` covers 89_915 from 2026-11-12.
- At 89_433 the PA modulation strength per unit `|b|` (`per_b` in `data/pa_gain_mod.json`) is rescaled to the new cubic (x0.954), so the generated gain step stays at the measured 4.91 %.

### Not refitted
- The opt-in files keep their 2026-10-04 values, calibrated with the previous data: `pa_quintic.json`, `pa_77.json`, `pn_far.json`, `leak_tail_cal.json`, `leak_phase.json`. So do `data/fitted_blocks_30BF779_89_433.npz` and the README result figures.
- `--rx-tail-fir` now changes nothing in effect: the shipped data put the noise through the null-tail filter already.

## 2026-11-10

**Default output unchanged.**

### Fixed
- `pyfftw` is imported only by the `'fft'` method of `add_symbol_clock_phase`, so the generator runs with `numpy` and `scipy` alone (the import was at module level, so `import synth_dataset` failed without it).
- A fast clock no longer overruns the capture: a last burst shifted past the end is cut to what fits (it raised a ValueError, e.g. 30BF795 77_433 at 1800 bursts). Output that ran before is unchanged.
- An opt-in whose data file is missing now stops with a message naming the file (`--pa-77`, `--pa-quintic`, `--pn-far`, `--leak-cal`, `--leak-phase`, as `--rx-tail-fir` already did). Before, some crashed and some did nothing. A config with no entry in the file still prints a note and runs without the option.
- The 2026-10-03 and 2026-10-04 entries: the carrier offset change (drift-widened spread, no memory) belongs to 2026-10-04, and no flag restores the previous draw.
- Notes in `data/srrc_preamble_transient.json` and `data/pa_gain_mod.json`, and the PA docstring in `PA_modelling_with_GMP`, updated to the current behaviour.

## 2026-11-09

**Default output unchanged.**

### Added
- `--leak-phase` (433 and 2400 MHz): the TX leakage angle relative to the signal is drawn per run from a Gaussian around each radio's measured value, in place of uniform (`data/leak_phase.json`). The angle is measured on the null tail of every burst after removing the burst's CFO and aligning it onto its transmitted burst (delay and complex gain), then taken at the run's first burst with the fleet rotation rate (the tone sits -0.54 / -1.19 Hz from the carrier). On real captures it is a fixed value per radio: July runs 21-100 against the later session give circular r 0.83, 0.68, 0.83, 0.42 at 89_433, 89_2400, 77_433, 77_2400, with run-to-run spread 6-17 deg and 20-43 deg between radios. The generator turns the angle by a constant 3-10 deg per config, the same for every radio to within 0.6 deg, measured on twins built with the angle at 0; the centres have that removed. Twins built with the file match the July angles within 2 deg (r 0.99-1.00), the later session as well as July does, and the real run-to-run spread within 1 deg. The receiver DC keeps its uniform phase: it is added after the channel and sits 15-23 dB below the leakage. 915 MHz has no measured angles yet and stays uniform. The angle is drawn from the run's one uniform draw (inverse normal CDF, variation kind `gauss_u`), so every other draw of the run is the same as with the flag off; it is stored in [0, 2pi).
- Variation kind `gauss_u`: a Gaussian taken from one uniform draw, with an optional `wrap` for angles.

## 2026-11-07

**Default output unchanged.** Four opt-in options that close the per-radio gaps between the generated radios and the real July captures, measured with the same burst features on both (synthetic session 0 against July runs 21-100).

### Added
- `--pa-quintic` (89_433): each radio's measured quintic, u + b u|u|^2 + b5 u|u|^4, with the cubic shifted by the joint fit (`data/pa_quintic.json`). The fit residual drops from 1.25 to 1.04 times the noise, and the per-radio quintic carries to later sessions. At gain 77 and at 2400 MHz the quintic is zero.
- `--pa-mod-shaped` (89_433): `--pa-mod-full` with its broadband part drawn with the measured spectrum, scaled with the signal envelope, in place of the white pattern (`broadband_shape` in `data/pa_gain_mod.json`). On real captures 96 % of the burst-to-burst residual is one pattern per run swinging with the modulation. Beyond its cubic part it peaks at the band edges (+-0.7 MHz), falls off by +-1.8 MHz, scales with the envelope and with the radio's `|b|` (r 0.94). Its rms is 0.254 x `|b|` on the data. With `--pa-quintic`, the regrowth gap drops from -1.15 dB to -0.12 dB and the amplitude scatter gap from -2.3 % to -0.1 % (real 4.3 %).
- `--pn-far` (89_2400): phase noise above the curve's 500 kHz end. The curve is drawn at the symbol rate, so the generator had none there. It is a flat level over 0.5-1.5 MHz, drawn per burst at the sample rate, per radio with `--per-radio-pn` (`data/pn_far.json`). The levels are sized from the real burst-to-burst phase residual at 0.75-1.6 MHz: -101 dB for 30BF779, 30BF795 and 30BF7BE, about -111 dB for the rest. With `--per-radio-pn --pn-far`, the twins keep the real radios' regrowth order (r 1.00, was 0.37 with the fleet curve and 0.85 with `--per-radio-pn` alone), within 0.05 dB.
- `--leak-cal`: the leakage is injected so the null-tail tone reads as on real captures (`data/leak_tail_cal.json`). On real runs the tail tone is the leakage table's level times a small gain, plus a fixed coherent part near -72 dB. The tone gap goes from -0.29 to +0.04 dB at 89_433 and from -0.69 to +0.07 dB at 89_2400.
- `--pa-77` (gain 77): each radio's small measured cubic, in place of the gate's 0 (`data/pa_77.json`). On real July captures the burst-feature cubic at gain 77 differs per radio (sd 0.0008 / 0.0003 at 433 MHz, 0.0007 / 0.0005 at 2400 MHz, real / imaginary) and carries to later sessions. With b = 0 the generated radios had none of that, and the fleet's imaginary part was 7-11 radio sd off. With `--pa-77` the radios keep the real order (r 0.98 / 0.99 real part, 0.84 / 0.89 imaginary). `--leak-cal` and `--pn-far` (77_2400, each radio's 89_2400 level) also cover gain 77.
- `--rx-tail-fir`: the receiver noise is filtered to the real null-tail noise spectrum (`data/bb60_rx_fir_tail_5msps.npy`); the signal keeps its filter. The real null tails are flat within 0.3 dB to 1.7 MHz, then fall to -1.7 dB at 1.80 MHz, -8.4 dB at 1.90 MHz, -24.8 dB at 2.00 MHz and -63 dB at 2.10 MHz, the same at all four gain-89 and gain-77 configs. Through `RX_FIR` the generated noise sat 0.9 dB high at 0.8-1.0 MHz and cut off about 0.15 MHz late. Putting the signal through the tail-shaped filter too would move the 89_433 cubic reading by +0.008: the linear fits were made with `RX_FIR`'s passband in the signal path. So the generated tails match real, and the burst features move by under 0.1 dB (`data/pn_far.json` refitted, levels within 1 dB).
- At 89_433 with these options, every radio's cubic still reads 0.0056 below real (about 1 radio sd). `--pa-b-scale 1.025` (build_burst_dataset.py) removes that, and the regrowth then reads 0.21 dB above real. The cubic offset matters more. Without the scale, synthetic sessions added to the real July enrolment cost 0.09 on the later session. With it the cost is 0.005, and an unshifted synthetic session scores the same as real July (-0.006 / +0.006 on later / HR). The 433 recipe is therefore `--pa-quintic --pa-mod-shaped --leak-cal` with `--pa-b-scale 1.025`.

## 2026-10-26

**Default output changes at 89_2400 (the gain-89 PA modulation) and at 89_433 (its strength per radio).** Previous output: `--no-pa-mod-2400 --fleet-pa-mod-size`. The other configs are unchanged.

### Changed
- The gain-89 PA modulation now also runs at 2400 MHz. Per-burst fits on all 24 radios (July runs 21-25) show the PA cubic swinging at -4.77 Hz on every capture: by 0.0046 on a cubic of about 0.013. The gain step swings 0.22 %, locked to the cubic. It was listed as absent because only the gain step was tested, and that is below the 0.8 % detection threshold. Entry `89_2400` in `data/pa_gain_mod.json`; its depth (x0.97) is set so the same estimator measures the same cubic swing on generator output as on real captures.

- At 89_433 the modulation's strength is per radio: the gain step (and, with `--pa-mod-full`, the broadband levels) is a constant times the radio's own `|b|` (`per_b` in `data/pa_gain_mod.json`). On real captures the strength is proportional to `|b|` across the 24 radios (gain step correlation 0.92), the radios differ by about 4 %, and it identifies a radio in a later capture session. With CFO, tone and the PA cubic, it raises July-to-later identification from about 46 % to about 64 % (`generalisation_work/feature_carry.py`). The constants are the fleet values divided by the fleet's median `|b|`, so the generator needs only each radio's own `b`. Generated radios now track the real radios' modulation strength (correlation 0.91, previously 0.48). At 915 and 2400 MHz the strength is not tied to `|b|` (R² 0.12 and 0.00) and stays the fleet's.

### Added
- `--no-pa-mod-2400`, `--fleet-pa-mod-size`.
- `--pa-mod-full` (opt-in; the default output is unchanged). On real captures only about 25 % of the gain-89 modulation swing has the cubic's shape (40 % at 915 MHz). Two parts are added for the rest, both rotating with the modulation. The first is an in-band-only cubic swing: the measured swing direction at its own depth (x0.74 at 433 MHz, x0.64 at 915 MHz), filtered to the signal band. The second is a broadband part: the burst times a white pattern drawn once per run (`inband` and `broadband` in `data/pa_gain_mod.json`). At 89_433 the windowed magnitude histogram then moves over the run like real (sd 0.60-0.81 % against real 0.64-0.77 %; default 0.33-0.50 %). The regrowth swing is 2.27 dB against real 2.17 dB (default 2.16 dB), and the whole-run magnitude width is 5.72 % against real 5.87 % (default 5.54 %). At 89_2400 the effect is too small to calibrate the in-band part, so it is 0 there.
- `--pa-mod-full` also adds the PA modulation at gain 77 (opt-in entries `77_433`, `77_915`, `77_2400` in `data/pa_gain_mod.json`). Per-burst fits on all 24 radios show it at every gain-77 config, at the same rate as gain 89 in that band (-2.15, -2.39, -4.77 Hz): a gain step of 0.11-0.19 %, a cubic-shaped swing of 0.0018-0.0032 and a broadband part. It was listed as absent because only the gain step was tested, against a 0.8 % threshold. The cubic swing depth (x0.95-0.98) is set by the same round trip as at 89_2400. The per-burst cubic and gain step then swing as on real captures (30BF7B6, 77_2400: real part of the cubic sd 0.0022 against real 0.0020, previously 0.0003).

## 2026-10-12

**Default output changes: the gain-89 PA modulation depth, the burst transient level and the phase-noise curve.** Previous output: `--old-pa-mod-depth --per-radio-transient --per-radio-pn`.

### Changed
- The gain-89 PA modulation swing has a measured depth: x0.784 at 433 MHz, x1.099 at 915 MHz (`depth_scale` in `data/pa_gain_mod.json`). The regrowth of each burst (0.75-1.6 MHz) now swings over the modulation cycle as much as real: 2.2 dB amplitude at 433 MHz, 2.0 dB at 915 MHz. Measured on July runs 21-25; on runs 26-30 the model is within 4 % of real. Only about 45 % of the real swing is cubic-shaped; the rest is not modelled.
- In fingerprint-only mode the burst-transient level is drawn every run from a Gaussian at the fleet's mean and spread (0.277 +- 0.013 deg at 89_433, 1.95 +- 0.12 deg at 89_2400). A radio's level does not carry over from one capture session to the next, so it is no fingerprint. Training on synthetic data with the level fixed per radio and with it set to the fleet value scored the same on real captures (+0.01 at 89_2400).
- In fingerprint-only mode every radio uses the fleet's median phase-noise curve for its config; the radio's own curve is kept in the profile as `pn_curve_fitted`. Below about 20 kHz the radios' in-burst phase is alike, and training with per-radio curves and with the fleet curve scored the same on real captures.
- Per-radio parameters drop from 30 to 9 per radio and config.
- The README result figures, the fitted-blocks figure and `data/fitted_blocks_30BF779_89_433.npz` rebuilt at the new depth. Full chain: 97 % of the real amplitude spread and 94 % of the phase spread (was 96 % and 95 %).
- Notebook and README prose shortened.

### Added
- `--old-pa-mod-depth`, `--per-radio-transient`, `--per-radio-pn`.
- README: the model of each block, in the order the generator applies them.

## 2026-10-04

**Default output changes: the burst transient, the ISI, the receive filter, the gain-89 PA modulation phase and the carrier offset draw.** Previous output: `--full-transient --raw-taps --bb60-passband --random-pa-mod-phase --old-pa-mod-swing` (with the previous `data/`), except the carrier offset (`ref_ppm`), which no flag restores.

### Changed
- The carrier offset's run-to-run spread is the measured spread combined with the reference drift over a capture session (fleet 90th percentile), and runs are drawn independently. Previously it was three times the measured spread with its AR(1) memory (30BF779, 89_433: sd 0.0028 ppm, memory 0.56; now sd 0.0486 ppm, no memory).
- The burst transient is one fleet shape per config scaled by a per-radio level, `transient_level_deg` (its rms phase swing over the data). It replaces each radio's six complex-cubic coefficients, which are kept in the profile as `settling_fitted`.
- The ISI (the post-PA linear response) is one fleet response per config, slid in frequency by a per-radio `isi_shift_khz`. It replaces each radio's two complex taps, which are kept as `isi_taps_fitted`. In fingerprint mode the shift is drawn per run from a Gaussian at the fleet spread, instead of picking one of the fleet's tap sets.
- The BB60 receive filter's passband is flattened when the data folder's fits already contain it (the fitted taps absorbed its +0.4 dB rise at 500 kHz, so it was counted twice). The measured filter is used when the fits were made with the passband divided out (`_bb60_equalised` in the ripple file).
- **Shipped data refitted.** `data/` now holds all 24 radios, each from its first capture session only (fits and per-run measurements from the same session), fitted with the BB60 passband divided out of the captures, so the generator uses the measured receive filter. Not reproducible by a flag: the previous `data/` is in the repository history.
- The gain-89 PA modulation starts each run at the measured phase (+33 deg at 433 MHz, -137 deg at 915 MHz, sd 27-29 deg; `phase_rad`, `phase_sd_rad` in `data/pa_gain_mod.json`), instead of a uniform random phase: on real captures it starts with the transmission. Drawn per run as the variation-spec entry `pa_mod_phase_rad`.
- The gain-89 PA modulation also swings the ISI taps (by about 14 % of the cubic's swing, in phase with it), and the cubic swing has its measured direction (-7 deg from the gain step). Measured on all 24 training radios (`tap_swing` in `data/pa_gain_mod.json`). Within a run the per-symbol spread now follows real captures through the modulation cycle; averaged over a run nothing changes.
- `data/fitted_blocks_30BF779_89_433.npz` and the README result figures rebuilt from the new data.
- `synth_dataset.py` comments shortened (history moved to this file); no code change.

### Added
- `--full-transient`, `--raw-taps`, `--bb60-passband`, `--random-pa-mod-phase`, `--old-pa-mod-swing`.
- `transient_level_deg` and `isi_shift_khz` as variation-spec knobs.
- `synth_run(..., first_burst=j0)`: generate bursts from j0 bursts into a run, so the time-dependent parts (the gain-89 PA modulation phase, the CFO and leakage phase) match that position. Default 0, unchanged output.
- `gauss` variations take an optional absolute centre `mu`.

### Fixed
- Per-symbol ISI was about 20% too small, and the gain-89, 2400 MHz amplitude distribution had lost its two peaks: the receive-filter double counting above.
- `analysis_scripts/fit_pn_curve.py` combines runs by median. One broken run measurement (symbol timing near its wrap) had set 30BF779/89_2400's curve about 3x too high in variance.
- The CFO drift margin counted only 22 of 24 radios (two sessions carry the wrong `tx_serial`); it now reads the radio from the session key (0.050 -> 0.047 ppm).
- Bundled library: `_sinc_interp` works in chunks, about 1.8x faster, bit-identical output.
- `requirements.txt` now lists `pyfftw`, which `cel_signal_gen_lib/impairments/hardware.py` imports. A clean environment could not import the generator without it.

## 2026-10-03

**Default output changes.** Previous output: `--per-radio-nuisance --gate-pa-2400`.

### Changed
- Variation is now fingerprint-only. Carrier/clock offset, TX LO leakage, PA cubic and phase-noise level stay per radio. ISI taps, IQ imbalance and receiver DC are drawn from the whole fleet each run.
- SNR is drawn per run over a wider range, reaching 10 dB below the fleet's measured values.
- The carrier offset's run-to-run spread is three times the measured one, with its AR(1) memory between runs.
- The PA cubic is now applied at 89_2400.

### Added
- `--per-radio-nuisance`, `--gate-pa-2400`, `--snr-drop-db`.
- Variation kinds `quantile` (empirical distribution) and `pool` (one of a list of fitted vectors).
- `isi_taps_pool_index` in the ground truth.

## 2026-10-02

**No change to the default output.**

### Added
- `SG_DATA_DIR`: point the generator at an alternative data folder.

### Changed
- The precise CFO is used only when it covers every run of a session.
- Generator code tidied: one cached loader for the data files; the settling route is resolved once.
- Notebooks updated for the 2026-10-01 leakage change; `paper_figures` uses 30BF779 throughout.
- `fig_input_distributions.py` takes its values from the generator.

## 2026-10-01

**Default output changes: LO leakage and CFO centre.** Previous output: `--old-leakage`.

### Changed
- TX LO leakage level is fitted per session to a re-measurement (`data/lo_leakage.json`). The old values came from a search window that often missed the tone.
- The leakage tone sits at the CFO plus a small per-band offset.
- The CFO distribution uses the precise per-run CFO.

### Added
- `--old-leakage`.

## 2026-09-30

**Default output changes: PA cubic, ISI taps, and the gain-89 PA modulation.** Previous output: `--no-pa-clean --no-pa-mod`.

### Changed
- Clean PA refit (`pa_clean` block in `data/isi_taps.json`) is on by default for 124 profiles.
- Gain-89 PA modulation is on by default.

### Fixed
- The PA modulation's cubic part now acts on the data portion only and no longer double-counts the gain change.
- The Hammerstein guard no longer blocks profiles that use `ripple_fit` (e.g. 30BF795/89_2400).

### Added
- `--no-pa-clean`, `--no-pa-mod`.

## 2026-09-29

**No change to the default output.**

### Added
- `--pa-clean`: PA cubic and ISI taps refitted through the generator's own chain.
- `--pa-mod`: the gain-89 PA modulation (`data/pa_gain_mod.json`).

## 2026-09-28

**Default output changes: the preamble only.** Previous output: `--cubic-preamble`.

### Changed
- The burst transient over the preamble is now measured (`data/srrc_preamble_transient.json`) instead of extrapolated from the data-portion fit.

### Added
- `--cubic-preamble`.
- `analysis_scripts/measure_preamble_transient.py`.
- Bundled library: `add_pa_nonlinearity` gains `model='cubic'` and `model='rapp'`; `add_decimation_filter` gains `fir=`.

### Changed (bundled library)
- `add_sampling_clock_drift` uses a windowed-sinc resampler by default; `method='linear'` gives the old output. The generator does not call it.

## 2026-09-27

**Default output changes: phase noise.** Previous output: `--per-burst-pn`.

### Changed
- Phase noise is one jointly fitted curve per radio and config (`data/pn_curves.json`), drawn as one continuous process per run.

### Added
- `analysis_scripts/fit_pn_curve.py`.
- `--per-burst-pn`.

### Removed
- `data/pn_close_in_masks.json` and `analysis_scripts/calibrate_close_in.py`.

## 2026-09-26

**Default output changes: phase noise.**

### Changed
- In-burst phase noise refitted on captures with the receiver spur removed.

### Added
- `--rx-spur`: the BB60 receiver's phase spur (`data/rx_spur.json`), off by default.
- `--continuous-pn` (became the default on 2026-09-27).
- `rx_spur.py`: estimate, remove or add the receiver spur.
- `analysis_scripts/continuous_pn_roundtrip.py`.

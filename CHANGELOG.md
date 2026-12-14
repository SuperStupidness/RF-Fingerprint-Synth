# Changelog

Newest first. Where the default output changes, the listed flag reproduces the previous output bit for bit. Bit-for-bit comparisons need the same BLAS thread setting: `MKL_NUM_THREADS` / `OMP_NUM_THREADS` changes the last digit of `transient_level_deg` in the ground truth. The waveforms are unaffected. They also need the same vector level: with the same numpy and scipy, another BLAS, another CPU vector level (AVX2 against AVX-512) or `NPY_DISABLE_CPU_FEATURES` / `MKL_ENABLE_INSTRUCTIONS` change the last bits of the phase-noise level and the transient level, and through them the files. Two CPUs can also differ at the same numpy vector level.

## Reproducing earlier versions

These options still work but are left out of `-h` and the option tables in `docs/options.md`. Each gives the earlier behaviour of one block. The date is the version that changed the default; use the option to get the output from before that date.

| Option | Earlier behaviour | Default changed |
| :--- | :--- | :--- |
| `--per-burst-pn` | phase noise drawn independently per burst | 2026-09-27 |
| `--cubic-preamble` | the transient cubic extrapolated over the preamble | 2026-09-28 |
| `--no-pa-clean` | the PA cubic and taps from the joint least-squares fit | 2026-09-30 |
| `--old-leakage` | the log's leakage levels (read ±5 Hz around the x^4 CFO) and x^4 CFO | 2026-10-01 |
| `--gate-pa-2400` | 89_2400 cubic gated off | 2026-10-03 |
| `--old-pa-mod-swing` | gain-89 modulation: only the cubic swings, in phase with the gain step | 2026-10-04 |
| `--old-pa-mod-depth` | gain-89 modulation swing at the size of its cubic and tap projection | 2026-10-04 |
| `--random-pa-mod-phase` | gain-89 modulation start phase uniform per run | 2026-10-04 |
| `--bb60-passband` | the measured BB60 response for the signal, passband rise included | 2026-10-04 |
| `--raw-taps` | each radio's own two fitted ISI taps | 2026-10-04 |
| `--full-transient` | each radio's own complex transient cubic | 2026-10-04 |
| `--fleet-pa-mod-size` | 89_433 gain-89 modulation strength the fleet's, not per unit \|b\| | 2026-10-26 |
| `--no-pa-mod-2400` | no gain-89 modulation at 2400 MHz | 2026-10-26 |
| `--rx-tail-fir` | receiver noise alone through the null-tail filter; inert with the data shipped since 2026-11-11 | 2026-11-11 |
| `--zero-gap` | the samples between bursts left at exact zeros | 2026-11-16 |
| `--gain-step-mod` | 89_433 gain-89 modulation as the gain step with cubic and tap swings (`--pa-mod-full` and `--pa-mod-shaped` also give it) | 2026-11-17 |
| `--fleet-pn` | every radio on the fleet's median phase-noise curve, also the five radios with fast phase noise at 89_2400 | 2026-11-17 |
| `--pn-nyquist-half` | phase-noise draws of even length with their last frequency bin at half power | 2026-11-21 |
| `--iq-after-pa` | the IQ block after the band ripple, with the stored values as given | 2026-12-06 |
| `--leak-after-pa` | the leak added after the PA only, without the PA's cross terms | 2026-12-06 |
| `--old-pn-level` | 30ECB71's 89_433 phase-noise level with its failed run-60 fit in the mean, so every radio keeps its own level at 89_433 | 2026-12-06 (fifth update) |
| `--no-radio-folder` | the set written to `<out>/<config>/`, without the radio's folder | 2026-12-06 (ninth update) |
| `--old-match-captures` | with `--match-captures`: its list of 2026-11-17, without the transmitter-frame options | 2026-12-09 (second update) |
| `--no-match-captures` | the chain without the match set; Python `profile_from_log(..., match_captures=False)` | 2026-12-09 (third update) |
| `--radial-filler` | adds the unmodelled radial remainder; never the default | — |

The options add up: output from before an earlier date also needs every option dated after it, for example `--gain-step-mod --zero-gap` for the 2026-11-15 output at 89_433, and `--old-pn-level --iq-after-pa --leak-after-pa` for the output from before the fourth update of 2026-12-06. Runs made before the fourth update of 2026-12-06 with `--iq-at-modulator` or `--iq-before-pa` had the leak after the PA; add `--leak-after-pa` to reproduce them.

Renamed on 2026-11-15, old spelling still accepted: `--no-pa-mod` → `--no-gain89-mod`, `--pa-77` → `--pa-gain77`, `--leak-cal` → `--leak-tail-cal`. From 2026-11-17 `--iq-path-cubic` is accepted but does nothing at 89_433, where it is the default; elsewhere it prints that the block is not measured. From 2026-12-06 `--leak-before-pa` changes nothing on its own: the leak enters the PA by default. It still stops with `--leak-after-pa`, and where the PA is not the cubic.

`--no-rx-spur` gives the command line's output from before 2026-11-18, with no receiver spur unless `--rx-spur`; since the ninth update of 2026-12-06 `--help-advanced` and `docs/options.md` list it. From Python, `profile_from_log(..., rx_spur=False)` gives the output from before the eighth update of 2026-12-06 at 433 and 2400 MHz, where the receiver spur is now on by default. `generate(..., radio_folder=False)` gives the folder layout from before the ninth update, `<out>/<config>/`; it is also what `write_data=False` needs to replay a set written before then.

## 2026-12-14

The generator's output is unchanged. The default output of `examples/multi_session_bursts.py` changes; `--no-measured-image` restores it byte for byte.

- `examples/multi_session_bursts.py`, default changed: the IQ image has the size measured on the radios. `--no-measured-image` (Python `build(..., measured_image=False)`) gives the earlier output.
  - Before, the image was drawn from ±0.15 dB and ±1° for every radio and session, -43 to -45 dB by config, 14 to 19 dB above the measured radios' at the median. The 24 radios read about -65 dB at 89_433 (`data/iq_image_table.json`).
  - Now each radio has one image per config, drawn from the mean and covariance of the 24 radios over the four configs, the same in every session. Each run has its own angle, uniform, and the radios' median run spread.
  - Against the 24 radios' July captures the median level differs by +0.8, -0.6, -0.7 and -0.3 dB at 89_433, 89_915, 77_433 and 77_915.
  - The value is set at the modulator so that the table's fit reads it after the PA. `truth` holds `image_radio` and `image_run`; `iq_amp_db` and `iq_phase_deg` are then derived values.
  - The measured image turns within a capture at twice the leak's rate. Here it stands still within a run.
- `tests/test_measured_image.py` (new): the population against the table, the run draws in closed form, the IQ pair's inverse, the read through the PA at 16 angles in closed form, the image read back from the whole chain at the four configs, the draws left unchanged, pinned tiny sets and the command line. `test_stream_keys` covers the two new streams.
- `tests/multi_session_hashes.json`: new entries `default` (the new default at the four configs) and `measured_image`. The earlier entries are unchanged; `configs` and `capture_runs` are now compared with sets built with the opt-out.
- `tests/test_fast_run.py`: the noise test's limit counts the post-filter floor in the data window, which narrows it by 7 % at 2.0-2.2 MHz and 15 % at 2.2-2.5 MHz.

## 2026-12-12

The generator's output is unchanged, and so is the example's without the new option.

- `examples/multi_session_bursts.py --capture-runs` (Python `build(..., capture_runs=True)`): runs as the measured sets hold them.
  - Each run is a whole capture of 762 bursts from its first and keeps its bursts spread over it, as the measured sets do (`np.linspace(0, 761, bursts)` rounded down). Without the option a run's bursts are consecutive, so the leak turned about 3 deg over a 12-burst run, where a measured run turns about 195 deg.
  - The cut judges each start against its run's line of detected starts (`clock_line`): over a capture the sampling clock moves the starts by up to about 15 samples.
  - At 433 MHz each radio's leak start angle is drawn from the measured radios (`data/leak_phase.json`) with their median run spread; without the option it is uniform on the circle. The table has no 915 MHz entry.
  - The cut starts at the capture's slot 1, also when that slot is not detected. The provenance in `set.json` records the md5 of `fast_run.py`.
  - The capture is built by `fast_run.py` and cut with `starts_fast` (below). A run takes about 1 s on one core, about 0.6 s without the option.
- `fast_run.py` (new): `synth_run_fast`, the generator's chain for this example's configs built from a few run waveforms instead of burst by burst. The PA is memoryless and turns with its input's phase, so every burst of a run is the run's PA output times its phase-noise phasor; the gain-89 terms and the leak's PA cross terms are run waveforms with per-burst coefficients. A 764-burst run takes 0.38 to 0.50 s on one core, against 1.7 to 3.0 s for `synth_run`. The draws (`p`) and `tx` are `synth_run`'s; each burst's own phase noise acts before the filters, as in `synth_run`. `rx` differs by at most -78 dB of the burst without noise, on the four configs: the clock delay comes from a table of 17 delays (the largest part), the receiver spur acts after the receive filter, and the phase noise of the small terms (the tap swing, the data step, the leak's PA cross terms) acts after the filters. The noise is one stationary process with the receive filter's power response (its band powers equal `synth_run`'s), from its own stream (`"fast_noise": 10`, new in `synth_dataset._RNG_TAGS`). `check()` stops on any block outside this chain. The generator's output is unchanged.
- `examples/multi_session_bursts.py`: with `--capture-runs`, the burst detection on the whole capture uses `starts_fast`, the private extractor's rule with the correlation in complex64 by overlap-add and the carrier offset taken off the template; it finds the same starts on every capture tested.
- `tests/test_multi_session_bursts.py`: the kept bursts for every count, the clock line on closed-form starts, the angle law on 300 radios, the cut with a keep list, the leak's turn in closed form, `starts_fast` against the private extractor at the four configs, pinned tiny sets with the option (`capture_runs` in `tests/multi_session_hashes.json`) and the command line. The pins without the option are unchanged.
- `tests/test_fast_run.py`: `fast_run` against `synth_run` at the four configs: the draws and `tx` equal; without noise, phase noise and spur each burst within the delay table's bound (the delay family's interpolation error weighted by the burst's spectrum, plus 1 dB for that estimate's window); with phase noise and spur within that bound plus the spur's Minkowski bound; at 89_433, 10 dB more phase noise moves the median difference by at most 1 dB; the noise's band powers in the data and the null tails within 4 SE of `synth_run`'s (SE in closed form from the receive taps and the window), and the floor gated.

## 2026-12-11

The output is unchanged.

- The md5 tests (`tests/test_regression.py`, `test_multi_session_bursts.py::test_pins`, `test_rx_spur_default.py::test_rx_spur_false_restores`, `test_order_flags.py::test_leak_place_b0_is_default`) run only on the setup their md5 were stored for, and skip with the reason on any other. Before, they compared the numpy and scipy versions only, and on the same versions with numpy's AVX2 paths switched off or MKL held to SSE4.2, 52 of the 67 stored runs failed with nothing wrong. The setup is now the numpy and scipy versions, the BLAS each was built with, the SIMD paths numpy takes on the CPU and the BLAS kernel variables set in the environment (`tests/pin_setup.py`; the new fields in `tests/regression_hashes.json` and `tests/multi_session_hashes.json`). The stored md5 are unchanged. The kernel level the BLAS picks from the CPU by itself is not compared.
- `tests/test_pin_setup.py`: the three records name one setup; a record that differs in one part gives a reason naming that part; the SIMD paths and the BLAS variables are read at run time.

## 2026-12-09 (fifth update)

The output is unchanged.

- `synth_run` warns, once per run, when the leak and the receiver DC fill the null-tail SNR budget. `snr_db` is the whole null tail (noise, leak and DC); the noise gets what the leak and DC leave of it, floored at 1/1000 of the budget, and the warning says when the floor is taken. The measured radios' profiles do not reach it (24 radios, six configs, 20 runs each: none). A hand-built or drawn profile whose leak and SNR are set apart can. An `snr_db` of 100 dB or more asks for no noise, as the tests' noise-free runs do, and gives no warning. `examples/multi_session_bursts.py` sets `snr_db` from the noise and the leak it wants (`tail_snr_db`).
- `tests/test_noise_budget.py`: the floor's boundary in closed form at 89_433 and 77_915, the warning moves no draw, and the 24 measured radios' default profiles at all six configs give no warning.

## 2026-12-09 (fourth update)

The generator's output is unchanged.

- `examples/multi_session_bursts.py`, an example for multi-session training: synthetic radios over several capture sessions at one of 89_433, 89_915, 77_433 and 77_915.
  - Each radio's fingerprints are drawn once: the PA terms the chain has at the config, the leak level and the phase-noise level from a normal with the mean and covariance of the 24 measured radios, so every combination a reader can fit has the measured spread; the leak start angle uniform on the circle. Every other per-radio value is the fleet's.
  - A session adds a part shared by its radios and the radio's own part to the ISI shift, the noise level, receiver DC, burst transient and receiver spur. The noise level is the noise alone; the null tail holds the leak on top of it. The fingerprints move per session by sizes measured between two real sessions, the parts together in the fleet's between-radio shape; the docstring says where each size comes from.
  - The carrier offset is drawn per run, the same way for every radio.
  - One seed gives the same radios at every config. The leak level across the bands and the gain-89 cubic's real part across the bands keep the measured fleet's correlation.
  - Bursts are cut as the measured sets are. Defaults: 50 radios × 2 sessions × 150 runs × 150 bursts, about 118 GB and 8 core-hours per config. `--tiny` runs in seconds and `--dry-run` prints the sizes, the fleet's fingerprint statistics, the radios at risk of the IQ fallback and the free space. A stopped build continues when the same command is run again.
- `tests/test_multi_session_bursts.py` (slow) with `tests/multi_session_hashes.json`: pinned tiny sets at the four configs, the session and movement draws, the template, the first runs against a longer build, the burst cut, the stops, the worker count, a stopped build continued, the means and covariance of the draws against the measured fleet, the ties across configs, the noise against the drawn level, and the keys of every random stream (no two streams the same).

## 2026-12-09 (third update)

Default output changes at all six configs, from the command line and from Python: a plain run is the match set, at the user's call. `--no-match-captures` (Python `profile_from_log(..., match_captures=False)`) gives the output of the second update bit for bit; every stored regression case passes as stored with it.

### Changed

- **The default is the match set.** `MATCH_CAPTURES_BY_DEFAULT` is True, and `profile_from_log(match_captures=None)`, the default, takes it at call time, so the command line, `profile_from_log` and `generate` give the same captures for one radio, config and seed. The set per config is the second update's (below). Hand-built profiles are not touched.
- `--match-captures` is accepted and changes nothing. `--old-match-captures` works without it and stops with `--no-match-captures`.
- Scripts that built a stored result through `profile_from_log` or the command line before this update need `match_captures=False` or `--no-match-captures` to build it again. In this repository `analysis_scripts/continuous_pn_roundtrip.py` and `analysis_scripts/fig_input_distributions.py` pass it.
- `figures/signal_chain_flags.png` redrawn in the default (`analysis_scripts/fig_signal_chain.py`); README, `docs/options.md`, `docs/signal_chain.md`, `docs/training_sets.md` and `docs/transmitter_frame.md` describe the default; `getting_started.ipynb` rerun.

### Tests

- `tests/regression_hashes.json`: `--no-match-captures` in the common arguments; no stored hash changes.
- Tests that pin the plain chain pass `match_captures=False` or `--no-match-captures` at the call or its helper; nothing else in them changes.
- `tests/test_new_user.py`, one seed for two radios, now tested twice. On the plain chain (`match_captures=False`) the two radios share what they shared before: the carrier phase, sampling offset, leak angle, receiver-DC phase, IQ imbalance and SNR. In the default they share the carrier phase, sampling offset and SNR, and no longer the leak angle, which is the radio's own; at the lattice configs the image, the radio's own, replaces the IQ imbalance. The `--seed` help text, the README and `docs/options.md` say both halves, and the help test reads the new wording.
- `tests/test_cli_output.py`: the earlier-layout test's docstring says that Python and the command line now take the same default.
- `tests/test_match_captures.py`: the default equals the config's explicit list from Python and from the command line, and the opt-out equals the plain chain.

## 2026-12-09 (second update)

`--match-captures` takes the transmitter-frame options, at the user's call, so its output changes at all six configs. `--old-match-captures` with it gives the earlier output bit for bit. Without `--match-captures` nothing changes: every stored regression case passes as stored.

### Changed

- **`--match-captures`** (Python `match_captures=True`) adds `--no-rx-dc --hw-frame --leak-pn` at every config and `--leak-lattice --inburst-leak --hw-image --hw-swing` where the lattice runs (89_433, 89_915, 89_2400, 77_433, 77_915; not 77_2400). The lists: 89_433 `--pa-quintic` and the seven; 89_915 and 77_915 the seven; 89_2400 `--per-radio-pn --pn-far` and the seven; 77_433 `--pa-gain77` and the seven; 77_2400 `--pa-gain77 --per-radio-pn --pn-far --leak-tail-cal --leak-phase --no-rx-dc --hw-frame --leak-pn`. Where the lattice runs it sets each run's leak level and angle, so `--leak-tail-cal` and `--leak-phase` leave the list there (with the lattice they change nothing in the IQ or the ground truth; profile.json recorded them).
  - A listed option the run cannot take with the options given is left out, with the options that need it, and a second line names each with its reason, as `--pn-sample-rate` already drops `--pn-far`. The conditions are those of the options' own stops: `--old-leakage` (the lattice and `--hw-frame`), `--no-gain89-mod` at gain 89, `--pa-mod-full` or `--pa-mod-shaped` (the lattice, `--hw-swing`), `--static-swing` (`--hw-swing`), an IQ placement option (`--hw-image`), `--per-burst-pn` (`--leak-pn`), a radio missing from a table, a table missing from the data folder (an older `SG_DATA_DIR` folder, such as the held-out fit of 2026-12-06, has none of the four). Where the lattice is left out, `--leak-tail-cal` and `--leak-phase` stay in the list. An option given explicitly is never left out; it stops as before.
  - `MATCH_CAPTURES_BY_DEFAULT` (False here) is what a command-line run without the option takes, and the hidden `--no-match-captures` gives the plain chain whatever it says. Both leave the output as it was; the third update turns the default on.
  - Checked on 30BF7B6, two runs of three bursts, seeds 5 and 11, six configs: `--match-captures` gives the bytes of its explicit list (IQ, profile.json, ground_truth.json, SigMF meta apart from its time stamp); with `--old-match-captures` the bytes of 8b282b1's `--match-captures`; without it the bytes of 8b282b1. Ten conflict cases each equal their reduced explicit list.
  - The measured gaps under "Closest match to the real captures" in `docs/training_sets.md` were measured with the list of 2026-11-17.
- **Table pins read LF.** The md5 pins of `data/inburst_dc_table.json`, `iq_image_table.json`, `leak_lattice_table.json` and `swing_kap_table.json` in their tests, and the `reads` pins of `tests/regression_hashes.json` (`pn_curves_fs.json`, `static_swing.json`, `iq_phase.json`), hash the file with CRLF read as LF. Git stores LF; a Windows checkout holds CRLF, a clone without conversion LF, and the pins were of the CRLF bytes, so a clone without conversion failed them. New pins: 37389775, 41c40886, f3dcfef9, 31bc4dea; c11d1655, 7a98f350, 33256c95. The data files are unchanged.
- The `--hw-swing` solve's helpers take the burst's values as default arguments (ruff B023), and two unused imports are gone. The output is unchanged: with every option on, the six configs give 8b282b1's bytes.

### Tests

- `tests/test_match_captures.py`: each config's list against its explicit options and the list of 2026-11-17, the stop of `--old-match-captures` alone, six conflict cases, an explicit option that still stops, a data folder without the four tables, the command line's default, and one run's IQ.
- `tests/test_cli_output.py`: the expansion line at 89_433 is the new list; `--old-match-captures` is hidden.

## 2026-12-09

Five opt-ins, a model in the transmitter's frame, at the user's request. With the flags off nothing changes: every stored regression case passes as stored.

### Added

- **`--hw-frame`** (all configs; Python `hw_frame=True`): one clock for the terms fixed in the transmitter's I/Q frame. UHD tunes the B2x0's TX synthesiser by fractional-N (80 MHz reference, modulus 8388593, the fraction truncated up to UHD 4.9) and the FPGA shifts the samples by what the synthesiser misses, on its 32-bit frequency word at the 40 MHz tick, so the data sits on the requested frequency and the LO, with its leak, sits `f_d` below it (`uhd_tx_shift_hz`: +0.540167, +0.596046 and +1.192093 Hz at 433.92, 915 and 2450 MHz; the measured leak offsets are −0.540112, −0.596205 and −1.192507 Hz). With the flag the leak turns at −f_d and the gain-89 swing at −4 f_d, in place of the measured rates, and each run draws one capture delay τ in seconds from a new substream (tag 7). The swing starts at the fleet's measured start − 8π f_d τ, the same distribution as without the flag. With `--leak-lattice` the gain-77 clock is the table's median − 8π f_d τ, so at gain 77 it has the fleet's spread (28°, 31° and 61° at 433, 915 and 2400 MHz) in place of the table's run-to-run spread. τ's spread is the config's measured start spread over 8π f_d, 31–36 ms in every config. Ground truth gains `hw_tau_s`, and `pa_mod_phase_rad` holds the start used. Stops with `--old-leakage`. Not yet in the frame: the IQ image, which turns at −2 f_d on real captures and needs per-burst image values; the swing's term tied to the PA's own cubic; the leak under the burst apart from the tail's DC-correction state; a gain-77 swing.
- `tests/test_hw_frame.py`.
- **`--inburst-leak`** (with `--leak-lattice`; Python `inburst_leak=True`): the leak under the burst from its own table (`data/inburst_dc_table.json`, version 3, July, 24 radios, six configs; version 2's values with its model sentence corrected to the units below). On real captures the leak under the burst moves only 0.2–0.3 of the tail's converter step from run to run; the rest is a per-radio part. As the burst fit over the data portion reads it (the constant column over c0 times |c0|, in units of the data rms in the carrier's phase, as the lattice table holds the tail; six columns at gain 89, four at gain 77), the run's in-burst leak is `(K + slope z) e^(j a)` plus a per-run scatter: `K` per radio, the slope per config, `z` and `a` the run's `--leak-lattice` draw, the scatter drawn per axis at the table's `sd_excess` from a new substream (tag 8). The slope describes the runs and states no mechanism. The generator adds a DC over the whole burst (constant to the end of the data portion, raised-cosine edges of 40 samples at the burst's start and just after the data), turning with the leak, sized at the first burst so the turning part of the fit's constant reads the target: the constant less that of the same burst without the leak (its tone and the tone's PA cross terms). That remainder, about 1e-3 of the data rms in every config, comes from the burst itself and stays with the carrier, so it is not part of the table's value. It goes through the same channel, CFO and clock steps as the burst on its own and joins after the noise, so the noise level and the channel's power reference are unchanged and the receive filter's input differs only inside the bursts. On real captures only the data portion is measured; the preamble's in-burst leak is not. Ground truth gains `inburst_dc_re`, `inburst_dc_im`, `inburst_dc_scatter_re`, `inburst_dc_scatter_im`, `inburst_dc_delta_re`, `inburst_dc_delta_im`, `inburst_dc_fixed_re` and `inburst_dc_fixed_im` (the first burst's carrier-fixed part in the same units: its fit's constant over c0 times |c0| reads `inburst_dc + inburst_dc_fixed`). At the five `--leak-lattice` configs; stops without `--leak-lattice`.
- `tests/test_inburst_leak.py`.
- **`--leak-pn`** (Python `leak_pn=True`): the leak takes the burst's phase noise. The leak is the LO, so the phase noise of both LOs moves it as it moves the data; before, the leak carried none, so against the burst's carrier gain it wandered as the phase noise does. At 2400 MHz its coherence over a run (50 bursts about 20 ms apart) was 0.93–0.94 on twins against 0.98–0.99 on real captures (review, 2026-12-09). With the flag, the tone in the burst and the null tail, its PA cross terms and the `--inburst-leak` term take the burst's phase (the run's continuous process and the far part), and the gap leak takes the continuous process; past the process's end the last value holds. No new draw: the transmitted IQ and every truth field are as without it. Not with `--per-burst-pn`.
- `tests/test_leak_pn.py`.
- **`--hw-image`** (with `--leak-lattice`; Python `hw_image=True`): the IQ image at the modulator, turning at twice the leak's rate, in place of the carrier-frame IQ block. On real captures the image turns at −2 f_d in every config and on every radio, its angle follows the run's clock, and nothing of it stays fixed against the carrier from run to run (review, 2026-12-09). The run's image as the burst fit reads it (the conj(t) column over c0; six columns at gain 89, four at gain 77) is `(re + j im) e^(j 2a)` at the run's first burst plus a per-run scatter (`data/iq_image_table.json`, July, 24 radios, six configs; scatter at the table's `sd_excess` from a new substream, tag 9), with `a` the `--leak-lattice` axis angle. It is built at the modulator, before the LO's phases and the PA, as `rho0 conj(burst)` turning at twice the leak's rate. `rho0` is the target over `P`, the PA's first-order gain for an image (the fit's `t|t|^2` column takes the PA's own compression, so the image reads `P rho`). The PA then makes its own counter-turning image line, about 0.30 of the image at 89_433 and 0.15 at 89_915 (on real captures 0.68 of the memoryless prediction at 433 and 2.3 times it at 915). The run's clock angle is the drawn one, the drawn swing start plus the cubic swing's direction at gain 89, since the image is set before the first burst; `--leak-lattice` uses the same angle under the flag, within 3° of the reading it takes without it. The IQ draws are kept and not used. Ground truth gains `img_re`, `img_im`, `img_scatter_re`, `img_scatter_im`, `img_rho0_re` and `img_rho0_im`. Not with `--iq-after-pa`, `--iq-before-pa`, `--iq-at-modulator` or `--per-radio-iq-phase`.
- `tests/test_hw_image.py`.
- **`--hw-swing`** (with `--leak-lattice` and `--hw-frame`; Python `hw_swing=True`): the gain-89 swing in the transmitter's frame, with the run's clock, and a swing at gain 77. On real captures the swing turns at −4 f_d and starts from the leak's clock; in the six-column burst fit (`t`, `t|t|^2`, `t|t|^4`, `t*`, `1`, `t*^3`) it has two parts, both measured on July (24 radios, six configs).
  - The `conj(t)^3` term (`data/swing_kap_table.json`, a byte copy of review/hwframe/kap_table.json, md5 dac4226f): `size e^(j (angle + 4a))` at the run's first burst, `a` the `--leak-lattice` axis angle. At 89_433 and 89_915 the size is `eta / 3 |b + 1.5 b5 m4|` from the run's own PA, the PA's compression on a switched mixer's output (`eta` 0.740 and 0.394); elsewhere the fleet's floor. At 89_433 it keeps the I/Q-path block's waveform; elsewhere `conj(s)^3` alone.
  - The breathing of the compression curve, `beta1 |s|^2 s + beta2 |s|^4 s`, sized so the `t|t|^2` and `t|t|^4` columns swing at the measured ratios to the `conj(t)^3` term (`HW_SWING_BREATH`, the vector means of review/hwframe/swing_ratio2.out). Not at 77_433, where it is not coherent.
  - Both are built from the PA input as the I/Q-path term is and added after the normalisation. At the first burst their sizes are solved from small probes so that the run's line at −4 f_d reads each target; the probes go through the receive filter, which cuts the terms' regrowth. Only the part of each response that turns with the line is used (from probes x and j x).
  - It replaces the I/Q-path block at 89_433 and the gain-step route's cubic swing at 89_915 and 89_2400. There the route's data gain step and tap swings stay, but on real captures their measured values hold the term's and the breathing's projections, so one joint solve at the first burst sets them with the term and the breathing. The targets, as read on real captures: the six-column fit's `conj(t)^3`, `t|t|^2` and `t|t|^4` coefficients each over its `t` coefficient, after the receive filter; the taps at lags −1 and +1 of the parallel Hammerstein fit of `measure_pa_mod_cubic.py`, each over the lag-0 tap, before the receive filter; and the data portion's complex gain against the burst without the swing, its phase set on the preamble (`july_fleet_blocks.py pamod`), minus 1. Their lines are the term's and the breathing's targets, the measured tap swings `c r_j` and the measured gain line `amp r_j`. Over the 24 radios, two seeds each: at 89_915 the gain step falls from 0.0163 to about 0.003 (0.0015–0.0065) and the tap swings to about 0.6 of the measured ones (0.35–0.76); at 89_2400 the gain step falls to 0.38 of the measured one and the tap swings sit at 0.4–1.3 of theirs. The term and the breathing carry the rest of the gain line. Without this, the data's gain line read 2.2 times the measured one and the symbol histograms' centre motion 1.6–2.2 times the real one.
  - Histogram motion at 89_915 (`generalisation_work/hist_motion.py`, its 6 radios × runs 21–25, against the default, paired): no trajectory follows its real run worse (paired difference over its standard error +0.7, −0.4, −1.2 and +2.3 for the magnitude centre and width and the phase centre and width); the motions' sizes over the real ones 0.84, 0.83, 0.95 and 1.49 (default 0.83, 0.68, 1.12, 1.36).
  - No new draw. The transmitted IQ and every drawn truth field are as without it; the leak's fields follow the drawn clock, as with `--hw-image`, and at 89_433 the I/Q-path block's fields (`iq_path_*`) are absent. Ground truth gains `hw_swing_re`, `hw_swing_im`, `hw_swing_kap0_re`, `hw_swing_kap0_im` and, where the breathing is on, `hw_breath3_re`, `hw_breath3_im`, `hw_breath5_re`, `hw_breath5_im` and the solved `hw_breath_beta3_*` and `hw_breath_beta5_*`, and where the route stays the solved route `hw_route_step_*`, `hw_route_tap_m1_*` and `hw_route_tap_p1_*` (per unit of the route's phasor).
  - Read back on twins (8 radios, one noise-free run of 800 bursts each, every burst read at its clock, no phase noise): each column's line is its target within 0.4 %. Against real July, the four-column swing and the share of it left with `conj(t)^3` in the fit: 89_433 0.0431 and 0.62 (real 0.0449 and 0.61; 0.38 without the breathing), 89_915 0.0214 and 0.32 (0.0215 and 0.34), 89_2400 0.0044 and 0.93 (0.0045 and 0.93), 77_915 0.0019 and 0.43 (0.0019 and 0.50). With phase noise on the reads sit 1–6 % high, as on real runs.
  - Burst to burst at 89_433 (24 radios × 10 runs × 50 bursts; the split of 2026-11-15 against real July runs 21–100; in brackets `--leak-lattice --hw-frame` without it, that is the fitted I/Q-path block, then real): deviation −24.43 dB (−24.17, −24.24); share explained by `conj(s)^3` alone 0.919 (0.925, 0.922) and by the whole set 0.943 (0.947, 0.947); the term's strength k3 0.0452 (0.0466, 0.0464) and the gain line 0.0494 (0.0508, 0.0515), 2.6 % and 4 % below real, as the four-column swing is; the term's angle on the preamble against the data +0.8° (+0.9°, +0.9°); regrowth swing over the cycle 2.23 dB (2.25, 2.18).
  - Not with `--pa-mod-full`, `--pa-mod-shaped` or `--static-swing`; stops without `--leak-lattice` or `--hw-frame`.
- `tests/test_hw_swing.py`.

### Documentation

- `--leak-lattice`: the DC-correction state is set by the transmitter's calibration, which UHD runs whenever a transmit stream opens. The capture script opens one per run. A retune to the same frequency does nothing in UHD.

## 2026-12-08

Two opt-ins at 433 MHz from the leak analysis of the real 89_433 and 77_433 captures (review, 2026-12-08), approved by the user. The flags off change nothing: every stored regression case passes as stored.

### Added

- **`--leak-lattice`** (89_433, 77_433, 89_915, 77_915, 89_2400; Python `leak_lattice=True`): each run's leak from the radio's measured states (`data/leak_lattice_table.json`, version 2, July, 24 radios). On real captures a run's leak is the radio's steady LO part plus a DC-correction state; the transmitter's calibration sets the state anew whenever a transmit stream opens, once per run in the capture script, and the states sit about one step of a 12-bit converter apart. One clock per run, set by the capture start, turns the leak (1x), the axis of the DC step (1x) and the swing (4x): the step's axis lies at `a = (P + q0) / 4` against the carrier, `P` the swing's phase and `q0` a constant per config (−178° at 89_433, +141° to +163° elsewhere). The option picks one of the radio's groups per run with its measured weight, adds the scatter inside the group, and turns it by `a`. The swing's phase is set by the capture start, not by the radio. At gain 89 `P` is the phase of the run's swing as the burst fit reads it (c1 / c0 at the run start), taken within 180° of the run's drawn start phase (turned by the cubic swing's direction on the gain-step route at 915 and 2400 MHz), so it follows the draw; the swing's own draw is unchanged. At gain 77, which has no swing here, `P` is drawn around the fleet's start phase (the median over the table's radios) with the measured run-to-run spread. The vector is set in the carrier frame of that fit. It replaces the run's leak level and angle draws, so `--leak-tail-cal` and `--leak-phase` do nothing with it; their draws are kept, and the group, scatter and gain-77 clock come from a new substream (tag 6). Ground truth gains `leak_group`, `leak_clock_rad`, `leak_axis_rad`, `leak_axis_re`, `leak_axis_im` and `leak_carrier_rad`; `lo_leak_dbc` and `leak_phase_rad` hold the values used. Stops at 77_2400 (measured, but its groups do not sit one step apart), for radios not in the table, with `--old-leakage`, at gain 89 with `--no-gain89-mod`, `--pa-mod-full` or `--pa-mod-shaped`, and at gain 77 with `--pa-mod-full` or `--pa-mod-shaped`. The gain-step route's swing, ISI, settling and ripple now sit in one function (`_swing_chain`), with the same arithmetic.
- **`--no-rx-dc`** (all configs; Python `no_rx_dc=True`): no receiver DC. The real captures hold none: a constant in the receiver frame fitted together with the leak over each run's bursts shows in no radio, under −96 dB re the data at 433 MHz and under −77 dB at 915 and 2400 MHz (24 radios, both gains). The run's draw is kept and not used.
- `tests/test_leak_lattice.py`.

## 2026-12-06 (ninth update)

The radio's own folder in the output path, decided by the user after the eighth update, and five points from a second round of the new-user review, approved by the user. The transmitted and received IQ, `profile.json` and `ground_truth.json` do not change: every stored regression case passes as stored.

### Changed

- **`--out X` writes `X/<radio>/<config>/`**, with `run_NNN/`, `profile.json` and `ground_truth.json` in it as before, so one `--out` holds a set of radios. `generate(..., out=X)` from Python does the same; its new keyword `radio_folder=False`, and the hidden option `--no-radio-folder`, give the earlier `X/<config>/` file for file.
- Without `--out` the set still goes in `New_captures/4QAM_<radio>syn_sweep_<UTC date>_<time>_syn/<config>/`, the layout of a real sweep, which already names the radio.
- The stop on an existing set now looks at `<out>/<radio>/<config>/`: writing the same radio and config into one `--out` twice stops, and two radios no longer meet. With `radio_folder=False` two radios meet again and the second stops, as in the eighth update.
- A profile without `"radio"`, built by hand, passed to `generate()` stops with a message: set `profile["radio"]` or pass `radio_folder=False`. It used to write `<out>/<config>/`.
- `generate(..., write_data=False)` replays a set in the layout it is told: a set written before this update needs `radio_folder=False`.
- The receive SigMF annotation's `core:sample_count` is the number of samples in the file where that is below one BB60 chunk (`CHUNK_SAMPLES`, 250000), and `CHUNK_SAMPLES` otherwise. A 6-burst run reads 39150 where it read 250000; full-length runs are as before. The metadata files are not part of the stored hashes.
- A normal run's summary reads "1 run" and "1 burst" in the singular.
- `--no-rx-spur` is listed by `--help-advanced` and in `docs/options.md`, and drawn in `figures/signal_chain_flags.png` beside block 14.

### Added

- `examples/labelled_bursts.py`, an example for machine-learning users: labelled bursts of several radios, each radio with its own seed, cut at fixed slots, written in the format of the classifier-repro release's evaluation bursts, with `set.json` holding the labels and how the set was made. It does the measurement repository's builder's widening (`--widen pn=1,pa=0.7`) with the variation spec and leaves out the builder's other steps; the numbers in `docs/training_sets.md` were measured with the builder's sets, and no network has been trained on the example's output. `--tiny` runs in seconds; it prints the number of bursts and the size before it writes.
- `analysis_scripts/README.md`: the eight scripts that run in a fresh clone, each with the command it was run with, and the four that need the raw captures.

### Fixed

- `wifi_reconstruction.ipynb`: the deterministic replay is checked to rounding (`err < 1e-12`), not bit for bit. Here `err` is exactly 0.0 (numpy 2.1.3); a review on Linux with numpy 1.26 and scipy 1.11 measured 7.567e-16, one rounding step against a stored model rms of 0.9988, so exact equality cannot hold across builds. The notebook was rerun; only the line the check prints changed.

### Documentation

- README "Output layout", its loading snippet (`out/30BF7B6/77_433`), `docs/options.md` and the `--out` help follow the new layout. `getting_started.ipynb` reads its dataset from `notebook_out/<radio>/<config>` and was rerun.
- `docs/training_sets.md` says the builder behind `--widen` is not public and that the page's numbers were measured with its sets, and points to the example. `docs/signal_chain.md` names `--population` as the builder's.
- README: the sample-dataset link says the generator runs without it; one line each on the example and on `analysis_scripts/README.md`.
- The run line in the docstrings of six test files names `tests/...`, the path in this repository.

### Tests

- `tests/test_cli_output.py`: two radios in one `--out`; the same radio twice stops; the earlier layout, from Python and the command line, holds byte-equal files and still stops on a second radio; the default folder without `--out` has no radio folder; a profile without `"radio"` stops; replay in both layouts; the SigMF sample count; "1 run of 2 bursts"; `--no-rx-spur` in `--help-advanced` only. The other tests follow the new paths.
- `tests/test_regression.py`: `run_hashes` reads `<out>/<radio>/<config>/`; every stored hash is unchanged.
- `tests/test_labelled_bursts.py` (slow): the example's files, shapes and labels; the between-radio spreads; its bursts bit for bit against `synth_run` with the same seed rule and widening, with and without widening.
- `classifier_repro/test_reproduce_classifier_table.py`: the example's `--tiny` set loads with `load_radio` and embeds to (8, 128) per radio for both inputs. It needs `torch`, like the other tests there.

## 2026-12-06 (eighth update)

Second part of the changes from the new-user review, decided by the user point by point. The command line's generated samples are unchanged: every stored regression case passes as stored. From Python, `profile_from_log` now adds the receiver spur where the command line does.

### Changed

- **The receiver spur from Python.** `profile_from_log`'s `rx_spur` defaults to `None`: the spur is added at 433 and 2400 MHz (`RX_SPUR_DEFAULT`), as on the command line since 2026-11-18. Python and the command line gave different captures for one radio, config and seed. `rx_spur=False` gives the earlier Python output bit for bit. `analysis_scripts/continuous_pn_roundtrip.py`, a phase-noise round trip, passes `rx_spur=False` and its output is unchanged. `getting_started.ipynb` follows the new default and was rerun.
- **A relative output path is taken from the working folder:** `--out`, the default folder when `--out` is not given, and `generate(out=...)` from Python. It used to be taken from the folder of `synth_dataset.py`. The data files are still read from beside the script.
- **One set per output folder.** `generate` stops, before writing anything, when `<out>/<config>` already holds a `profile.json` or a `run_NNN` folder: a second radio, or the same radio again, would put its run files beside the first set's and overwrite its `profile.json` and `ground_truth.json`. The message names the folder, the radio already there and a folder to use instead. A rerun into the same folder now stops for Python callers too. `generate(..., write_data=False)`, which replays the draws of an existing set, works as before.
- **A normal run prints a short summary:** the radio, config, carrier, runs, bursts and seed, the options given, the lines `profile_from_log` prints other than its CFO note (the `--match-captures` expansion and any fallback notice), progress at run 1, every tenth run and the last with the size of a run to 0.1 MB, and the folder written. `--dry-run` prints what it printed before, byte for byte.
- **`-h`** lists the basics, the variation options, the optional blocks and `--match-captures`, each with a one-line text: 64 lines at 80 columns, against 128. `--help-advanced` lists every option with its full text, the twelve other closer-match options included (`--pa-quintic`, `--per-radio-iq-phase`, `--iq-at-modulator`, `--iq-before-pa`, `--pa-gain77`, `--pn-sample-rate`, `--pn-far`, `--leak-tail-cal`, `--leak-phase`, `--pa-mod-full`, `--pa-mod-shaped`, `--static-swing`). Every option still works and `docs/options.md` still describes each.

### Documentation

- README: the classifier's Setup, Limits and "Reproduce the table" moved to `classifier_repro/README.md`, where Limits is titled "Limits of this comparison"; the README keeps the table, its reading and a link. Known limitations keeps three points (cabled captures and `--channel`, fitting a new radio, one capture session); the other nine moved to `docs/signal_chain.md`, "Known gaps in detail".
- README, "Output layout": `pn_tangential_deg` in `ground_truth.json` is a diagnostic and is not injected; where a relative `--out` goes, and one folder per radio.
- `rx_spur.py`'s docstring and the comment beside `RX_SPUR_DEFAULT` state the new Python default.
- `figures/signal_chain.png`, the paper's chain figure, is redrawn in the default block order of 2026-12-06. No README or docs page shows it.

### Tests

- `tests/test_cli_output.py`: a relative `--out` from another working folder and `generate(out=...)`; a second radio, the same radio again and a folder with a run folder only stop without touching the first set; `write_data=False` on an existing set; the run summary, with and without `--match-captures`; `--dry-run`'s table; `-h` and `--help-advanced`.
- `tests/test_rx_spur_default.py`: `rx_spur=False` reproduces the earlier Python default at 77_433, 89_433, 89_2400 and 77_915 (md5 of profile, transmitted and received IQ and ground truth); the default follows `RX_SPUR_DEFAULT` at all six configs; a round trip through `rx_spur.estimate_rx_spur` on 200 bursts at 77_433 and 77_2400 reads the injected spur within 3 standard errors, and none with `rx_spur=False`.

## 2026-12-06 (seventh update)

Fixes from a review of the repository as a new user meets it. No generated sample changes: every stored regression case is unchanged. Printed text, messages and help change.

### Changed

- `python synth_dataset.py` with no options at all prints its usage and the quick start and stops with exit code 2. It used to write 50 runs of 762 bursts, about 2 GB, into `New_captures/`. Any call with options behaves as before.
- `--list-radios` lists the radios and the configs each has, from the characterisation log in use, then exits; other options are ignored.
- A radio or a config that is not in the characterisation log stops with its own message, which lists the valid radios or that radio's configs. It used to stop with "no runs for ...".

### Fixed

- The last printed line names the folder that holds `profile.json` and `ground_truth.json`, `<out>/<config>`. It named `<out>`.
- `analysis_scripts/session_vs_device.py` makes its `scratchpad/` folder before saving, so it runs to the end in a fresh clone; `.gitignore` lists the folder.

### Documentation

- `-h`: help text and defaults for `--radio`, `--config`, `--runs`, `--bursts`, `--seed` and `--out`. The `--seed` text says that one seed gives every radio the same phases, sampling offset, IQ imbalance and SNR, so each radio of a set needs its own seed; the README and `docs/options.md` say it too. The `--out` text says where a relative path is taken from. `--per-radio-nuisance` lists what it sets per radio as `docs/options.md` does, the phase-noise curve and the transient level included. `--channel` says the banks ship in `data/channels` and Sionna is needed only to make new ones.
- README, "Output layout": a few lines of Python that load the quick start's capture, cut it into bursts and read the ground truth and the profile, and one line each on what a run, a burst and gain 77 against 89 are.
- `getting_started.ipynb`: the contents list follows the six headings. The run-to-run cell plots the reference oscillator as this spec draws it (`phi` = 0, a fresh draw each run) beside a copy with `phi` = 0.9 at the same spread, which wanders; it was titled "AR(1), wanders" while showing independent draws. The notebook was rerun: its stored outputs dated from before the fourth update of 2026-12-06, and the profile key count, the spur line of the printed table and the burst and constellation figures change with it.
- `rx_spur.py`: its docstring states the present defaults (on at 433 and 2400 MHz on the command line, off unless asked in `profile_from_log`).
- `PA_modelling_with_GMP/cel_signal_gen_lib/impairments/README.md` no longer refers to `nonlinear.py` and `generators/`, which are not part of this repository.

### Tests

- `tests/test_new_user.py`: the last printed line, the call without options (in process, and from the command line in the full suite), the two messages, `--config g77_433`, `--list-radios` alone and with other options, the help text, one seed for two radios (the seven fields equal, the ISI shift not), and the README's Python block run as written on the quick start's output.

## 2026-12-06 (sixth update)

Fixes from a code review of the fourth and fifth updates. At every stored regression case the transmitted and received IQ and the ground truth are unchanged. `profile.json` changes at gain 77 only, where it gains `iq_inverse_cal` and `leak_before_pa` (with `--per-radio-iq-phase`, `leak_before_pa` only).

### Fixed

- **A profile without placement keys**, built by hand as in `build_your_own_radio.ipynb` and `estimators.ipynb`, got the order from before the fourth update. It now gets the default: the IQ block at the modulator, inverse-calibrated where the PA bends, and the leak entering the PA. `iq_after_pa` and `leak_after_pa` in the profile give the earlier order. Both notebooks were rerun.
  - Their printed values change slightly. In `estimators.ipynb` the IQ readings against the fitted model come closer to the injected values (the gain within 1.5 % in place of 6 %). The in-burst leak readings at −35 to −10 dBc injected are 0.3–1.9 dB lower, since the PA now acts on the leak.
- **The run's own PA decides.** The calibration and the leak's cross terms followed the profile's `b` as `profile_from_log` built it, so a `b` set or drawn afterwards, for example at gain 77, got neither. They now follow the run's `b` and `b₅`. `profile_from_log` writes `iq_inverse_cal` and `leak_before_pa` wherever the PA is cubic.
- **Inverse calibration where the PA bends too far.** At the worst image phase the applied ratio is `|α₀|/||P| − |Q||` times the stored one. This grows without bound near real `b` = −0.30 to −0.31, depending on the burst. Where `|P| − |Q|` is below `|α₀|/4`, that is real `b` between about −0.25 and −0.68, the stored values are now applied as given, with a warning, and `iq_mod_image_re` and `iq_mod_image_im` hold them. The shipped radios need at most 2.4.
- `synth_run` stops on a profile that places the IQ block or the leak twice.
- `analysis_scripts/continuous_pn_roundtrip.py` is pinned with `old_pn_level=True` as well, so its output is again that from before the fifth update, as the fourth update's entry states.

### Documentation

- `--leak-before-pa`: what it still does, under "Reproducing earlier versions" and in `docs/options.md`, which also gives `--leak-after-pa` for runs made before the fourth update with `--iq-at-modulator` or `--iq-before-pa`, and says the `--iq-before-pa` round trip was run with the leak after the PA.
- `pn_level_rule` has type hints and states its units.

### Tests

- `tests/regression_hashes.json`: new `current` profile hashes for the four gain-77 cases. The previous ones are kept as `before_2026_12_06c`. A case's `records` names the profile keys an update added without an option; they are dropped where present when an earlier state is restored, so every earlier state is still restored bit for bit.
- `tests/test_order_flags.py`:
  - a profile without keys gives the default's output bit for bit;
  - a `b` set, or drawn per run, after `profile_from_log` at 77_433 gets the calibration and the leak's cross terms;
  - the calibration's largest gain in closed form, its limit, and the fallback in `synth_run`.
  - `test_leak_place_b0_is_default` now skips on other numpy or scipy versions, as the regression tests do.
- The fast tests (`-m "not slow"`) keep two hash cases, default 89_433 and 77_433, and leave the other subprocess runs to the full suite: every other hash case and earlier state, the command-line pair tests, the two-run datasets of `test_no_draw_moves` and the 89_2400 half of `test_outside_burst_unchanged`.

## 2026-12-06 (fifth update)

Two data fixes. At every config the default's transmitted and received IQ and its ground truth are unchanged. The default `profile.json` changes at 89_433 only, in `pn_level_shared`, `pn_mask` and `pn_curve_fitted`. `--old-pn-level` gives the earlier output bit for bit, checked on every stored regression case.

### Fixed (data)

- **30ECB71/89_433 phase-noise level** (`data/isi_taps.json`). One of the six per-run fits behind the stored level, run 60's, had failed at the floor (−303 dB, slope 0, rms 0). The estimator assumes a white radial axis, and on that run the radial deviation spectrum is 15 times the other runs'.
  - The level is now the mean of the five good runs: −90.84 dB in place of −126.20 dB at 10 kHz, with a run-to-run sd of 0.21 dB in place of 86.6 dB. `pn_mask` follows; the slope and fit rms were run 1's and stay. The earlier fields are kept in the entry's `old_pn_level` block.
  - The level rule at 89_433 now reads 0.55 in place of 41.9, so every radio gets the fleet mean there, as intended. Only 89_2400 (1.89) keeps each radio's own level.
  - Output changes at 89_433 with `--per-radio-nuisance`, `--per-radio-pn` and `--per-burst-pn`.
  - The measurement project's `fit_isi_taps.py` now leaves a per-run fit below −250 dB out of the level's mean, sd and count, and prints it. No other stored fit has one.
- **`tx_serial`** in `data/radio_characterisation.json`: the 1,200 rows of 30EAE27 and 30ECB6B named 30BF779 and now name the radio in their key. Nothing reads the field, so no output changes. The held-out data folder in the `classifier-repro-v2` release keeps the earlier field.

### Tests

- `tests/test_pn_level.py`: the level rule in closed form, the shipped ratio per config, no failed fit stored, and the profile's level flag with and without `--old-pn-level`.
- `tests/regression_hashes.json`: new `current` hashes; the previous ones are kept as `before_2026_12_06b`, which `--old-pn-level` restores. Every earlier state is restored with `--old-pn-level` added to its options.

### Documentation

- The known limitation on the 89_433 phase-noise level is removed from the README and `docs/signal_chain.md`.

## 2026-12-06 (fourth update)

The default output changes: the IQ block and the TX LO leakage move before the PA. `--iq-after-pa --leak-after-pa` give the earlier output bit for bit, checked on every stored regression case. The shipped data are unchanged.

### Changed (default output)

- **IQ imbalance at the I/Q modulator (block 2).** The block is applied first, to the shaped burst, so its image goes through the LO's phases, the PA and the linear response as the signal does.
  - Where the PA bends (gain 89, and gain 77 with `--pa-gain77`), the image is inverse-calibrated: the ratio put in at the modulator is the one that reads as the stored values after the PA, to first order. `docs/signal_chain.md`, block 2, gives the equation.
  - The ground truth adds the applied ratio as `iq_mod_image_re` and `iq_mod_image_im`; `iq_amp_db` and `iq_phase_deg` keep the stored values.
  - `--iq-at-modulator` now means the same place with the stored values applied as given. `--per-radio-iq-phase` and `--iq-before-pa` also apply them as given, as before.
- **TX LO leakage into the PA (block 5).** Where the PA bends, the PA's cross terms on the leak are added to the burst, so the in-burst DC is `1 + 2b` times the tone. The null tail and the gap are unchanged. This was `--leak-before-pa`.
- At gain 77 (`b = 0`) only the IQ block moves.
- `profile.json` records the placement: `iq_at_modulator`, and where the PA bends `iq_inverse_cal` and `leak_before_pa`.
- Round trip on 24 radios (10 runs × 50 bursts, fresh seeds) against the earlier order: the calibrated image reads as the stored values on 22, 18 and 15 of 24 radios at 89_433, 89_915 and 89_2400, with the rest not resolved and none failing. The leak's in-burst DC reads as predicted on 71 of 72 radio and config pairs; the 72nd, at 89_2400, was at 1.03 times the tolerance, and a declared rerun at 89_2400 on new seeds passed on all 24 radios (IQ there: 12 pass, 12 not resolved).
- The radio identification table and the results in `docs/training_sets.md` were made with the earlier order.

### Documentation

- Blocks renumbered in the generator's order: 1 Burst, 2 IQ imbalance, 3 Burst transient, 4 Phase noise, 5 TX LO leakage, 6 PA, 7 Gain-89 modulation, 8 ISI, 9 Band ripple; 10–16 unchanged.
- `figures/signal_chain_flags.png` follows, and adds `--iq-at-modulator`, `--iq-before-pa`, `--per-radio-iq-phase`, `--pn-sample-rate` and `--static-swing`.
- Two `-h` texts and a code comment now point to `docs/` in place of the README.

### Tests

- `tests/regression_hashes.json`: new `current` hashes. The earlier ones are kept as `before_2026_12_06`, which the two options restore. Each case lists its opt-outs with their dates, and the parts each date changed.
- `tests/test_order_flags.py`: each placement against the earlier order, the calibration's equation, the calibrated image read through the PA, and the default at gain 77 in closed form through the LO's phases and the linear blocks.
- `analysis_scripts/continuous_pn_roundtrip.py` is pinned to the earlier order; its output is unchanged.

## 2026-12-06 (third update)

The default output is unchanged.

### Changed (no output changes)

- Local absolute paths removed: the `fitted_on` note of `data/srrc_ripple_per_config.json` and six printed lines of `paper_figures.ipynb` now hold relative paths. The generator does not read the field. The notebook's setup cell now prints paths relative to the repository.

## 2026-12-06 (second update)

The default output and the shipped data are unchanged. The radio identification table now uses synthetic bursts from a fit without the test runs.

### Changed

- Radio identification table: the generator values behind the synthetic bursts were refitted on runs 1–10 and 21–90, without the test runs 91–100. Trained on synthetic bursts only, the network assigns 79 % of the real test runs to the right radio (24 radios), against 70 % for real captures only; real + synthetic gives 77 %. The first version gave 76 % and 80 %. The networks trained on real captures only are unchanged. The README's Limits list what still rests on the whole session.
- `classifier_repro/`: `assets_md5.txt`, `expected_table.txt` and `expected_picks.csv` replaced for the new networks.
- The release `classifier-repro-v2` holds `classifier_checkpoints_v2.zip`, the real bursts archive unchanged from `classifier-repro-v1`, and `heldout_data_89_433.zip`, the refitted data folder, which the generator reads when `SG_DATA_DIR` points to it.
- The first version of the table is commit `64415a9` with the release `classifier-repro-v1`.

## 2026-12-06

The default output is unchanged. This version adds a package that reproduces the README's radio-identification table.

### Added

- `classifier_repro/`: `reproduce_classifier_table.py` and its test, `make_july_eval.py`, `model.py` and `features.py` (unchanged copies of the training code), `assets_md5.txt`, `expected_table.txt`, `expected_picks.csv` and `requirements.txt`.
- The two zip files the package needs are in the release `classifier-repro-v1`; `assets_md5.txt` holds the md5 of every file inside them, and the script checks them.
- README section "Radio identification with synthetic training data".

### Documentation (default output unchanged)

- The README is slimmed to install, quickstart, the signal chain in brief, results, the radio identification table and known limitations.
- The option tables moved to `docs/options.md`; the block models, data files, parameter count, variation kinds and the known gaps in detail to `docs/signal_chain.md`; the closest-match tables and the training-set results to `docs/training_sets.md`.
- `classifier_repro/README.md` added: the contents of the release assets and what the script does.
- `figures/signal_chain_flags.png`: its note points to `docs/training_sets.md` and lists blocks 2 and 3 among those `--per-radio-nuisance` takes per radio.

## 2026-12-05

The default output is unchanged: every stored regression hash matches, and three new default cases at 89_915, 89_2400 and 77_915, recorded before the change, match after it. Three placement options are new and opt-in.

### Added (opt-in)
- `--iq-before-pa`: the IQ block on the PA input, after phase noise, so the image goes through the PA, the ISI, the settling shape and the ripple.
- `--iq-at-modulator`: the IQ block first, as with `--per-radio-iq-phase`, with the fleet draws, at any config.
- With either, the normalisations after the block include the image, and the I/Q-path term is built from the burst without it.
- `--leak-before-pa`: the PA's cross terms on the leak are added to the burst; the tail and gap tone are unchanged and the in-burst DC is `1 + 2b` times the tone. Where the gain-89 modulation is the gain step (89_915, 89_2400), the cross terms carry the step; the tone does not.
- None of the three draws a random number.
- Round trip (12 radios, 10 runs × 50 bursts, noise-free twins, the iq_time estimator, rules fixed before the runs and recounted by the review session):
  - `--leak-before-pa` passes at 89_433, 89_915 and 89_2400. At 89_915 and 89_2400 it passes with the expectation amended for the gain step before a fresh-seed rerun. At gain 77 there is exactly no change.
  - `--iq-before-pa` passes at 89_433 and 89_915. At 89_2400 the effect is below what the estimator resolves in 10 runs, so it is not resolved there.
  - `--iq-at-modulator` was printed, not judged.
- `tests/test_order_flags.py`: closed forms of the IQ map, the PA after the IQ block and the leak terms; the draws and the samples outside the burst unchanged; each block's input and the I/Q-path term's source; the leak in the chain with the linear blocks off and on; the flag pairs.

## 2026-11-30

The default output is unchanged: every stored regression hash matches, and two new default cases at 77_433 and 77_2400, recorded before the change, match after it. `--per-radio-iq-phase` is new and opt-in.

### Added (opt-in)
- `--per-radio-iq-phase` (77_433). The run's `iq_phase_deg` is the radio's July mean plus a fleet run-to-run spread of 0.0028°, in place of the fleet draw. The draw takes the same random number as the one it replaces, so no other draw moves. Amplitude keeps its draw.
- With the option the IQ block is applied first, to the shaped burst, before the burst transient, phase noise, PA and ISI, where the I/Q modulator sits. The default position, after the ripple, sends the image through the conjugate of the blocks before it. On twins the burst transient's phase then turns the image ratio by +3.3° at 77_433 and +18.4° at 77_2400, and the amplitude imbalance leaks into the measured phase at 0.44° per dB at 77_433. Placed only before the ISI taps, the block still showed the leak. Placed first, it reads −0.002° per dB.
- Round trip (24 radios × 10 runs × 50 bursts, the cyclostationary session's iq_time estimator, rule fixed before the run): radio means read back with slope 0.975 and r 0.969, bias 0.00015°, per-run error sd 0.0053° (0.0092° with the default position). The twins' run-to-run phase spread is 0.0059° per radio (median), against 0.0049° on real captures and 0.088° by default.
- `data/iq_phase.json`: per radio, the July mean over runs 1–10 and 21–100 without 25–97 step 8 (80 runs), from the cyclostationary session's table (md5 recorded), and the spread `sqrt(mean sd² − mean floor²)`, an upper estimate. Written by `analysis_scripts/make_iq_phase.py`. The radios' means differ by 0.007° (sd) and carry from July to the later session (r 0.76) and to the 40 MS/s session (r 0.98). At 77_915 and 77_2400 the means carry to the 40 MS/s session only (later session r 0.17 and 0.51), so those configs have no entry. A config without an entry stops with a message.
- `tests/test_iq_phase_flag.py`: the data file, the draw (only `iq_phase_deg` changes, in closed form), the block's input (the shaped burst), the closed-form rotation of the image ratio, and the flag pairs.
- `tests/regression_hashes.json`: three new cases, `default_77_433_3_bursts` and `default_77_2400_3_bursts` (the option off, recorded before the change) and `per_radio_iq_phase_77_433_3_bursts` (tx equal to the default; rx, profile and ground truth, through its `iq_phase_deg`, differ).

## 2026-11-27

The default output is unchanged: every stored regression hash matches. `--static-swing` is new and opt-in.

### Added (opt-in)
- `--static-swing` (89_433, with the default I/Q-path block 5): a stand-in, at the symbol instants, for the parts of the gain-89 modulation that the default leaves out. Per burst the option adds `w = F[b − c·s]·(a₁κ + b₁·conj(κ) + a₂κ² + b₂·conj(κ)²)`, with `b` the burst after the PA, ISI, settling and ripple, `s` the PA input, `c` their gain over the data portion, `F` the signal band (|f| ≤ 0.675 MHz) and `κ` the burst's I/Q-path coefficient. It is added with the I/Q-path term, before the rescale ahead of block 8. No random draw.
- Result on twins against held-out July runs (24 radios × 10 runs × 50 bursts, the default as control). The four constants read back within 2 % and 0.1° after one calibration. The gap of the phase-width swing to real falls from 0.114° to 0.041° once per cycle and from 0.096° to 0.048° twice per cycle. The |symbol|-width swing goes from 1.22 % to 0.98 % (real 1.03 %) once per cycle and from 0.24 % to 0.36 % (real 0.33 %) twice per cycle. Three other readings move away from real by less than their spread over radios: against the default, `K` reads 1 % lower and the total burst-to-burst deviation and the main term's level 0.15 and 0.16 dB lower, which puts them 0.7 %, 0.08 dB and 0.09 dB below real. The counter-rotating pair, calibrated without the option, reads 5–9 % high.
- What it stands for: on real captures these parts are mostly higher envelope orders of the same I/Q-path products (|s|⁴·conj(s)³ and up, conj(s)⁷, s⁹). They explain 64–80 % of what the default leaves of each rotating part, at all samples. At the symbol instants QPSK makes them proportional to the symbol, so they look like the fixed distortion there; once they are fitted, the option's waveform adds at most 1.1 % on real. They are not modelled, and the option stays opt-in.
- `data/static_swing.json`: the four constants, real July minus the twins, divided by their round-trip readback factor. Built with the measured constants, twins read them back at 0.757, 0.702, 0.923 and 0.921 of the injected size (angles within 1.2°), so the stored values are measured / factor (complex). The file keeps the measured values (`measured`) and the factors (`calibration`). Its `inputs` keys record the md5 of every input; the burst files are listed in the measurement repository (`static_swing_1127/inputs_md5.txt`).
- Not with `--gain-step-mod`, `--pa-mod-full`, `--pa-mod-shaped` or `--no-gain89-mod`, which turn the I/Q-path block off. The generator stops with a message.
- `tests/test_static_swing.py`: closed-form tests (tones inside and outside the band, the band edge, the gain taken over the data portion) and the flag checks.
- `tests/regression_hashes.json`: a stored case with the option on (rx and profile differ from the default, tx and ground truth equal), and a log of the runtime of one full run, which is not tested. The case was first stored with the measured constants (data file md5 3b3285a9) and changed the same day with the calibrated file (a6191d65); the earlier values are kept in the case as a record.

## 2026-11-21 (second update)

The default output is unchanged. `--pn-sample-rate` is new and opt-in. It draws each run's phase process at the sample rate from `data/pn_curves_fs.json`, whose curves reach 2.5 MHz. The file is the 2026-11-19 refit, md5 6c3c8806. Its `inputs` key records the md5 of every file it was fitted from and of the scripts that made them. Runs made with the earlier test file (md5 27937d14, used for the 2026-11-19 pod tests) need that file through `SG_PN_CURVES_FS_FILE`; the measurement repository keeps it.

### Added (opt-in)
- `--pn-sample-rate`. The curves are fitted to three views of the July captures: the burst-rate path, the in-burst symbol deviation (to 200 kHz) and the burst-to-burst sample-rate readout (100 kHz–1.15 MHz, to 1.5 MHz for the three fastest radios). Not with `--pn-far` or `--per-burst-pn`.
- The in-burst targets are measured with the sample view's 25-burst running mean. At 2400 this removes a payload-locked phase pattern that the earlier 40-burst targets held as phase noise.
- From 700 kHz a radio keeps its own curve only where its far level stands off the common radios'. The test is |z| ≥ 3 on the three fitted runs, or, for 1 ≤ |z| < 3, |z| > 2 with the same sign on nine fresh runs. A radio whose rows stop short of 1.5 MHz gets the common far shape at its measured level.
- At 433 and 915 the common curve rises from 700 kHz by 9.4 and 5.8 dB to where the far rows put it.
- Above 1.15 MHz the common shape is an assumption. In the median it carries 0.6 % of the phase power at 2400 (1.6 % if flat) and under 0.1 % at 433 and 915. Outside the three fastest radios, the tails of 30ECBC5 and 30ECB71 at 2400 rest on it: 2.1 and 2.0 % of their phase power (about 5 % if flat).
- `analysis_scripts/fit_pn_curve_fs.py` writes the file. With `SG_PNFS_FAR_RULE=0` and the earlier 40-burst in-burst targets it reproduces 27937d14. On the running-mean targets the switch alone does not.
- `tests/regression_hashes.json`: the `--pn-sample-rate` case now reads this file. Its values with 27937d14 are kept as a record.

## 2026-11-21

Default output changes in the phase noise of runs with an odd number of bursts and of `--per-burst-pn` runs. Runs with an even burst count, the default 762 included, are unchanged bit for bit, and so is `--pn-far` output. `--pn-nyquist-half` gives the earlier output bit for bit. It was checked on 30BF779 at 89_433 for the default with 3 bursts, `--per-burst-pn` and `--pn-sample-rate` (with the earlier `data/pn_curves_fs.json`, 27937d14), and at 89_2400 for `--pn-far`, on the IQ, the ground truth and the profile apart from the option's own key (`tests/test_regression.py`).

### Fixed (default output)
- Phase-noise draws of even length gave their last frequency bin half the power of the fitted curve. That bin sits at half the draw's sample rate and must be real. It now draws √2·Re(w) instead of Re(w), so its power is the curve's (`docs/derivations/pn_nyquist_bin.md` in the measurement repository). The random draws are unchanged.
- Where it acts:
  - the continuous draw when the burst count is odd, since its length is (B − 1)·1305 + 1300 symbols;
  - the per-burst draw (`--per-burst-pn`, 1300 symbols);
  - `--pn-far` (6500 samples). Its curve is −300 dB at that bin, so the output is unchanged.
- Size: one bin per draw, at 500 kHz (2.5 MHz with `--pn-sample-rate`), where the curves are lowest.
- The Python keyword `pn_nyquist_half` of `profile_from_log` gives the earlier draw.
- The bundled library's `add_phase_noise` (`PA_modelling_with_GMP/cel_signal_gen_lib/impairments/hardware.py`) gets the same fix. Its keyword `nyquist_half=True` gives the earlier draw. Nothing in this repository calls it, so no output here changes.

### Added
- `tests/test_pn_draw.py` and `tests/test_add_phase_noise.py`: closed-form tests of the phase-noise draw and of the library function, which gives the same draw for the same seed.
- `tests/test_regression.py` and `tests/regression_hashes.json`: tiny fixed-seed runs compared by md5, the default and `--pn-nyquist-half`, which restores the earlier output. Run `python -m pytest -q tests` in this folder.

## 2026-11-18

Default output of the command line changes at 433 and 2400 MHz. 915 MHz and the Python function `profile_from_log` are unchanged. `--no-rx-spur` gives the 2026-11-17 output bit for bit (IQ, ground truth and profile, checked at all six configs with and without `--match-captures`).

### Changed (default output, command line, 433 and 2400 MHz)
- The receiver spur (block 14) is on by default at 77_433, 89_433, 77_2400 and 89_2400; the output is that of `--rx-spur` on 2026-11-17. Why: real captures carry it at both bands and both gains, and twins without it miss the real burst-to-burst behaviour. Measured on 30BF779 (July, three runs per config, against whole-capture twins at the radio's own SNR): the phase-noise spectrum at 2.5–6 kHz reads 13.2 and 14.3 × 10⁻⁶ per bin on real at gains 89 and 77, 3.4–3.8 on twins without the spur and 13.4–13.7 with it; at 2400 MHz the twins with the spur reproduce the pattern of correlations between neighbouring bursts that the spur's 211° step per burst gives. The twins' spur level matches real within 5 % at both bands.
- The spur's level and phase are one fleet value per config (`data/rx_spur.json`), under every option, `--match-captures`, `--population` and `--synsess` included; no radio has its own. It uses no random numbers, so every other draw and every ground-truth field is unchanged.
- All 144 phase-noise curves were fitted to captures with the spur removed (`despurred: true` in `data/pn_curves.json`), so the spur is counted once.
- 915 MHz stays without the spur by default. The spur is measured there too (`data/rx_spur.json`: 0.52–0.54° at the fundamental), but the burst-level comparison above was run at 433 and 2400 MHz only. `--rx-spur` adds it at 915 MHz.
- The Python keyword `rx_spur` of `profile_from_log` keeps its default `False`. Scripts that call the generator from Python and compare against real captures with the spur removed (the round trips and most of `generalisation_work/`) give their earlier output. The measurement repository's dataset builder already passed `rx_spur=True` at every config, so sets built with it are unchanged.
- A data folder without `rx_spur.json` now stops the command line at 433 and 2400 MHz with the file's name; `--no-rx-spur` runs without it.

## 2026-11-17

Default output changes at 89_433, and at 89_2400 for five radios. The other four configs are bit for bit the 2026-11-16 output (IQ, ground truth and profile, for the default and for `--pa-mod-full`, `--pn-far`). At 89_2400 the other 19 radios are bit for bit the 2026-11-16 output, and `--fleet-pn` gives it for the five (IQ, ground truth and profile, for the default and for `--pn-far`; `--per-radio-pn` output is unchanged). At 89_433, `--gain-step-mod` gives the 2026-11-16 output bit for bit (IQ, ground truth and profile, for the default and for `--pa-mod-full`, `--pa-mod-shaped`, `--no-gain89-mod`, `--channel`, `--rx-spur`, `--zero-gap` and `--pa-quintic`), and `--pa-mod-full`, `--pa-mod-shaped` and `--no-gain89-mod` give it without the option, together with the previous `data/pn_curves.json` and `data/pa_gain_mod.json` (repository history, through `SG_DATA_DIR` or `SG_PN_CURVES_FILE` / `SG_PA_MOD_FILE`): the 89_433 phase-noise curves and the I/Q-path pair are refitted below.

### Changed (default output, 89_433)
- The gain-89 modulation at 89_433 is now the I/Q-path compression product (block 5), which was `--iq-path-cubic`, with the correction in the next item. The gain step, the cubic and tap swings and the broadband part are off there; at the other configs the gain step stays. The ground truth gains six fields at 89_433 (`iq_path_c3_re/_im`, `iq_path_s5_re/_im`, `iq_path_s5_env_re/_im`); every other field is unchanged, draw for draw. Why: twins with it trained much better nets on the later real session (12 radios, 5 seeds, per run: 63.4 % against 33.8 %) and on held-out July runs (96.0 % against 63.8 %); on the 40 MS/s session the two are within the seed spread (24.6 % against 20.0 %). With `--pa-quintic --leak-tail-cal --leak-phase` it closes the regrowth gap to real July (−0.05 dB against −1.29 dB) and the amplitude and phase scatter gaps, with each radio's phase scatter in the real order (r 0.97 against 0.41). README "Effect on training sets" and "Closest match to the real captures" give the numbers.
- Fixed in the I/Q-path block: the term is now built from the PA input without the burst transient's phase and then given it, as was already done for the phase noise. Before, the transient (applied before the PA on the default route) went into `conj(s)³`, so the term turned by four times the transient's phase against the signal, about 5.5° between preamble and data. Real July 89_433 bursts show no such turn: the twins' preamble-to-data angle of the term read −4.6° against +0.9° on real, and −4 × 1.36° (the generator's mean transient phase, preamble minus data) predicts the gap. The bursts move by −42 dB of the signal. With no transient at all (the dataset builder's `--strip transient`), the output is unchanged. The measured preamble profile is spliced in at every transient level, so a level of 0 still moves. The 2026-11-16 `--iq-path-cubic` output is not reproduced by any option.
- The I/Q-path block's fifth-order pair (the fleet `s5` and `s5_env` and every radio's pair in `data/pa_gain_mod.json`) is turned by −0.51°. It had been calibrated on a round trip made before the fix above; after the fix it read back 0.5° off (`s5` at −16.32° against −16.83° on real July). After the turn the round trip reads `s5` imaginary part −0.0764 and `s5_env` imaginary part +0.0327, against −0.0768 and +0.0335 on real July. The bursts move by about −80 dB of the signal.
- The 89_433 phase-noise curves of all 24 radios, and so the fleet median curve the default uses, are refitted with the I/Q-path term's share taken off the real spectra. They had been fitted to captures that hold that term's tangential part, so with the term as the default the generator added it twice. The share was measured per radio on paired twins (the default against `--gain-step-mod`, with the same random draws), and subtracted from the real spectra before the fit, never more than the real excess at any frequency. In-burst phase-noise ratio at 89_433: round trip 1.020 → 0.984, direct check 1.024 → 0.990. The round-trip value is 0.006 below the 0.99 line set before the refit. Both equal the level the fit gave before the I/Q-path term existed, so the offset is the fit's own and nothing was tuned. Per-radio range (direct check) 0.935–1.129 → 0.946–1.068; 128–256 kHz twin above real by +0.89 → +0.03 dB; 256–500 kHz +2.08 → +1.12 dB, where the I/Q-path term's own over-supply remains. Below 50 kHz the curves move by 0.26 dB or less; the fleet median curve drops 0.4 / 1.4 / 1.9 dB at 100 / 200 / 500 kHz. The other configs' curves are unchanged. `--per-radio-pn` output at 89_433 changes with them. Each entry's `inburst_target` keeps the real measurement, so `analysis_scripts/continuous_pn_roundtrip.py` still compares the default with real captures; `fit_adjustments` in the file records the procedure, which a plain `fit_pn_curve.py` refit would undo.
- A data folder without the `iq_path_cubic` block in `pa_gain_mod.json` now stops the generator at 89_433 with the file's name and the ways round it (the generator's own data folder, copying the block, or `--gain-step-mod`). Before, there was no block to miss.
- `--pa-mod-full` and `--pa-mod-shaped` at 89_433 bring back the gain-step model and say so in the printout, so earlier commands give their earlier output.

### Changed (default output, 89_2400)
- Five radios keep their own phase-noise curve at 89_2400: 30BF779, 30BF795, 30BF7BE, 30ECBC5 and 30ECB71, listed in `data/pn_curves.json` under `own_curve_default`. Every other radio, and every radio at the other configs, stays on the fleet's median curve. The five were chosen on real spectra: their in-burst tail (200–450 kHz) sits above every other radio's in each run checked (six per session, July and later sessions), and their 300 kHz level moves by less than 0.45 dB between the two sessions. The other radios' curves differ by no more than the fit's own spread. Why: twins with own curves for these five trained nets that score 54.8 % on the later real session and 54.6 % on the 40 MS/s session (12 radios, 5 seeds, per run), against 32.4 % and 38.1 % on the fleet curve; own curves for all 24 radios score the same within the seed ranges (55.3 % and 51.9 %) and higher only on held-out July runs. On the 40 MS/s session the gain is the four radios with a fast tail. With the 24 curves shuffled among the radios the nets score 37.5 % and 36.6 %: the radios with a fast tail keep their scores, and a fast curve on a radio with a slow tail costs more than the curves gain, so the fast curves have to sit on the radios that have them. One radio, 30BF796, drops on the later session (40 % to 18 %, seed ranges overlapping; 41 % to 31 % when 30EAE54, enrolled in the later session's weeks, is left out) and not on the 40 MS/s session.
- `--pn-far` at 89_2400 gives these five their own far level from `data/pn_far.json`, as `--per-radio-pn` did; the other radios get the fleet median as before.
- `--per-radio-pn` still gives every radio its own curve. The Python keyword `per_radio_pn` now defaults to `None` (the default above); `False` is the fleet curve for every radio (`--fleet-pn`), `True` every radio's own.
- A data folder whose `pn_curves.json` has no `own_curve_default` gives every radio the fleet curve, the earlier default, without a message.
- Scripts that call the generator with its default for one of the five radios at 89_2400 get the new curve on a rerun; `per_radio_pn=False` gives their earlier output. In the measurement repository these are the scripts that use 30BF779, 30BF795 or 30ECB71 as an example radio and can run at 89_2400: `fit_joint.py`, `pilot_full_chain.py`, `build_generalisation_set.py`, `train_test_split.py`, `real_vs_synth_burst.py`, and in `generalisation_work/` `pa_mod_2400_roundtrip.py`, `burst_fm.py`, `cfo_cyclo.py`, `hist_motion.py`, `hist_spectrum.py`, `width_drive.py`, `width_swing.py`. Scripts whose example radio is another one, such as `temporal_match.py` (30BF7B6), change only when given one of the five. The README figures use 30BF7B6 and do not change.
- In the measurement repository's dataset builder, `--widen pn` keeps its unit (0.9065 dB over the 24 radios) and `--neutralise pn` the same fleet curve. `--population` now draws the 1 kHz level with a spread (0.17 dB over the fleet), and a synthetic radio whose template is one of the five takes that radio's curve shape.

### Added
- `--match-captures` (Python keyword `match_captures=True`): the flags of the README's closest-match table for the config being generated, from one table in the code (`MATCH_CAPTURES`) that `-h` also prints: 89_433 `--pa-quintic --leak-tail-cal --leak-phase`; 89_2400 `--per-radio-pn --pn-far --leak-tail-cal --leak-phase`; 77_433 `--pa-gain77 --leak-tail-cal --leak-phase`; 77_2400 `--pa-gain77 --per-radio-pn --pn-far --leak-tail-cal --leak-phase`; none at 915 MHz. Output is bit for bit that of the explicit flags (IQ, ground truth and profile, checked at all six configs). `--per-radio-transient` was tested at 89_2400 and left out (README).

### Changed (measurement repository's dataset builder, `--widen pa` with the quintic)
- `--widen pa` and `--widen pa_im` take their unit from the cubic without the quintic's shift: the fleet spread of each radio's cubic minus its `pa_b_quintic_shift`, the real and imaginary parts each from their own spread. A `pa` value now gives the same spread with or without `--pa-quintic`. Before, the unit came from the cubic as given, which `--pa-quintic` shifts, so it was 2.31 times as large in the real part and 2.12 times in the imaginary part at 89_433 (1.68 and 1.48 at 89_915). A set built now with the quintic at `pa=0.7` has the real-part spread of the earlier quintic sets built at `pa=0.3` to within 1 %, and an imaginary-part spread 10 % wider, since that equivalence was set on the real part. The draws are the same random numbers scaled, and `pa_mod_amp` and `iq_path_c3` in the ground truth follow the run's cubic. Without the quintic the output is unchanged bit for bit, and `--synsess` and `--population` are unchanged also with it. The hidden option `--old-widen-pa-unit` gives the earlier unit (bursts and ground truth bit for bit) and prints how much larger it is. The manifest records the unit used (`widen_pa_unit`) when `--widen pa` or `pa_im` meets the quintic.

### Changed (output with `--leak-tail-cal`)
- The four `gain_db` constants in `data/leak_tail_cal.json` are refitted under today's defaults, so the twins' null-tail tone reads as on real July again: 89_433 +0.18 → −0.01 dB, 89_2400 +0.72 → +0.49, 77_433 +0.18 → +0.07, 77_2400 kept at +0.26. Tail tone, twin minus real July (fleet median, 24 radios × 20 runs at each radio's July null-tail SNR): before +0.19 / +0.23 / +0.11 / +0.00 dB, after +0.00 / +0.00 / −0.00 / +0.00 dB. `add_dbc` is unchanged. The previous `data/leak_tail_cal.json` (repository history) gives the earlier output.

### Changed (no output change)
- Data folders: the I/Q-path pair turn follows the code, so it is in both `github_generator/data` and the measurement repository's `data_july_bb60`; the phase-noise refit and the leak constants follow the data they were fitted with, so they are in `github_generator/data` only.
- `data/pn_curves.json`: new top-level `own_curve_default`, and `in_burst_measurement` now names the median over each radio's first capture session (it named an older source). The curves are unchanged. `fit_pn_curve.py --write` replaces only `curves`, so it keeps the new key.
- `--iq-path-cubic` is hidden from `-h` and the README option tables. It still works, as above. The Python keyword `iq_path_cubic` now defaults to `None` (the default model); `False` is the gain-step model and `True` asks for the block wherever it is measured.
- README: new "Effect on training sets" table at 89_433; the closest-match row and its numbers re-measured under today's defaults; block 5, the data and parameter tables and the results figures (regenerated with the new default; at 89_433 the synthetic tangential spread is 3.31° against 3.52° real, before 3.16°) follow the new default. The tail-tone numbers there are those after the refit of the four `data/leak_tail_cal.json` constants above.

## 2026-11-16

Default output changes in the samples between bursts only. `--zero-gap` gives the 2026-11-15 output bit for bit (IQ and ground truth checked for the default and for `--pa-mod-full`, `--pa-mod-shaped`, `--pn-far`, `--channel`, `--channel-per-burst`, `--iq-path-cubic` and `--rx-spur`). The ground truth and the profile are unchanged.

### Changed (default output)
- The gap between bursts (25 samples plus the clock drift) is now more null tail: the leakage tone and carrier offset continued on the burst's own phase, through the channel with `--channel`, plus the receiver DC and noise at the burst's level, from a stream of its own so every other random draw is unchanged. Before, these samples were exact zeros before the receive filter, so about 14 samples per gap sat 10–24 dB below the noise. Real captures hold the null tail's noise and tone there: the transmitter loops a 6525-sample file whose last samples are zeros. Checked against real 30BF779 captures (later session, 761 bursts): the power per sample now follows real within about ±0.5 dB through the gap at 89_433 and 77_433, and the tone carries on through it (projection on the continued tone 0.94 at 77_433 and 1.00 at 89_2400, real 0.99 and 0.93, before 0.00; at 89_433 the real tone is too weak to measure). The stored 6500-sample bursts move by −74 to −84 dB of the signal, through the receive filter's side taps.

### Changed (no output change)
- A missing data file now stops the generator with the file's name and folder. Before, a missing ripple, preamble, phase-noise, leakage or gain-89 file made the generator run an older signal chain without saying so. `data/rx_spur.json` is checked only with `--rx-spur`.
- A data file rewritten during a run is read again (the cache follows the file's modification time and size). The taps file is read once per profile instead of three times.
- Each optional block's random stream now has a named tag, so a new block cannot share a stream by accident. Every existing stream is the same as before.
- A burst that the clock drift would push outside the capture now stops with an error. It needs a clock offset of about 1300 ppm over 762 bursts.
- `pyfftw` is an optional, commented-out line in `requirements.txt`; the generator never needed it.
- The data folder, the data-file paths and the receive filters are read when first used instead of at import, so `SG_DATA_DIR` and the `SG_*_FILE` overrides take effect when set after `import synth_dataset`. Builder workers inherit the environment and see the same values. A path a script assigns to the module (`sd.TAPS = ...`, `sd.LOG = ...`) still wins over the environment, and `sd.TAPS`, `sd.RX_FIR` and the rest still read as module attributes. The filters are cached per version of their file and handed out read-only. A missing receive filter now stops the generator at first use with the file's name, where before importing the module failed with `FileNotFoundError`.

## 2026-11-15

Default output unchanged (checked bit for bit against the 2026-11-14 code, 89_433, 3 runs, same thread setting).

### Added
- `--iq-path-cubic` (89_433, opt-in): the gain-89 modulation as the I/Q-path compression product (formerly PA modulation), `κ_j·(c3·conj(s)³ + c3_env·|s|²·conj(s)³) + conj(κ_j)·(s5·s⁵ + s5_env·|s|²·s⁵)` at the PA output, before the ISI taps, with the PA's output gain, `κ_j = −0.945·a·r_j`, with the existing phasor, start phase and per-radio strength `a`. It replaces the gain step, the cubic and tap swings, the in-band swing and the broadband part. Fitted jointly on real July 89_433 bursts (`pa_gain_mod.json` `iq_path_cubic`). Truth: `iq_path_c3_re` / `iq_path_c3_im` = `κ` at the run's first burst. The counter-rotating pair (`s5`, `s5_env`) is per radio (`pair_per_radio`, real July 24 radios × 20 runs × 50 bursts: split-half r 0.96–0.99, real parts carry to the later session r 0.94 / 0.91 and HR 0.99 / 0.96), stored × 1.079 at +1.95° for the generator's measured readback; radios not in the table (`--population`, build-your-own) use the fleet pair 0.2766−0.0735j / −0.1495+0.0311j, calibrated the same way. Truth also gives the pair used: `iq_path_s5_re/_im`, `iq_path_s5_env_re/_im`. Read back per radio on twins (24 radios, 10 and 50 bursts per run), against real July: r +0.999 / +0.982 / +0.996 / +0.982 on the four parts, counter-rotating level r +0.998, fleet s5 re 0.2533 / 0.2548. Over the cycle the per-radio swing of the symbol magnitude width follows real at r 0.94 and of its centre at r 0.95 (0.64 and 0.76 with the fleet pair). The term is built from the PA input without its phase noise and then given the burst's phase noise, as the I/Q paths come before the mixer, so the product turns with the signal. Inert at other configs. The existing `--pa-mod*` flags and truth fields keep their names.
  Checked on 24 twins × 10 runs × 50 bursts (`D:/bursts/iqc_rt5b`) with the same fits as real July, twin / real: K 0.0470 / 0.0468, burst-to-burst deviation explained 95 % on both, per-radio pair r 0.999 / 0.987 / 0.997 / 0.987 on the four parts, counter-rotating level r 0.996. Earlier checks with the uncalibrated fleet pair (24 × 40 runs): data gain line 0.0504 / 0.0515, deviation −24.27 / −24.24 dB, regrowth swing over the cycle 2.15 / 2.17 dB. Building the term before the phase noise brought the once-per-cycle swing of the leftover tangential variance from 29 % to 2.1 % (real 1.5 %) and the twice-per-cycle swing of the leftover radial variance from 22 % to 1.5 % (real 2.8 %). Known gap: the symbol histograms move more than on real. The |symbol| width swings 1.22 % once per modulation cycle against 1.03 % on real. The phase width swings 0.09° against 0.03° once per cycle and 0.16° against 0.06° twice per cycle. Two parts of the real signal are not modelled. Real bursts carry two small parts that turn at twice the modulation rate, each 49 dB below the signal and nearly equal across radios. On real, a small part of the main term also follows the fixed phase pattern of the symbols. Both sit 25 dB below the main term. Not in the closest-match row: `--pa-mod-full --pa-mod-shaped` is closer on the symbol histograms.

### Changed (options and docs only; no output changes)
- `-h` lists the options in four groups (basics, variation, optional blocks, closer match). The options that reproduce earlier versions are hidden but still work (see "Reproducing earlier versions" above).
- Renamed: `--no-pa-mod` → `--no-gain89-mod`, `--pa-77` → `--pa-gain77`, `--leak-cal` → `--leak-tail-cal`. The old spellings are still accepted, and the Python keyword arguments (`pa_mod`, `pa_77`, `leak_cal`) are unchanged.
- "PA modulation" is now "gain-89 modulation (I/Q-path compression product)" in the help, the README and the `--dry-run` printout.
- `--dry-run` no longer names hidden options. It says what is used.
- The README's signal-chain figure is now `figures/signal_chain_flags.png` (`analysis_scripts/fig_signal_chain.py`). It uses the README's block numbers, colours each block by its default parameter source, and shows the options beside the block they act on. The old `figures/signal_chain.png` is no longer referenced.
- README: the closest-match rows drop `--rx-tail-fir` (inert with the shipped data). A new note says those flags are for matching real captures, not for training sets. `--pa-b-scale` is identified as a dataset-builder option. The 915 MHz rate is −2.39 Hz everywhere.

## 2026-11-14

Default output unchanged (checked bit for bit against the f66b1b3 code on the current data, 89_433, 3 runs). Output with `--channel` changes (realisation indices; see Fixed).

### Fixed
- `--channel`: every config of a radio got the same channel realisation in every run, because the channel seed came only from the main random stream, whose state repeats across configs for one `--seed`. A multi-band or two-gain set had perfectly correlated fading across its configs. The radio and config now go into the seed, so each draws its own. No reported result used the hook.
- `--old-leakage` draws the same leakage levels as before 2026-11-12 again (checked: identical `lo_leak_dbc` in the ground truth against commit f66b1b3 with its data, 77_2400, 3 runs). The log keeps the values read +-5 Hz around the x^4 CFO as `lo_leakage_dbc_win5`, and `--old-leakage` reads them. Like every mode, its output since 2026-11-12 still differs through the IQ draws; the f66b1b3 `data/` reproduces it bit for bit. The fallback for a session missing from `lo_leakage.json` reads the current `lo_leakage_dbc`.
- `profile_from_log(channel_per_burst=..., channel_fade=...)` parses strings (`'0'`/`'1'`, `'true'`/`'false'`), so `build_burst_dataset.py --profile-kw channel_per_burst=0` is off. Either flag without `channel` now raises `ValueError` there as well as on the command line. `build_burst_dataset.py --profile-kw` now reads true/false, yes/no and on/off (any case) as booleans for every flag, not only 0/1.

### Added
- With `--channel-per-burst`, the ground truth adds `chan_fade_db_burst`: each generated burst's in-band power change, i.e. its SNR shift under `--channel-fade`. `chan_fade_db` stays the run mean.
- `profile.json` records the bank file a channel run used (`channel.path`), so a run made with `SG_CHANNEL_DIR` traces to its bank.
- README: the `mix` bank, `SG_CHANNEL_DIR`, a channel step in the block list, and a note that data echoes fill the start of the null tail up to the bank's longest delay (151 samples at TDL-A 3000 ns). A null-tail estimator over the whole tail reads up to 20 dB wrong there. Also a note that burst detection on per-burst faded output misses the deep fades (in a 24-radio check, the stored bursts' fades averaged +1.6 to +2.6 dB, against generated fades from about -10 to +5 dB).

## 2026-11-13

Default output unchanged (checked bit for bit with the flag off, 89_433, 3 runs).

### Added
- `--channel NAME` (EXPERIMENTAL): a propagation channel between transmitter and receiver, from a 3GPP TDL tap bank in `data/channels/`. The banks hold TDL-A at 30 to 3000 ns and TDL-D at 30 and 300 ns. They are made with Sionna (`make_channel_bank.py`) and applied with NumPy (`channel_bank.py`), so the generator needs no Sionna or torch.
  - **Where:** in each burst, after the TX leakage and before CFO, RX DC, the sampling clock and noise. The leakage goes through the channel and the receiver's own terms do not. Phase noise stays on the continuous stream. With delay spreads of a few samples or less, the order of the two makes no measurable difference.
  - **Realisations:** one per run by default. `--channel-per-burst` draws a new one every burst (block fading).
  - **Power:** by default each burst's data power is restored after the channel, so the SNR is as set. With `--channel-fade` the noise stays referenced to the power before the channel, so each burst's SNR moves with its channel gain.
  - **Draws:** the realisations come from their own random substream, so switching the channel on moves no other draw.
  - **Ground truth:**
    - `chan_idx`: -1 when per burst.
    - `chan_seed`: the per-burst indices are `channel_bank.pick(bank, default_rng([chan_seed, 3]), n_bursts)`.
    - `chan_gain_db`: the bank's wideband gain.
    - `chan_fade_db`: the in-band power change the bursts actually saw, which can differ from `chan_gain_db` by 1-2 dB. With `--channel-fade` it is the SNR change.
    - `chan_rms_delay_ns`.

    With the channel off these fields are absent.
  - **Reading a channel run back:** the leakage tone goes through the channel, so on a channel run the null-tail SNR and tone level do not read back `snr_db` and `lo_leak_dbc`. The added receiver noise is correct.
  - Checked by session 5e:
    - A unit-tap bank gives output identical to no channel in all four modes.
    - With real banks, every other draw is unchanged.
    - With SNR as set, data power and noise are within 0.001 dB of no channel.
    - With `--channel-fade`, the noise is unchanged and the data power moves by the realised gain.
- `build_burst_dataset.py --profile-kw` now passes non-numeric values as names, e.g. `channel=tdla_300ns`.

## 2026-11-12 (second update)

**Default output changes, through the IQ imbalance draws only** (this holds for the default; see the 2026-11-14 entry for `--old-leakage`). Previous output: `SG_DATA_DIR` pointing at the `data/` of commit f66b1b3 (checked bit for bit, 89_433, 3 runs).

### Changed
- `data/radio_characterisation.json`: IQ amplitude and phase, amp and phase spread (and their kurtosis), and the LO leakage fields (`lo_leakage_dbc`, `lo_leakage_freq_hz`, `lo_leakage_floor_dbc`, `lo_drift_span_hz`) re-estimated for all 14,400 runs. The other fields (CFO, clock, SNR, RX DC, temperatures) are unchanged byte for byte.
  - The characteriser now samples each burst's symbols with an exact fractional delay of the whole burst instead of linear interpolation. Linear interpolation smeared each symbol by an amount that depended on the clock phase. With the TX and RX clocks about 1 ppm apart, that phase wraps several times a second (5.8 Hz at +1.15 ppm), so the per-run estimates cycled with it and read high.
  - Amp spread at 77_433 drops from 2.88 to 2.43 % (fleet median). The run-to-run sd of the IQ estimates falls by up to 20 %: IQ phase at 77_2400 goes from 0.096 to 0.077 deg.
  - The generator draws IQ from these per-run values, so its IQ spread is now correspondingly smaller.
- The log's LO leakage fields still came from the old +-5 Hz search window. The tone sits 3-19 Hz from the CFO at 915 and 2450 MHz, so those values were 7-29 dB too low (median change +27.2 dB at 77_2400, +28.7 at 89_2400, +12.9 at 89_915, +6.0 at 77_915). The default never reads them, because `data/lo_leakage.json` covers every session. Two paths do read `lo_leakage_dbc`: `--old-leakage`, and the fallback for a session missing from `lo_leakage.json`. As shipped on this date, `--old-leakage` therefore no longer reproduced earlier output; fixed 2026-11-14. `lo_drift_span_hz` changed in 5,119 runs and is read only by the figures.

### Checked, no refit needed
- The opt-ins sized against twins built with the previous receive frame (2026-11-11) still match real July in the new frame (24 radios, 20 runs per radio):
  - `--pa-77`: cubic within 0.2 radio sd at 77_433 and 77_2400.
  - `--leak-cal`: tail tone -0.03 / -0.05 / +0.06 / +0.18 dB at 89_433 / 89_2400 / 77_433 / 77_2400.
  - `--leak-phase`: fleet offset under 1.2 deg, per-radio r 0.98-1.00.
  - `--pn-far`: 0.75-1.6 MHz tangential residual -0.09 dB, against -0.43 dB in the previous frame.
- `--pa-quintic` at 89_433 needs no refit either. Like the 89_915 entries, it stores differences inside the raw-capture fit.
- At 89_2400 the residual above 1.6 MHz now reads 1.0 dB above real (-0.12 dB before). This is the default receive frame, not `--pn-far`, whose range ends at 1.5 MHz.
- `--pa-b-scale` for the 433 recipe, read with the burst features against the mean of real July runs 21-100: the cubic still reads 0.0056 low at scale 1.0 (0.93 radio sd), so about 1.03. The 2026-11-11 read against one real run with the same payload gave 1.014. The value is left to dev-session scoring; the README now gives both.

### Figures
- Redrawn from the current data and generator:
  - `results_30BF7B6_{psd,constellation,deviation}.png` (`--per-radio-nuisance`). 89_433 tangential spread is 3.16 deg synthetic against 3.52 real.
  - `A4s_radio_population_bars_core.png`, which now has the correct leakage and spread rows.
  - `A4s_session_replication_z_core.png`.
  - `A4s_input_distributions_30BF779_{77,89}_433.png`.
- Not redrawn: `A4s_fitted_blocks_dist_30BF779_89_433.png` and `data/fitted_blocks_30BF779_89_433.npz`. They use the later session's own taps (`repeat_taps.json`), still fitted in the previous receive frame.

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

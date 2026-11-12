# Synthetic RF Fingerprint Generator

**Note: Claude (Anthropic) assisted with coding, analysis, and documentation formatting. Measurements, modeling, and validation are original author work.**

Generates synthetic SRRC-QPSK captures in SigMF format from measured profiles of 24 real USRP B210 transmitters. Hardware impairments are fitted from real captures. By default only the device-fixed ones stay per radio; everything else is drawn from the whole fleet on every run. Output matches the real capture layout, so the same analysis code reads real and synthetic data.

Sample dataset (full set pending a storage solution): https://drive.google.com/drive/folders/1A3LalT3Ojt_YU07PwynkjhlF8aStcJZV?usp=sharing

## Install

```bash
pip install -r requirements.txt
```

Python 3.10+ (tested on 3.13.5). The generator needs only `numpy` and `scipy`; the notebooks also need `matplotlib` and `notebook`. `pyfftw` is needed only for the `'fft'` method of `add_symbol_clock_phase` in `PA_modelling_with_GMP/`, which the generator does not use.

## Tutorials

1. **`getting_started.ipynb`** — generate from a real device profile: fixed vs. varying parameters, constellations, writing a dataset. Under a minute.
2. **`build_your_own_radio.ipynb`** — build a transmitter by hand, for sweeps, controlled fleets and stress cases.
3. **`estimators.ipynb`** — the reverse: recover each impairment from a capture and score it against the injected truth.
4. **`paper_figures.ipynb`** — reproduce the paper's measurement figures. Under a minute.
5. **`wifi_reconstruction.ipynb`** — rebuild a real 802.11g capture block by block from fitted impairments.

The figure scripts in `analysis_scripts/` also run on their own; `fig_wifi_reconstruction.py` is the one no notebook calls.

## Quickstart

```bash
# preview the profile and variation spec
python synth_dataset.py --radio 30BF7B6 --config 77_433 --dry-run

# generate 2 runs of 6 bursts
python synth_dataset.py --radio 30BF7B6 --config 77_433 --runs 2 --bursts 6 --out ./out
```

`--config` is `<gain>_<band MHz>`: gain 77 or 89, band 433, 915 or 2400.

| Flag | Effect |
| :--- | :--- |
| `--rx-spur` | Add the BB60 receiver's phase spur, which real captures carry (off by default). |
| `--snr-drop-db X` | How far below the fleet's lowest measured SNR the per-run SNR reaches (default 10 dB). |
| `--per-radio-nuisance` | Previous variation: every impairment at this radio's own measured spread. |
| `--gate-pa-2400` | Previous PA at gain 89, 2400 MHz: cubic switched off. |
| `--full-transient` | Previous burst transient: each radio's own complex cubic. |
| `--raw-taps` | Previous ISI: each radio's own two fitted taps. |
| `--bb60-passband` | The full elliptic BB60 response for the signal, passband rise included, whatever the fits were made with (the 2026-10-04 opt-out). |
| `--random-pa-mod-phase` | Previous gain-89 PA modulation: a uniform random start phase per run. |
| `--old-pa-mod-swing` | Previous gain-89 PA modulation: only the PA cubic swings, the ISI taps stay fixed. |
| `--old-pa-mod-depth` | Previous gain-89 PA modulation depth: the swing at the size of its cubic and tap projection. |
| `--no-pa-mod-2400` | Previous 89_2400: no PA modulation. |
| `--fleet-pa-mod-size` | Previous 89_433 PA modulation strength: the fleet's, the same for every radio. |
| `--pa-mod-full` | Opt-in. The full measured PA modulation: adds an in-band-only cubic swing and a broadband part at gain 89, and the modulation at gain 77 (block 5). |
| `--pa-mod-shaped` | Opt-in (89_433). `--pa-mod-full` with the broadband part drawn with its measured spectrum and envelope dependence (block 5). |
| `--pa-quintic` | Opt-in (89_433, 89_915). Each radio's measured quintic term on top of the cubic (block 4). |
| `--pa-77` | Opt-in (gain 77). Each radio's small measured cubic in place of 0 (block 4). |
| `--pn-far` | Opt-in (2400 MHz). Phase noise from 0.5 to 1.5 MHz, above the curve's end (block 3). |
| `--leak-cal` | Opt-in (433 and 2400 MHz). Leakage injected so the null-tail tone reads as on real captures (block 9). |
| `--leak-phase` | Opt-in (433 and 2400 MHz). The leakage angle relative to the signal drawn around each radio's measured value, in place of uniform (block 9). |
| `--rx-tail-fir` | Opt-in. Receiver noise shaped to the real null-tail spectrum; the signal keeps its filter (block 15). With the shipped data the noise goes through it already. |
| `--per-radio-transient` | Previous burst transient level: each radio's own, fixed. |
| `--per-radio-pn` | Previous phase-noise curve: each radio's own. |
| `--per-burst-pn` | Previous phase-noise model: an independent draw per burst. |
| `--cubic-preamble` | Previous burst transient: the fitted cubic extrapolated over the preamble. |
| `--no-pa-clean` | Previous PA fit (joint least squares). |
| `--no-pa-mod` | Leave out the gain-89 PA modulation. |
| `--old-leakage` | Previous TX LO leakage and carrier offset. |

The opt-out flags reproduce earlier output bit for bit; [`CHANGELOG.md`](CHANGELOG.md) says which flag goes with which version.

### Closest match to the real captures

The opt-in flags close the per-radio gaps between generated and real radios, measured with the same burst features on both (spectral regrowth, tail tone, PA cubic, amplitude and phase scatter). Per config:

| Config | Flags |
| :--- | :--- |
| 89_433 | `--pa-quintic --pa-mod-full --pa-mod-shaped --leak-cal --leak-phase --rx-tail-fir` |
| 89_2400 | `--per-radio-pn --pn-far --leak-cal --leak-phase --rx-tail-fir` |
| 77_433 | `--pa-77 --leak-cal --leak-phase --rx-tail-fir` |
| 77_2400 | `--pa-77 --per-radio-pn --pn-far --leak-cal --leak-phase --rx-tail-fir` |

With these, generated radios keep the real radios' order (r 0.95–1.00 for the PA cubic and the regrowth). At 89_433 the regrowth gap drops from −1.15 dB to −0.12 dB and the amplitude scatter gap from −2.3 % to −0.1 %. At 89_2400 the regrowth order goes from r 0.37 to 1.00. The tail tone gap goes from −0.29 dB (433) and −0.69 dB (2400) to under 0.1 dB. The leakage angle per radio matches July within 2° (r 0.99–1.00).

### Fingerprint-only variation (default)

Impairments that keep a radio's identity when it is re-captured weeks later stay per radio. The rest are shared by the fleet or drawn from it on every run.

| Per radio (fingerprint) | Drawn from the fleet each run |
| :--- | :--- |
| Carrier and clock offset, spread widened by the in-session drift | ISI shift (`isi_shift_khz`) |
| TX LO leakage | IQ imbalance |
| PA cubic | Receiver DC |
| | SNR, down to 10 dB below the fleet's lowest |
| | Burst-transient level (`transient_level_deg`) |
| | Phase-noise curve: the fleet's median, the same for every radio |

### Output layout

```text
out/77_433/
  profile.json              # device profile and variation spec
  ground_truth.json         # exact per-run values of every varying parameter
  run_001/valid/
    *_tx_*.sigmf-data/meta  # transmitted waveform
    capture_*_combined.*    # synthetic receive capture
```

`ground_truth.json` lets you score an estimator against the injected value.

## Signal chain

<p align="center"><img src="figures/signal_chain.png" width="520" alt="Signal chain: transmit path (burst transient, phase noise, PA, PA modulation, ISI, band ripple, IQ imbalance, TX leakage) then receive path (CFO, RX DC, sampling clock, AWGN, BB60 filter, post-filter floor)"></p>

Fitted blocks are held fixed per radio; measured blocks are redrawn each run; constant blocks belong to the receiver. The figure shows the per-radio spec (`--per-radio-nuisance`); by default the ISI taps, IQ imbalance, receiver DC, SNR, transient level and phase-noise curve come from the fleet instead (see Quickstart). Not drawn: the gain-89 PA modulation (inside the PA), the measured preamble transient (inside the burst transient), the leakage tone's small offset from the CFO, and the receiver spur (`--rx-spur`).

### Block models

In the order the generator applies them. The signal is rescaled to unit power over the data portion before the PA and again before the IQ block. "Per radio", "fleet" and "per run" refer to the default (fingerprint-only) settings.

1. **Burst.** 100 preamble symbols (the same in every burst), 1000 QPSK data symbols (drawn per run) and 200 null symbols, shaped by a square-root raised-cosine pulse (β = 0.35, 10-symbol span) at 5 samples per symbol, 5 Msps.
2. **Burst transient.** `x·g(t)` with `g(t) = 1 + L·(s₁t + s₂t² + s₃t³)`, `t` = sample index / burst length. `s₁..s₃` are complex and shared by the fleet, scaled to 1° rms phase over the data portion; `L` is the level in degrees, drawn per run. Over the preamble the measured fleet phase profile replaces the cubic.
3. **Phase noise.** `x·exp(jφ(t))`. `φ` is one Gaussian process per run with spectrum `S_φ(f)` given at 19 frequencies from 1.5 Hz to 500 kHz (log-log interpolation), so the bursts of a run share the slow wander. One curve per config, the fleet's median. The curve is drawn at the symbol rate, so it carries nothing above 500 kHz. `--pn-far` adds a flat level from 0.5 to 1.5 MHz, drawn per burst at the sample rate: about −111 dB(rad²/Hz), and about −101 dB for 30BF779, 30BF795 and 30BF7BE (each radio's own with `--per-radio-pn`, else the fleet median).
4. **PA.** `y = u + b·u·|u|²`, `b` complex and per radio: `Re b < 0` is compression, `Im b` is AM/PM. Used at gain 89; at gain 77 the fit does not support it and `b = 0`. `--pa-77` uses each radio's small measured cubic at gain 77 instead; it differs per radio and carries to later sessions. `--pa-quintic` (89_433, 89_915) adds `b₅·u·|u|⁴` per radio, with the cubic moved to the joint fit. At 915 the quintic has the opposite sign (fleet b₅ −0.025, against +0.012 at 433).
5. **Gain-89 PA modulation.** A phasor `r_j = exp(j(2π·f_m·t_j + φ₀))` per burst, `t_j` the burst's start time, `f_m` = −2.15 Hz (433 MHz), −2.39 Hz (915 MHz) or −4.77 Hz (2400 MHz), `φ₀` drawn per run around the measured start phase. On the data portion of burst `j`: the cubic becomes `b + d·β·r_j`, the ISI taps `c + d·γ·r_j`, and the gain `1 + a·r_j`. `a`, `β`, `γ` and the depth `d` are measured and shared by the fleet. At 433 MHz the gain step is per radio: `a = k·|b|`, with `k` a fleet constant per unit of the radio's own cubic. On real captures the modulation is proportionally stronger on radios with a more compressed PA, and its strength identifies a radio in a later capture session. On real captures only about 25 % (40 % at 915 MHz) of the swing has the cubic's shape. `--pa-mod-full` adds the rest. First, the cubic swing again at depth `e`, filtered to the signal band (the SRRC spectrum), so the symbols swing as much as real without changing the regrowth. Second, a broadband part: the whole burst times `(1 + m[n]·r_j)`, with `m` a white pattern drawn once per run at a measured rms on the preamble and on the data. The same modulation is present at gain 77, at the band's rate, about 0.1-0.2 % in gain. `--pa-mod-full` also turns it on there (gain step, cubic and tap swing, broadband part). `--pa-mod-shaped` (89_433) replaces the white broadband pattern with the one measured on real captures: an additive pattern `e[n]·r_j`, drawn once per run, that peaks at the band edges (±0.7 MHz), is gone by ±1.8 MHz and scales with the signal envelope. Its rms is 0.254·|b| on the data and 0.387·|b| on the preamble.
6. **ISI (linear response after the PA).** `y[n] = w[n] + Σ c_d·w[n − 5d]` over `d = −1, +1` symbols, with `c_d = A_d·exp(j2π·d·Δf·T)`, `T` = 1 µs. `A_d` is the fleet response (two complex taps per config); `Δf` is `isi_shift_khz`, drawn per run.
7. **Band ripple.** Convolution with a 301-tap complex FIR, one per config, shared by the fleet.
8. **IQ imbalance.** `I′ = g_I·I`, `Q′ = g_Q·(I·sin φ + Q·cos φ)`, with `g_I = 10^(a/40)`, `g_Q = 10^(−a/40)`, then rescaled to the same power. `a` is `iq_amp_db` and `φ` is `iq_phase_deg`, both drawn per run from the fleet.
9. **TX LO leakage.** `+ 10^(ℓ/20)·exp(j(θ + 2π·f_o·t))`, added before the carrier offset, so the tone sits `f_o` from it. `ℓ` (dBc) is per radio and drawn per run; `f_o` is a fleet constant per band (−0.54, −0.60, −1.19 Hz); `θ` is uniform per run. On real captures `θ`, measured against the signal at the run's first burst, is a fixed value per radio: it carries from July to the later session (circular r 0.83, 0.68, 0.83, 0.42 at 89_433, 89_2400, 77_433, 77_2400) and wanders 6–17° run to run, against 20–43° between radios. `--leak-phase` draws `θ` per run from a Gaussian around each radio's value, with its measured spread. The centres are the real angles minus the generator's own offset (3–10°, the same for every radio), measured on twins built with `θ` = 0. On this receiver DC sits 15–23 dB below the leakage, and its phase stays uniform per run: it is added after the channel. On real captures the null-tail tone reads 0.2–0.7 dB above the table level, plus a fixed part near −72 dBc (−59 dBc at 77_2400). `--leak-cal` injects that level, so the tone reads as on real captures.
10. **Carrier offset.** `×exp(j(2π·ε·f_c·t + φ))`, phase continuous across the bursts of a run. `ε` (ppm) is per radio and drawn per run.
11. **Receiver DC.** `+ D·exp(jθ)`, `D` relative to the data-portion rms, drawn per run from the fleet.
12. **Sampling clock.** Burst `j` is delayed by `τ₀ − ε_c·10⁻⁶·6525·j` samples (6525 = burst spacing). `ε_c` is the clock offset in ppm, tied to the carrier offset; `τ₀` is uniform in ±0.5 sample. The whole-sample part moves the burst, the rest is a 25-tap fractional-delay filter.
13. **Noise.** Complex white Gaussian noise. `snr_db` is the data-portion power over the null-tail power (noise, leakage and DC together) after the receive filter, drawn per run.
14. **Receiver spur** (`--rx-spur` only). `×exp(jψ(n))`, `ψ(n) = Σ a_h·sin(2π·h·n/1168 + θ_h)` over `h = 1, 2`, `n` counted from the start of the capture (4.28 kHz and its second harmonic).
15. **Receive filter.** A 601-tap zero-phase FIR fitted to the real null-tail noise spectrum, applied once over the whole capture to signal and noise: flat to 1.7 MHz, then −1.7 dB at 1.80 MHz, −8.4 dB at 1.90 MHz, −24.8 dB at 2.00 MHz, −63 dB at 2.10 MHz, and the BB60C's ~−75 dB stopband beyond 2.15 MHz. The fitted blocks were measured with this filter at the end of their forward model (`"_fit_rx": "tail"` in the ripple file). The generator picks the filter the data folder's fits were made with: data fitted with the elliptic's passband rise divided out of the captures (`_bb60_equalised`, the 2026-10-04 data) get the elliptic response itself, which rises +0.42 dB at 500 kHz. That rise is the elliptic's 1 dB equal ripple and does not appear in real captures.
16. **Post-filter floor.** White noise 45 dB below the in-band noise, present only while a burst is being transmitted.

| Data file | What it sets |
| :--- | :--- |
| `data/radio_characterisation.json` | Per-run measurements (clock, IQ, SNR, ...) that set each parameter's centre and spread. Each radio's first capture session, as for every fit. |
| `data/isi_taps.json` | Per radio/config: ISI taps, PA cubic and burst transient. |
| `data/srrc_ripple_per_config.json` | Common-mode band ripple, one FIR per config. |
| `data/pn_curves.json` | Phase noise: one curve per radio/config (1.5 Hz–500 kHz), drawn as one process per run. By default every radio uses the fleet's median curve. |
| `data/srrc_preamble_transient.json` | Measured burst transient over the preamble, per config. |
| `data/pa_gain_mod.json` | Gain-89 PA modulation, fleet-wide, with the measured broadband shape for `--pa-mod-shaped`. |
| `data/lo_leakage.json` | TX LO leakage level and precise carrier offset, per run. |
| `data/rx_spur.json` | Receiver phase spur, used only with `--rx-spur`. |
| `data/bb60_rx_fir_5msps_n10.npy` | BB60C anti-alias response, an order-10 elliptic fitted to the measured one; its stopband sets the receive filters' stopband. |
| `data/bb60_rx_fir_tail_5msps.npy` | Receive filter fitted to the real null-tail spectrum. The shipped fits were made with it, so signal and noise go through it. |
| `data/pa_quintic.json` | Per-radio quintic at 89_433 and 89_915, and the cubic shift of the joint fit, used only with `--pa-quintic`. |
| `data/pa_77.json` | Per-radio cubic at gain 77, used only with `--pa-77`. |
| `data/pn_far.json` | Phase-noise level from 0.5 to 1.5 MHz per radio at 2400 MHz, used only with `--pn-far`. |
| `data/leak_tail_cal.json` | Leakage gain and fixed tone part per config, used only with `--leak-cal`. |
| `data/leak_phase.json` | Leakage angle per radio at 433 and 2400 MHz (centre and run-to-run spread), used only with `--leak-phase`. |
| `data/repeat_log.json`, `data/fitted_blocks_30BF779_89_433.npz` | Data for the cross-session and fidelity figures. |

Each fitted file records the measurements it came from and how. `rx_spur.py` estimates, removes or adds the receiver spur on any capture.

### Parameter count

Real-valued numbers, default settings.

**Per radio and config (9):**

| Block | Parameters |
| :--- | :--- |
| PA cubic *b* (complex) | 2 |
| Carrier offset: centre and run-to-run spread | 2 |
| Clock offset from the carrier offset | 1 |
| TX LO leakage: centre, spread, bounds | 4 (8 where a two-state mixture is used) |

The shipped data has 144 radio/config profiles (24 radios), so about 1,300 per-radio numbers. `--per-radio-pn`, `--per-radio-transient` and `--per-radio-nuisance` add each radio's own phase-noise curve (19), transient level (1) and ISI shift (1). `--pa-quintic` and `--pa-77` add a complex PA term per radio (2), `--pn-far` a phase-noise level (1), and `--leak-phase` the leakage angle and its spread (2).

**Shared by all radios, per config:**

| Block | Parameters |
| :--- | :--- |
| Band ripple | 48 (24 complex frequency bins, applied as a 301-tap FIR) |
| Phase-noise curve (fleet median) | 19 (levels at 1.5 Hz–500 kHz) |
| Burst-transient shape (complex cubic), and the level's mean and spread | 6 + 2 |
| Post-PA response: two fixed taps at ±1 symbol, slid in frequency by `isi_shift_khz` | 4 |
| Preamble transient profile | 10 |
| Gain-89 PA modulation | 11 (rate, gain step, complex cubic swing, two complex tap swings, swing depth, start phase and its spread); 3 more with `--pa-mod-full` (in-band depth, broadband rms on the preamble and on the data) |
| Leakage tone offset from the carrier | 1 per band |
| Fleet pools: IQ imbalance, receiver DC | 3 × 101 quantiles |
| SNR range, carrier drift, ISI shift spread | 4 |
| Receiver spur (`--rx-spur` only) | 4 |

The BB60C anti-alias filter is a measured receiver response.

With `--per-radio-nuisance`, each radio/config also carries its own IQ imbalance (4), SNR (2), receiver DC (1) and carrier-offset memory (1), while the fleet pools and SNR range are not used.

## Results

One radio, 30BF7B6, in all six configurations: a real capture from the session its fits come from, against the generator's output for that radio (`--per-radio-nuisance`, so SNR and the other nuisance terms are the radio's own), demodulated the same way, with the receiver spur removed from the real capture.

**Spectrum.** The in-band shape, the noise floor and, at gain 89 (433 and 915 MHz), the PA's spectral regrowth all line up.

<p align="center"><img src="figures/results_30BF7B6_psd.png" width="760" alt="30BF7B6 power spectrum, real against synthetic, six configurations"></p>

**Constellation.** The synthetic clusters reproduce the real shapes, including the elongated gain-89 clusters.

<p align="center"><img src="figures/results_30BF7B6_constellation.png" width="760" alt="30BF7B6 (+,+) constellation cluster, real against synthetic, six configurations"></p>

**Per-symbol deviation.** The tangential and radial spreads are within about 12 % of real in every configuration. The synthetic constellation is slightly tighter in most of them, most at 89 / 433 MHz (3.1° against 3.5° tangential), which is the gain-89 shortfall under Known limitations.

<p align="center"><img src="figures/results_30BF7B6_deviation.png" width="760" alt="30BF7B6 per-symbol tangential deviation, real against synthetic, six configurations"></p>

The figure comes from `analysis_scripts/fig_readme_results.py` in the measurement repository; the real captures are not shipped.

## Variation kinds

Each parameter in the variation spec has a `kind`:

| Kind | Redrawn each run as |
| :--- | :--- |
| `fixed` | Not redrawn: held at the profile value. |
| `derived` | Tied to another parameter (the sampling clock follows the reference oscillator). |
| `uniform` | Uniform over a range (phases, sampling-grid offset). |
| `gauss` | Gaussian at the measured spread, optionally bounded. |
| `gauss_u` | Gaussian from one uniform draw, so it can replace a `uniform` without moving later draws; `wrap` keeps an angle in [0, 2π) (the leakage angle with `--leak-phase`). |
| `ar1` | Gaussian that wanders across runs (memory set by `phi`). |
| `mixture` | Gaussian mixture (e.g. TX LO leakage in gain-89 sessions with two states). |
| `quantile` | Empirical distribution given by its percentiles (the fleet's IQ imbalance and receiver DC). |
| `pool` | One of a list of fitted vectors (the fleet's ISI tap sets). |
| `scipy` | Any `scipy.stats` distribution, by name. |

## Known limitations

- **Bursts are slightly too clean.** The burst-to-burst deviation is 0.5–1 dB below real at gain 77 and 1–2.5 dB at gain 89, and the gain-89 AM/AM droop is off by 0.2–0.35 dB. Within a run the per-symbol spread is about 8–9 % narrower than real throughout the gain-89 modulation cycle. The default's wider SNR range masks the burst-to-burst part. At 89_433, `--pa-mod-shaped --pa-quintic` closes the amplitude scatter gap (−0.1 %); the phase scatter stays about 0.3° high.
- **The 89_433 cubic reads 0.0056 low.** With the closest-match flags, every radio's cubic reads about 1 radio sd below real in the burst features. Scaling `b` by 1.025 removes that, and the regrowth then reads 0.2 dB high.
- **In-burst frequency pull is not modelled.** While transmitting data, real radios sit about 7 ppb below their long-term frequency.
- **Phase noise above ~200 kHz** is below the thermal noise at 2400 MHz and on some 89_433 radios, so there the curve is set by the total in-burst variance and a no-rise constraint. Above 500 kHz the curve carries nothing; `--pn-far` adds the measured level at 2400 MHz.
- **Session-to-session change is not modelled.** Every profile comes from each radio's first capture session. Real radios drift between sessions (carrier offset, leakage, PA), and the carrier offset shift is shared across bands.
- **The leakage phase is random per run by default.** On real captures it is a fixed value per radio; `--leak-phase` sets it at 433 and 2400 MHz. 915 MHz has no measured angles yet and stays uniform.
- **A few profiles carry wideband tangential noise that is not LO phase noise** (30BF7C1/89_433, and milder 30ECB71/89_915); one curve reproduces 0.82–0.90× of it.
- **ISI is three fixed taps**, so amplitude states are slightly sharper than on real hardware.
- **Two-state leakage at gain 89** is fitted as a mixture; its mechanism is unresolved.
- **`clock_phase_mean_samp`** in the log is a wrapping artifact.

## Bundled library

`PA_modelling_with_GMP/cel_signal_gen_lib` is a trimmed copy of the impairment and filter-design library.

**Licensing:** `core/filter_design.py` includes SRRC design code by Matt @ WaveWalkerDSP.com (Copyright 2021), released under the MIT license. This notice must be retained in any redistribution.

## Update log

See [`CHANGELOG.md`](CHANGELOG.md).

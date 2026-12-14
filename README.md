# Synthetic RF Fingerprint Generator

**Note: Claude (Anthropic) assisted with coding, analysis, and documentation formatting. Measurements, modeling, and validation are original author work.**

A measured digital twin of 24 USRP B210 transmitters. It generates synthetic SRRC-QPSK captures in SigMF format, with ground truth, from profiles fitted to real recordings of each radio, made over a cable with a 10 dB inline attenuator into a BB60C receiver.

Each block is checked against those recordings, and each impairment is marked as device-fixed or session-dependent: by default only the device-fixed ones stay per radio, and everything else is drawn from the whole fleet on every run. Output matches the real capture layout, so the same analysis code reads real and synthetic data. You can also build your own radios and fleets from the same blocks (`build_your_own_radio.ipynb`).

Sample dataset (optional; the generator runs without it; full set pending a storage solution): https://drive.google.com/drive/folders/1A3LalT3Ojt_YU07PwynkjhlF8aStcJZV?usp=sharing

## Where to find what

| Page | Content |
| :--- | :--- |
| This page | Install, quickstart, the signal chain in brief, results, known limitations. |
| [`docs/options.md`](docs/options.md) | Every command-line option. |
| [`docs/signal_chain.md`](docs/signal_chain.md) | The model of each block, the data files, the parameter count and the variation kinds. |
| [`docs/transmitter_frame.md`](docs/transmitter_frame.md) | Why the LO leak, the IQ image and the gain-89 swing turn at one, two and four times the same rate. |
| [`docs/training_sets.md`](docs/training_sets.md) | Which options bring the twins closest to real captures, and what they do to networks trained on twins. |
| [`classifier_repro/README.md`](classifier_repro/README.md) | The setup, limits, files and steps behind the radio identification table. |
| [`analysis_scripts/README.md`](analysis_scripts/README.md) | Which analysis scripts run in a clone, and the four that need the raw captures. |
| [`CHANGELOG.md`](CHANGELOG.md) | Update log, and the options that reproduce earlier versions. |

## Install

```bash
pip install -r requirements.txt
```

Python 3.10+ (tested on 3.13.5). The generator needs only `numpy` and `scipy`; the notebooks also need `matplotlib` and `notebook`. `pyfftw` is needed only for the `'fft'` method of `add_symbol_clock_phase` in `PA_modelling_with_GMP/`, which the generator does not use, so `requirements.txt` lists it as an optional, commented-out line.

## Quickstart

```bash
# preview the profile and variation spec
python synth_dataset.py --radio 30BF7B6 --config 77_433 --dry-run

# generate 2 runs of 6 bursts
python synth_dataset.py --radio 30BF7B6 --config 77_433 --runs 2 --bursts 6 --out ./out
```

`--config` is `<gain>_<band MHz>`: gain 77 or 89, band 433, 915 or 2400. `python synth_dataset.py --list-radios` lists the radios and their configs.

One `--seed` gives every radio the same carrier phase, sampling offset and SNR (with `--no-match-captures` also the leak angle and IQ imbalance), so give each radio of a set its own seed.

`--dry-run` prints the profile and variation spec and writes nothing; a normal run prints a short summary. The other options come in three groups. `python synth_dataset.py -h` lists the first two and `--match-captures`; `--help-advanced` lists every option. [`docs/options.md`](docs/options.md) describes each option.

| Group | What it changes | Options |
| :--- | :--- | :--- |
| Variation | What is per radio and what is drawn from the fleet. | `--per-radio-nuisance`, `--per-radio-pn`, `--per-radio-transient`, `--snr-drop-db` |
| Optional blocks | Blocks to turn off, or to add where they are off by default. | `--no-gain89-mod`, `--rx-spur`, `--channel`, `--channel-per-burst`, `--channel-fade` |
| Closer match to real captures | On by default since 2026-12-09 (the match set): each brings one block closer to the real radios. | A plain run takes the config's set, as `--match-captures` did; `--no-match-captures` gives the chain without them, the default before. |

### Output layout

```text
out/30BF7B6/77_433/
  profile.json              # device profile and variation spec
  ground_truth.json         # exact per-run values of every varying parameter
  run_001/valid/
    *_tx_*.sigmf-data/meta  # transmitted waveform
    capture_*_combined.*    # synthetic receive capture
```

`ground_truth.json` lets you score an estimator against the injected value. `pn_tangential_deg` in `ground_truth.json` is a diagnostic of the profile and is not injected.

A relative `--out` is taken from the folder the command is run from. Each radio gets its own folder under `--out`, so one `--out` holds a set of radios; writing the same radio and config into it twice stops.

To load the quick start's output:

```python
import json
from pathlib import Path

import numpy as np
import synth_dataset as sd                       # run from the repository folder

d = Path("out/30BF7B6/77_433")                   # the quick start's output
cap = next((d / "run_001" / "valid").glob("capture_*.sigmf-data"))
x = np.fromfile(cap, dtype=np.complex64)         # complex64 at sd.FS samples/s (5 MS/s)
n = x.size // sd.BURST_SPACING                   # one slot of BURST_SPACING samples per burst
bursts = x[:n * sd.BURST_SPACING].reshape(n, sd.BURST_SPACING)[:, :sd.BURST_LEN]
# burst j starts near j * BURST_SPACING; the clock offset moves it, by up to about 12 samples at burst 762
truth = json.loads((d / "ground_truth.json").read_text())      # one dict per run
prof = json.loads((d / "profile.json").read_text())["profile"]  # the radio and config are recorded here
print(prof["radio"], prof["config"], bursts.shape, truth[0]["snr_db"])
```

- **Run**: one capture file, holding bursts of one radio at one config with one draw of the run-level parameters. The real campaign recorded 100 runs per radio and config.
- **Burst**: 100 preamble, 1000 QPSK data and 200 null symbols at 5 samples per symbol, 6500 samples, repeated every 6525 samples.
- **Gain 77 and 89**: the B210's transmit gain in dB. At 89 the PA compresses and the gain-89 modulation appears; at 77 the PA is taken as linear (`b` = 0).

## Tutorials

1. **`getting_started.ipynb`** — generate from a real device profile: fixed vs. varying parameters, constellations, writing a dataset. Under a minute.
2. **`build_your_own_radio.ipynb`** — build a transmitter by hand, for sweeps, controlled fleets and stress cases.
3. **`estimators.ipynb`** — the reverse: recover each impairment from a capture and score it against the injected truth.
4. **`paper_figures.ipynb`** — reproduce the paper's measurement figures. Under a minute.
5. **`wifi_reconstruction.ipynb`** — rebuild a real 802.11g capture block by block from fitted impairments.

The figure scripts in `analysis_scripts/` also run on their own; `fig_wifi_reconstruction.py` is the one no notebook calls. [`analysis_scripts/README.md`](analysis_scripts/README.md) says which scripts run in a clone.

[`examples/labelled_bursts.py`](examples/labelled_bursts.py) is an example for machine-learning users: labelled bursts of several radios, each with its own seed, with the PA and phase-noise spread widened, in the format `classifier_repro/` reads. It is not the recipe behind the radio-identification table below.

[`examples/multi_session_bursts.py`](examples/multi_session_bursts.py) makes synthetic radios over several capture sessions, for multi-session training: by default 50 radios × 2 sessions × 150 runs × 150 bursts (about 118 GB) at one of 89_433, 89_915, 77_433 and 77_915, the same radios at each. The carrier offset is drawn per run and the fingerprints move between sessions by the amounts measured between two real sessions. `--tiny` runs in seconds; `--dry-run` prints the sizes, the fleet's fingerprint statistics, the radios at risk of the IQ fallback and the free space. `--capture-runs` makes each run a whole capture of 762 bursts and keeps its bursts spread over it, as the measured sets do, so the leak turns over a run as in the captures; at 433 MHz it also draws the leak's start angle from the measured radios. Its captures are built by `fast_run.py`, the same chain from a few run waveforms (its docstring states each difference from the generator's own run, the largest -78 dB of the burst); a run takes about 1 s on one core. Each radio has one IQ image at the size measured on the real radios (about -65 dB at 89_433), the same in every session; `--no-measured-image` restores the IQ draw of before 2026-12-14 (-43 to -45 dB, redrawn per session).

## Signal chain

<p align="center"><img src="figures/signal_chain_flags.png" width="900" alt="Signal chain in block order, as the default (the match set) runs it: transmit path (burst, IQ image, burst transient, phase noise, TX LO leak, PA, gain-89 swing, ISI, band ripple), then the optional channel and the receive path (carrier offset, receiver DC off by default, sampling clock, noise, receiver spur, receive filter, post-filter floor), each block coloured by where its parameters come from, with the options that act on it"></p>

Blocks are numbered in the order the generator applies them and coloured by where their parameters come from by default: per radio, drawn from the fleet each run, fixed for the fleet, or the receiver's. Dashed blocks are off unless their option is given. The options beside a block are the ones that act on it. In the default (the match set) the IQ image, the LO leak and the gain-89 swing are terms of the transmitter's I/Q frame that turn against the data with one clock ([`docs/transmitter_frame.md`](docs/transmitter_frame.md)), and the receiver adds no DC; the note under the figure says what `--no-match-captures` gives. [`docs/signal_chain.md`](docs/signal_chain.md) gives the model of each block. Since 2026-12-06 the IQ block sits at the modulator and the leak enters the PA with the burst; `--iq-after-pa --leak-after-pa` give the earlier order.

### Fingerprint-only variation (default)

Impairments that keep a radio's identity when it is re-captured weeks later stay per radio. The rest are shared by the fleet or drawn from it on every run. With the match set (the default); "where the lattice runs" is every config but 77_2400:

| Per radio (fingerprint) | Drawn from the fleet each run |
| :--- | :--- |
| Carrier and clock offset, spread widened by the in-session drift | ISI shift (`isi_shift_khz`) |
| TX LO leak: its steady part, its DC-correction states one converter step apart and the leak under the burst, where the lattice runs; elsewhere its level and angle | The leak's DC-correction state, picked per run with the radio's measured weights |
| IQ image, where the lattice runs | IQ imbalance at 77_2400 |
| PA cubic; its quintic at 89_433; its small cubic at gain 77 | The capture delay, which sets where the leak, the image and the gain-89 swing start their turn |
| Phase-noise curve at 2400 MHz | SNR, uniform from 10 dB below the fleet's 10th percentile to its 90th percentile |
| Gain-89 swing: its size through the PA at 89_433 and 89_915, and at 89_433 the counter-turning pair | Burst-transient level (`transient_level_deg`) |
| | Phase-noise curve: the fleet's median at 433 and 915 MHz |

No receiver DC is added, as on the real captures. With `--no-match-captures` the table of the earlier default holds: the leak's level and angle, the IQ imbalance and the receiver DC drawn per run, and the radio's own phase-noise curve only for the five radios with fast phase noise at 89_2400.

## Results

One radio, 30BF7B6, in all six configurations: a real capture from the session its fits come from, against the generator's output for that radio (`--per-radio-nuisance`, so SNR and the other nuisance terms are the radio's own), demodulated the same way, with the receiver spur removed from the real capture.

**Spectrum.** The in-band shape, the noise floor and, at gain 89 (433 and 915 MHz), the PA's spectral regrowth all line up.

<p align="center"><img src="figures/results_30BF7B6_psd.png" width="760" alt="30BF7B6 power spectrum, real against synthetic, six configurations"></p>

**Constellation.** The synthetic clusters reproduce the real shapes, including the elongated gain-89 clusters.

<p align="center"><img src="figures/results_30BF7B6_constellation.png" width="760" alt="30BF7B6 (+,+) constellation cluster, real against synthetic, six configurations"></p>

**Per-symbol deviation.** The tangential and radial spreads are within about 12 % of real in every configuration. The synthetic constellation is slightly tighter in most of them, most at 77 / 2400 MHz (2.65° against 2.89° tangential); at 89 / 433 MHz it is 3.31° against 3.52°.

<p align="center"><img src="figures/results_30BF7B6_deviation.png" width="760" alt="30BF7B6 per-symbol tangential deviation, real against synthetic, six configurations"></p>

The figure comes from `analysis_scripts/fig_readme_results.py` in the measurement repository; the real captures are not shipped.

## Radio identification with synthetic training data

A network is trained to tell 24 radios apart and is tested on real captures it has not seen. Three training sets are compared at TX gain 89 dB, 433 MHz: real captures, synthetic bursts from this generator, and both together.

| Trained on | Network input | 24 radios | 12 radios |
| :--- | :--- | :--- | :--- |
| Real captures | raw IQ | 70.0 % | 75.8 % |
| Synthetic bursts | raw IQ | 79.2 % | 83.8 % |
| Real captures + synthetic bursts | raw IQ | 76.9 % | 82.5 % |
| Real captures | residual | 100 % | 100 % |
| Synthetic bursts | residual | 99.0 % | 99.6 % |

Share of test runs assigned to the right radio, mean of two training seeds. Chance is 4 % for 24 radios and 8 % for 12.

A network trained only on synthetic bursts identifies the real radios: 79 % against 70 % for the same network trained on real captures, and 99 % against 100 % with the residual input.

Adding synthetic bursts to the real training set raises the accuracy from 70 % to 77 % for 24 radios, and each of the two seeds is above both real-only seeds. For 12 radios the mean rises from 75.8 % to 82.5 %: one seed gains 14 points and the other is one test run below real only.

[`classifier_repro/README.md`](classifier_repro/README.md) gives the setup, the limits and how to reproduce the table.

## Known limitations

- **Profiles come from cabled captures.** Propagation enters only through `--channel`.
- **Fitting a new radio** from its own captures is not part of this repository.
- **Session-to-session change is not modelled.** Every profile comes from each radio's first capture session. Real radios drift between sessions (carrier offset, leakage, PA), and the carrier offset shift is shared across bands.

[`docs/signal_chain.md`](docs/signal_chain.md#known-gaps-in-detail) lists the other known gaps, with the measurements behind two of them.

## Bundled library

`PA_modelling_with_GMP/cel_signal_gen_lib` is a trimmed copy of the impairment and filter-design library.

**Licensing:** `core/filter_design.py` includes SRRC design code by Matt @ WaveWalkerDSP.com (Copyright 2021), released under the MIT license. This notice must be retained in any redistribution.

## Update log

See [`CHANGELOG.md`](CHANGELOG.md).

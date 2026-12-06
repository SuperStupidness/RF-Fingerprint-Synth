# Synthetic RF Fingerprint Generator

**Note: Claude (Anthropic) assisted with coding, analysis, and documentation formatting. Measurements, modeling, and validation are original author work.**

A measured digital twin of 24 USRP B210 transmitters. It generates synthetic SRRC-QPSK captures in SigMF format, with ground truth, from profiles fitted to real recordings of each radio, made over a cable with a 10 dB inline attenuator into a BB60C receiver.

Each block is checked against those recordings, and each impairment is marked as device-fixed or session-dependent: by default only the device-fixed ones stay per radio, and everything else is drawn from the whole fleet on every run. Output matches the real capture layout, so the same analysis code reads real and synthetic data. You can also build your own radios and fleets from the same blocks (`build_your_own_radio.ipynb`).

Sample dataset (full set pending a storage solution): https://drive.google.com/drive/folders/1A3LalT3Ojt_YU07PwynkjhlF8aStcJZV?usp=sharing

## Where to find what

| Page | Content |
| :--- | :--- |
| This page | Install, quickstart, the signal chain in brief, results, known limitations. |
| [`docs/options.md`](docs/options.md) | Every command-line option. |
| [`docs/signal_chain.md`](docs/signal_chain.md) | The model of each block, the data files, the parameter count and the variation kinds. |
| [`docs/training_sets.md`](docs/training_sets.md) | Which options bring the twins closest to real captures, and what they do to networks trained on twins. |
| [`classifier_repro/README.md`](classifier_repro/README.md) | The files and steps behind the radio identification table. |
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

One `--seed` gives every radio the same phases, sampling offset, IQ imbalance and SNR, so give each radio of a set its own seed.

`--dry-run` prints the profile and variation spec and writes nothing. The other options come in three groups (`python synth_dataset.py -h` lists the same groups). [`docs/options.md`](docs/options.md) describes each option.

| Group | What it changes | Options |
| :--- | :--- | :--- |
| Variation | What is per radio and what is drawn from the fleet. | `--per-radio-nuisance`, `--per-radio-pn`, `--per-radio-transient`, `--snr-drop-db` |
| Optional blocks | Blocks to turn off, or to add where they are off by default. | `--no-gain89-mod`, `--rx-spur`, `--channel`, `--channel-per-burst`, `--channel-fade` |
| Closer match to real captures | Opt-in; each brings one block closer to the real radios. | `--match-captures` turns on the ones measured for the config. |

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

To load the quick start's output:

```python
import json
from pathlib import Path

import numpy as np
import synth_dataset as sd                       # run from the repository folder

d = Path("out/77_433")                           # the quick start's output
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

The figure scripts in `analysis_scripts/` also run on their own; `fig_wifi_reconstruction.py` is the one no notebook calls.

## Signal chain

<p align="center"><img src="figures/signal_chain_flags.png" width="900" alt="Signal chain in block order: transmit path (burst, IQ imbalance, burst transient, phase noise, TX leakage, PA, gain-89 modulation, ISI, band ripple), then the optional channel and the receive path (carrier offset, receiver DC, sampling clock, noise, receiver spur, receive filter, post-filter floor), each block coloured by where its parameters come from, with the options that act on it"></p>

Blocks are numbered in the order the generator applies them and coloured by where their parameters come from by default: per radio, drawn from the fleet each run, fixed for the fleet, or the receiver's. Dashed blocks are off unless their option is given. The options beside a block are the ones that act on it. [`docs/signal_chain.md`](docs/signal_chain.md) gives the model of each block. Since 2026-12-06 the IQ block sits at the modulator and the leak enters the PA with the burst; `--iq-after-pa --leak-after-pa` give the earlier order.

### Fingerprint-only variation (default)

Impairments that keep a radio's identity when it is re-captured weeks later stay per radio. The rest are shared by the fleet or drawn from it on every run.

| Per radio (fingerprint) | Drawn from the fleet each run |
| :--- | :--- |
| Carrier and clock offset, spread widened by the in-session drift | ISI shift (`isi_shift_khz`) |
| TX LO leakage | IQ imbalance |
| PA cubic | Receiver DC |
| Phase-noise curve of the five radios with fast phase noise, at 89_2400 | SNR, uniform from 10 dB below the fleet's 10th percentile to its 90th percentile |
| Gain-89 modulation at 89_433: its strength, through the PA cubic, and the counter-rotating pair | Burst-transient level (`transient_level_deg`) |
| | Phase-noise curve: the fleet's median, for every other radio and config |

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

### Setup

- **Real data.** One recording session, 100 runs of 50 bursts per radio. Runs 1–10 and 21–90 are for training and runs 91–100 for testing.
- **Synthetic data.** 100 runs of 50 bursts per radio from this generator, with each radio's own measured values and run-to-run spreads (`--per-radio-nuisance --match-captures`), generated before 2026-12-06 with the earlier block order (`--iq-after-pa --leak-after-pa`). Blocks that the generator models as common to the fleet stay common. The burst sets were cut with the measurement repository's dataset builder, which generates each run as 762 bursts and keeps 50 evenly spread bursts, as the real sets were sampled. 80 of the 100 runs are used for training, as for the real data. The per-radio and fleet values behind this set were refitted on the training runs only, runs 1–10 and 21–90; Limits lists what still rests on the whole session. That fit is a separate data folder, `heldout_data_89_433.zip` in the release; the generator reads it when the environment variable `SG_DATA_DIR` points to the unpacked folder.
- **Real + synthetic.** Each training batch holds equal numbers of real and synthetic runs per radio.
- **Network.** A ResNet-18-style 1-D encoder that turns a burst into a vector of 128 numbers, trained for 4000 steps with the same settings in every row. The last checkpoint is used.
- **Inputs.** Raw IQ is the burst as received, with its carrier frequency offset. The residual is the burst with the carrier frequency offset removed and the fitted transmitted burst subtracted.
- **Enrolment and scoring.** In every row, each radio is enrolled with its real runs 21–30: the mean vector over those runs is its reference. A test run of 50 bursts is assigned to the closest reference. The 12-radio column scores the same networks on a fixed subset of 12 radios.

### Limits

- One configuration, one recording session and two training seeds. The test runs come from the same session as the training runs.
- The synthetic set was built from a fit without the test runs: every per-radio and fleet value the synthetic radios read at this configuration comes from runs 1–10 and 21–90. Four things still rest on the whole session:
  - the two receive filters and the level of the post-filter floor, which belong to the receiver and are the same for every radio;
  - the choices of model: the I/Q-path product for the gain-89 modulation, the quintic order of the PA, and the list of options behind `--match-captures`;
  - one correction of the 89_433 phase-noise curves, which was measured on synthetic bursts built from the whole-session fit;
  - the leakage angle of one radio, 30EAE3E, where the refit's estimator differs from the shipped value by 1.6° on the same runs.
- An earlier version of this table used the generator fitted on the whole session: 76 % for synthetic only and 80 % for real + synthetic (24 radios). Its files are in the [classifier-repro-v1 release](https://github.com/SuperStupidness/RF-Fingerprint-Synth/releases/tag/classifier-repro-v1). Against the data shipped at the time, three changes at 89_433 that follow from the change of runs are worth naming: every radio's phase-noise level is the fleet mean (the shipped data give it too since one failed fit was left out on 2026-12-06), the top of the phase-noise curves moved (500 kHz by a median of 3.4 dB), and the leakage tail calibration gain is −0.11 dB in place of −0.01 dB. The two versions of the table differ by about as much as two seeds do.

### Reproduce the table

```bash
pip install -r classifier_repro/requirements.txt
python classifier_repro/reproduce_classifier_table.py --assets ASSETS
```

`ASSETS` is the folder that holds `classifier_checkpoints_v2.zip` and `classifier_eval_bursts_89_433.zip` of the [classifier-repro-v2 release](https://github.com/SuperStupidness/RF-Fingerprint-Synth/releases/tag/classifier-repro-v2), unpacked (1.4 GB). It holds the trained networks and the real bursts they are scored on.

The script scores the ten trained networks on the real bursts and trains nothing. It runs on a CPU in about 40 minutes with four threads and needs about 3 GB of memory. `--smoke` runs the whole pipeline in seconds on made-up data. [`classifier_repro/README.md`](classifier_repro/README.md) lists the files and the steps.

## Known limitations

[`docs/signal_chain.md`](docs/signal_chain.md#known-gaps-in-detail) has the measurements behind the first two.

- **Bursts are slightly too clean.** Measured with the gain-step model, before 2026-11-17, the burst-to-burst deviation is 0.5–1 dB below real at gain 77 and 1–2.5 dB at gain 89; this still holds at 89_915 and 89_2400. At 89_433 the 2026-11-17 default matches real within 0.1 dB.
- **The 89_433 cubic reads low** by 0.0027–0.0029, about half a radio sd, depending on how it is measured.
- **In-burst frequency pull is not modelled.** While transmitting data, real radios sit about 7 ppb below their long-term frequency.
- **Phase noise above ~200 kHz** is below the thermal noise at 2400 MHz and on some 89_433 radios, so there the curve is set by the total in-burst variance and a no-rise constraint. The top knot is weakly set: refitting the 89_433 curves without the test runs moves the 500 kHz knot by a median of 3.4 dB, against 0.1 dB from 1.5 Hz to 51 kHz. Above 500 kHz the curve carries nothing; `--pn-far` adds the measured level at 2400 MHz.
- **Profiles come from cabled captures.** Propagation enters only through `--channel`. Fitting a new radio from its own captures is not part of this repository.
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

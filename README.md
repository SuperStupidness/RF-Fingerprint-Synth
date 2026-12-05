# Synthetic RF Fingerprint Generator

**Note: Claude (Anthropic) assisted with coding, analysis, and documentation formatting. Measurements, modeling, and validation are original author work.**

A measured digital twin of 24 USRP B210 transmitters. It generates synthetic SRRC-QPSK captures in SigMF format, with ground truth, from profiles fitted to real recordings of each radio, made over a cable with a 10 dB inline attenuator into a BB60C receiver. Each block is checked against those recordings, and each impairment is marked as device-fixed or session-dependent: by default only the device-fixed ones stay per radio, and everything else is drawn from the whole fleet on every run. Output matches the real capture layout, so the same analysis code reads real and synthetic data. You can also build your own radios and fleets from the same blocks (`build_your_own_radio.ipynb`).

Sample dataset (full set pending a storage solution): https://drive.google.com/drive/folders/1A3LalT3Ojt_YU07PwynkjhlF8aStcJZV?usp=sharing

## Install

```bash
pip install -r requirements.txt
```

Python 3.10+ (tested on 3.13.5). The generator needs only `numpy` and `scipy`; the notebooks also need `matplotlib` and `notebook`. `pyfftw` is needed only for the `'fft'` method of `add_symbol_clock_phase` in `PA_modelling_with_GMP/`, which the generator does not use, so `requirements.txt` lists it as an optional, commented-out line.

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

`--dry-run` prints the profile and variation spec and writes nothing. The other options, by group (`python synth_dataset.py -h` lists the same groups):

**Variation.** What is per radio and what is drawn from the fleet.

| Flag | Effect |
| :--- | :--- |
| `--per-radio-nuisance` | Every impairment at this radio's own measured spread, in place of the fleet's (ISI shift, IQ imbalance, receiver DC, SNR, carrier-offset spread). |
| `--per-radio-pn` | Every radio's own phase-noise curve, in place of the fleet median (block 3). By default only five radios keep their own, at 89_2400: 30BF779, 30BF795, 30BF7BE, 30ECBC5 and 30ECB71, which have faster phase noise above 100 kHz. |
| `--per-radio-transient` | This radio's own burst transient level, fixed, in place of a per-run fleet draw (block 2). |
| `--snr-drop-db X` | How far below the fleet's lowest measured SNR the per-run SNR reaches (default 10 dB). |

**Optional blocks.**

| Flag | Effect |
| :--- | :--- |
| `--no-gain89-mod` | Leave out the gain-89 modulation (block 5). |
| `--rx-spur` | Add the BB60 receiver's phase spur at 915 MHz too (block 14). It is on by default at 433 and 2400 MHz, as real captures carry it there. |
| `--channel NAME` | A propagation channel from a tap bank in `data/channels/`. Available: TDL-A at 30/100/300/1000/3000 ns delay spread, TDL-D at 30/300 ns, and `mix` (equal shares of no channel, TDL-D 30, TDL-A 30, TDL-A 100, TDL-D 300 and TDL-A 300 ns); for example `--channel tdla_300ns`. Applied after the TX leakage and before CFO, RX DC, clock and noise. One realisation per run, drawn independently for each radio and config; the data power is restored, so the SNR is as set. `--channel-per-burst` draws a new realisation every burst. `--channel-fade` lets the SNR follow the channel gain. Off = no channel. The leakage tone goes through the channel, so a channel run's null-tail SNR and tone level do not read back `snr_db` and `lo_leak_dbc`. Data echoes also spill into the start of the null tail, up to the bank's longest delay (151 samples at TDL-A 3000 ns, 55 at 1000 ns, 25 or fewer for the rest): there the tail sits up to 20 dB above the noise, so a null-tail estimator should start after it. With `--channel-per-burst --channel-fade`, a burst detector run on the output (such as the real captures' peak finder) misses the deeply faded bursts. A set extracted that way holds mostly the stronger bursts, and its runs have uneven numbers of bursts. An x^4 CFO estimator with an unbounded peak search can lock onto a symbol-rate sideline under strong selectivity (TDL-A 1000 and 3000 ns: about +249 kHz). Limit the search to the plausible CFO range (e.g. ±25 kHz). The ground truth adds `chan_idx`, `chan_seed`, `chan_gain_db` (the bank's wideband gain), `chan_fade_db` (the in-band power change the bursts saw, mean over the run) and `chan_rms_delay_ns`; with `--channel-per-burst` also `chan_fade_db_burst`, one value per generated burst (its SNR shift under `--channel-fade`). `profile.json` records the bank file used. |

**Closer match to real captures.** Opt-in; each brings one block closer to the real radios. A closer match has not always made better training sets (see below).

| Flag | Effect |
| :--- | :--- |
| `--match-captures` | The flags below that bring the twins closest to real captures for the config being generated (table under "Closest match to the real captures"). None at 915 MHz. |
| `--pa-quintic` | 89_433, 89_915. Each radio's measured quintic term on top of the cubic (block 4). |
| `--pa-gain77` | Gain 77. Each radio's small measured cubic in place of 0 (block 4). |
| `--per-radio-iq-phase` | 77_433. Each radio's measured IQ phase imbalance in place of the fleet draw, with the IQ block moved to the start of the chain, before block 2 (block 8, `data/iq_phase.json`). Amplitude keeps its draw. |
| `--iq-at-modulator` | The IQ block first, before block 2, as with `--per-radio-iq-phase`, with the fleet draws (block 8). Not with `--per-radio-iq-phase` or `--iq-before-pa`. |
| `--iq-before-pa` | The IQ block on the PA input, after block 3 and before block 4, so the image goes through the PA, the linear response and the ripple (block 8). Round trip passes at 89_433 and 89_915; not resolved at 89_2400, where the effect is below what the estimator resolves in 10 runs. |
| `--leak-before-pa` | The leak also enters the PA with the burst: the PA's cross terms are added, so the in-burst DC is `1 + 2b` times the tail tone; the tail and gap tone are unchanged (block 9). Round trip passes at 89_433, 89_915 and 89_2400; exactly no change at gain 77. |
| `--pn-far` | 2400 MHz. Phase noise from 0.5 to 1.5 MHz, above the curve's end (block 3). |
| `--pn-sample-rate` | Phase noise drawn at the sample rate from `data/pn_curves_fs.json`, with curves to 2.5 MHz (block 3). Not with `--pn-far` or `--per-burst-pn`. |
| `--leak-tail-cal` | 433 and 2400 MHz. Leakage injected so the null-tail tone reads as on real captures (block 9). |
| `--leak-phase` | 433 and 2400 MHz. The leakage angle relative to the signal drawn around each radio's measured value, in place of uniform (block 9). |
| `--pa-mod-full` | Earlier extension of block 5: adds an in-band-only cubic swing and a broadband part at gain 89, and turns the modulation on at gain 77. At 89_433 it brings back the earlier gain-step model in place of the default I/Q-path block. |
| `--pa-mod-shaped` | Earlier extension of block 5 (89_433): `--pa-mod-full` with the broadband part drawn with its measured spectrum and envelope dependence, in place of the default I/Q-path block. |
| `--static-swing` | 89_433, with the default I/Q-path block: a symbol-level stand-in for the parts of the gain-89 modulation the default leaves out. It adds the burst's fixed distortion (PA, ISI, settling, ripple), in the signal band, times the modulation phasor once and twice per cycle, at the size measured on real captures (block 5, `data/static_swing.json`). Not with `--gain-step-mod`, `--pa-mod-full`, `--pa-mod-shaped` or `--no-gain89-mod`. |

Options that reproduce earlier versions bit for bit still work but are not listed here or in `-h`; [`CHANGELOG.md`](CHANGELOG.md) lists them under "Reproducing earlier versions". `--no-pa-mod`, `--pa-77` and `--leak-cal` are accepted as the earlier spellings of `--no-gain89-mod`, `--pa-gain77` and `--leak-tail-cal`.

### Closest match to the real captures

The opt-in flags close the gaps in spectral regrowth and tail tone between generated and real radios, measured with the same burst features on both. At 89_433 they raise the amplitude and phase scatter slightly above the real level (+0.06 %, +0.05°). `--match-captures` turns on the flags of the config being generated. Per config:

| Config | Flags |
| :--- | :--- |
| 89_433 | `--pa-quintic --leak-tail-cal --leak-phase` |
| 89_2400 | `--per-radio-pn --pn-far --leak-tail-cal --leak-phase` |
| 77_433 | `--pa-gain77 --leak-tail-cal --leak-phase` |
| 77_2400 | `--pa-gain77 --per-radio-pn --pn-far --leak-tail-cal --leak-phase` |

The quintic, the per-radio pair and the leakage tables are fitted to the July runs these checks compare against, so the order figures show that the fit is reproduced. On real captures the amplitude and phase scatter stay with the radio from July to a later session (r 0.99 and 0.91).

The list was also tried as a training recipe, with nets trained on twins only and scored on real captures of 12 radios over 5 seeds. At 89_433 it costs and gains nothing: 69.2 % on the later session and 32.8 % on HR, against 70.5 and 72.2 % on the later session and 36.7 and 36.8 % on HR for two builds of the recipe without it, within the seed ranges. At 89_2400 it raises the score on the July captures the list was chosen against (86.5 % per run against 74–78 %) and changes nothing on the later session (56.1 %) or the 40 MS/s session (55.1 %).

Twins of the 24 radios at each radio's July null-tail SNR (20 runs of 50 bursts) against real July runs 21–100, with today's defaults; fleet median of the per-radio gap, with r over radios in brackets:

| Burst feature | 89_433 default | 89_433 flags | 89_2400 default | 89_2400 flags |
| :--- | :--- | :--- | :--- | :--- |
| Spectral regrowth | −0.19 dB (0.93) | −0.05 dB (0.93) | −0.11 dB (0.78) | +0.04 dB (1.00) |
| Tail tone | −0.12 dB (0.98) | −0.00 dB (0.98) | −0.52 dB (0.99) | +0.01 dB (0.99) |
| PA cubic, real part | +0.003 (1.00) | +0.003 (1.00) | 0.000 (1.00) | 0.000 (1.00) |
| Amplitude scatter | −0.04 % (0.97) | +0.06 % (0.97) | −0.01 % (0.99) | −0.01 % (0.99) |
| Phase scatter | +0.02° (0.97) | +0.05° (0.97) | −0.09° (0.98) | −0.08° (0.96) |

The per-radio transient (`--per-radio-transient`) was tested at 89_2400 and left out of the list: it changes the start-of-burst phase profile's gap to July by 0.0007 rad, inside the uncertainty of the 20-run mean (0.0011 rad), and no burst feature by more than its own uncertainty. The twins miss the real start-of-burst phase profile by 0.04–0.06 rad in its first 40 samples, the same shape for every radio, with or without it. The leakage angle per radio matches July within 2° (r 0.99–1.00).

### Effect on training sets (89_433)

Nets were trained on twins only and scored on real captures of 12 radios (12-way, chance 8 %, 5 seeds each). Twin recipe: 300 runs of 20 bursts per radio, `--widen pn=1,pa=0.7`. `--widen` is an option of the measurement repository's dataset builder. The PA widening is an allowance for the change between sessions. With the I/Q-path block, 0.35 and 0.7 give the same scores within the seed ranges (later session 64 / 63 %, HR 28 / 25 %); 1.0 is lower on the later session (56 %) and the same on HR (24 %). Without PA widening the nets fit the July session (later 52 %, HR 15 %). The sets were built with the generator of 2026-11-15. Since then the gap between bursts was filled (2026-11-16), which moves the stored bursts by −74 to −84 dB, and the burst transient's phase was taken out of the I/Q-path term (2026-11-17), which moves the I/Q-path rows by −42 dB. A retrain of the default set on the generator of 2026-11-17 scored 60.4 % on the later session, 23.4 % on HR and 70.6 % per burst on July, inside the seed ranges of the I/Q-path row. The training recipe at 89_433 is now the default with `--pa-quintic` at `pa=0.7` (last row). On the generator of 2026-11-17 it scores 70.5 % on the later session and 36.7 % on HR, against 70.2 % and 31.9 % for nearly the same draw on the generator of 2026-11-15, within the seed ranges; per burst on July it scores 65 % against 69 %. Scores are per-run accuracy, mean over seeds, on a session recorded weeks later, on a session recorded at 40 MS/s (HR), and on held-out runs of the July session the twins were fitted to. The kept checkpoint is chosen on July validation runs, so the July column reads somewhat high. The first row is the same net trained on real July bursts (2 seeds): it scores 100 % on July and much less on the later sessions, so the July column says little about how a set carries to a new session.

| Training set | Later session | HR session | July held-out runs |
| :--- | :--- | :--- | :--- |
| real July bursts (reference) | 37–42 % | 20 % | 100 % |
| gain step (default until 2026-11-17, `--gain-step-mod`) | 33.8 % | 20.0 % | 63.8 % |
| `--pa-mod-full`, data files of early November | 48.4 % | 34.0 % | 62.0 % |
| I/Q-path block (default) | 63.4 % | 24.6 % | 96.0 % |
| default + `--pa-quintic`, pa=0.7 (built as pa=0.3 with the earlier unit) | 70.2 % | 31.9 % | 96.2 % |
| default + `--pa-quintic`, pa=1.6 (built as pa=0.7 with the earlier unit) | 66.4 % | 34.3 % | 86.2 % |
| default + `--pa-quintic --leak-tail-cal --leak-phase --per-radio-pn --per-radio-transient`, pa=1.6 (built as pa=0.7 with the earlier unit) | 67.8 % | 37.8 % | 84.7 % |
| default + `--pa-quintic`, pa=0.7, generator of 2026-11-17 (training recipe) | 70.5 % | 36.7 % | 97.0 % |

The model of the gain-89 modulation sets most of the score. Of the other options, only `--pa-quintic` changed the nets. On the HR session it moved the score from 25 % to 34 %, with overlapping seed ranges (20–36 % and 27–40 %). On the July held-out runs it lowered the score from 96 % to 86 %, and the seed ranges overlap only between 89 and 96 %. Per burst the drop is 71 % to 52 %. In this recipe the cubic is redrawn per run while the quintic stays fixed per radio, and on real radios the two move together (r −0.80 between their real parts). The quintic sets were built while the builder took its widening unit from the spread of the cubic it was given. `--pa-quintic` shifts that cubic, so at the same `pa` those sets were widened 2.3 times as much in the real part and 2.1 times as much in the imaginary part. Since 2026-11-17 the builder takes the unit from the cubic without the quintic's shift, so a `pa` value gives the same spread with or without the quintic, and the table gives the quintic rows' values in that unit. The values hold for the real part; in the imaginary part those sets were drawn about 9 % narrower than the value gives today. The second and third quintic rows were widened 2.3 times as much as the I/Q-path row, so their difference from it mixes the quintic with the larger draw. At the same spread as the I/Q-path row (`pa=0.7`, built as `pa=0.3` with the earlier unit), the quintic set scores 70 % on the later session and 32 % on HR against 63 % and 25 %, and 69 % per burst on July against 71 %. These session gains are within the seed ranges. At the larger draw (`pa=1.6`, built as `pa=0.7` with the quintic and the earlier unit) the scores are 66 % and 34 % with the quintic against 54 % and 18 % without it. The HR gain there is outside the seed ranges (27–40 % against 10–25 %). July per burst is 52 % with the quintic and 61 % without it, so the larger draw accounts for the whole July drop at the working spread and for about half of it at the larger draw. In both pairs the gain comes from two radios, 30EAE54 and 30ECBBC, which the quintic sets identify in nearly every seed. Without any PA widening the quintic costs nothing on July bursts either (92 % without it, 93 % with it). Those two unwidened sets lose the later sessions (later 52 % and 45 %, HR 15 % and 10 %): without the PA widening the nets learn each radio's July PA. The per-radio transient, per-radio phase noise and the two leakage options stayed within the seed spread. On the HR session, no set without the quintic beat `--pa-mod-full`. These are results on the dev sessions at one config; the 89_2400 result is under block 3.

### Fingerprint-only variation (default)

Impairments that keep a radio's identity when it is re-captured weeks later stay per radio. The rest are shared by the fleet or drawn from it on every run.

| Per radio (fingerprint) | Drawn from the fleet each run |
| :--- | :--- |
| Carrier and clock offset, spread widened by the in-session drift | ISI shift (`isi_shift_khz`) |
| TX LO leakage | IQ imbalance |
| PA cubic | Receiver DC |
| Phase-noise curve of the five radios with fast phase noise, at 89_2400 | SNR, down to 10 dB below the fleet's lowest |
| | Burst-transient level (`transient_level_deg`) |
| | Phase-noise curve: the fleet's median, for every other radio and config |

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

## Radio identification with synthetic training data

A network is trained to tell 24 radios apart and is tested on real captures it has not seen. Three training sets are compared at TX gain 89 dB, 433 MHz: real captures, synthetic bursts from this generator, and both together.

| Trained on | Network input | 24 radios | 12 radios |
| :--- | :--- | :--- | :--- |
| Real captures | raw IQ | 70 % | 76 % |
| Synthetic bursts | raw IQ | 76 % | 80 % |
| Real captures + synthetic bursts | raw IQ | 80 % | 86 % |
| Real captures | residual | 100 % | 100 % |
| Synthetic bursts | residual | 99 % | 99 % |

Share of test runs assigned to the right radio, mean of two training seeds. Chance is 4 % for 24 radios and 8 % for 12.

A network trained only on synthetic bursts identifies the real radios: 76 % against 70 % for the same network trained on real captures, and 99 % against 100 % with the residual input.

Adding synthetic bursts to the real training set raises the accuracy from 70 % to 80 %. Both seeds improve.

### Setup

- **Real data.** One recording session, 100 runs of 50 bursts per radio. Runs 1–10 and 21–90 are for training and runs 91–100 for testing.
- **Synthetic data.** 100 runs of 50 bursts per radio from this generator, with each radio's own measured values and run-to-run spreads (`--per-radio-nuisance --match-captures`). Blocks that the generator models as common to the fleet stay common. The burst sets were cut with the measurement repository's dataset builder, which generates each run as 762 bursts and keeps 50 evenly spread bursts, as the real sets were sampled. 80 of the 100 runs are used for training, as for the real data.
- **Real + synthetic.** Each training batch holds equal numbers of real and synthetic runs per radio.
- **Network.** A ResNet-18-style 1-D encoder that turns a burst into a vector of 128 numbers, trained for 4000 steps with the same settings in every row. The last checkpoint is used.
- **Inputs.** Raw IQ is the burst as received, with its carrier frequency offset. The residual is the burst with the carrier frequency offset removed and the fitted transmitted burst subtracted.
- **Enrolment and scoring.** In every row, each radio is enrolled with its real runs 21–30: the mean vector over those runs is its reference. A test run of 50 bursts is assigned to the closest reference. The 12-radio column scores the same networks on a fixed subset of 12 radios.

### Limits

- One configuration, one recording session and two training seeds. The test runs come from the same session as the training runs.
- The generator's per-radio values were fitted on the whole session, which includes the test runs.

### Reproduce the table

```bash
pip install -r classifier_repro/requirements.txt
python classifier_repro/reproduce_classifier_table.py --assets ASSETS
```

`ASSETS` is the folder that holds the two archives of the [classifier-repro-v1 release](https://github.com/SuperStupidness/RF-Fingerprint-Synth/releases/tag/classifier-repro-v1), unpacked (1.4 GB). It holds the trained networks and the real bursts they are scored on.

**`checkpoints/` (90 MB): ten trained networks.** One kind per table row, each trained twice with a different random seed.

| Files | Trained on | Input |
| :--- | :--- | :--- |
| `real_rawiq_seed0.pt`, `real_rawiq_seed1.pt` | real captures | raw IQ |
| `real_residual_seed0.pt`, `real_residual_seed1.pt` | real captures | residual |
| `synthetic_rawiq_seed0.pt`, `synthetic_rawiq_seed1.pt` | synthetic bursts | raw IQ |
| `synthetic_residual_seed0.pt`, `synthetic_residual_seed1.pt` | synthetic bursts | residual |
| `real_plus_synthetic_rawiq_seed0.pt`, `real_plus_synthetic_rawiq_seed1.pt` | real captures + synthetic bursts | raw IQ |

**`eval_bursts/89_433/` (1.3 GB): real captures of the 24 radios.** These are the enrolment runs 21–30 and the test runs 91–100. Each radio has four files.

| File | Content |
| :--- | :--- |
| `<radio>_x.npy` | 1000 received bursts: 20 runs of 50 bursts, 6500 complex samples each at 5 MS/s |
| `<radio>_run.npy` | the run number of each burst |
| `<radio>_tx.npy` | the transmitted burst of each run, used for the residual input |
| `<radio>_txrun.npy` | the run number of each transmitted burst |

**What the script does.** It scores the ten trained networks on the real bursts. It trains nothing.

1. Checks every downloaded file against `classifier_repro/assets_md5.txt`.
2. Loads the real bursts of the 24 radios.
3. For each network, passes the enrolment and test bursts through it, so that each burst becomes a vector of 128 numbers. For the residual networks it first removes the carrier frequency offset and subtracts the fitted transmitted burst.
4. Averages each radio's enrolment vectors into one reference per radio.
5. Adds up the 50 vectors of each test run and assigns the run to the radio whose reference is closest in direction.
6. Counts the share of test runs assigned to the right radio, over all 24 radios and over the subset of 12.
7. Prints the table with each seed and the mean, writes `table.txt` and `picks.csv` (the radio chosen for every test run), and reports whether they equal `expected_table.txt` and `expected_picks.csv`.

The script runs on a CPU in about 40 minutes with four threads and needs about 3 GB of memory. `--smoke` runs the whole pipeline in seconds on made-up data.

## Signal chain

<p align="center"><img src="figures/signal_chain_flags.png" width="900" alt="Signal chain in block order: transmit path (burst, burst transient, phase noise, PA, gain-89 modulation, ISI, band ripple, IQ imbalance, TX leakage), then the optional channel and the receive path (carrier offset, receiver DC, sampling clock, noise, receiver spur, receive filter, post-filter floor), each block coloured by where its parameters come from, with the options that act on it"></p>

Blocks are numbered as below and coloured by where their parameters come from by default: per radio, drawn from the fleet each run, fixed for the fleet, or the receiver's. Dashed blocks are off unless their option is given. The options beside a block are the ones that act on it. `analysis_scripts/fig_signal_chain.py` draws it.

### Block models

In the order the generator applies them. The signal is rescaled to unit power over the data portion before the PA and again before the IQ block. "Per radio", "fleet" and "per run" refer to the default (fingerprint-only) settings.

1. **Burst.** 100 preamble symbols (the same in every burst), 1000 QPSK data symbols (drawn per run) and 200 null symbols, shaped by a square-root raised-cosine pulse (β = 0.35, 10-symbol span) at 5 samples per symbol, 5 Msps.
2. **Burst transient.** `x·g(t)` with `g(t) = 1 + L·(s₁t + s₂t² + s₃t³)`, `t` = sample index / burst length. `s₁..s₃` are complex and shared by the fleet, scaled to 1° rms phase over the data portion; `L` is the level in degrees, drawn per run. Over the preamble the measured fleet phase profile replaces the cubic.
3. **Phase noise.** `x·exp(jφ(t))`. `φ` is one Gaussian process per run with spectrum `S_φ(f)` given at 19 frequencies from 1.5 Hz to 500 kHz (log-log interpolation), so the bursts of a run share the slow wander. One curve per config, the fleet's median, except at 89_2400 for the five radios with fast phase noise (30BF779, 30BF795, 30BF7BE, 30ECBC5, 30ECB71), which keep their own. Above 100 kHz their in-burst phase noise sits 1–7 dB above the other radios' in every run checked in two sessions. Over the fleet this tail is mostly tangential and rises about 5 dB from 915 to 2400 MHz (8.4 dB for a pure LO). Own curves for these five lift nets trained on twins at 89_2400 from 32 % to 55 % on the later session and from 38 % to 55 % on the 40 MS/s session (12 radios, 5 seeds, per run), as much as own curves for all 24 radios. With the generator as shipped on 2026-11-17, where this is the default, the nets score 56 % on the later session and 55 % on the 40 MS/s session. On the later session the radios that gain are the four fast ones among the 12 (30BF779, 30BF795, 30ECBC5, 30ECB71) and 30BF7C1, 30ECB8A and 30ECBBC. On the 40 MS/s session the gain is the four radios with a fast tail. With the 24 curves shuffled among the radios, so that the five fast curves sit on five slow radios, the nets score 38 % and 37 %, close to the fleet curve (32 % and 38 %). The four radios with a real fast tail keep their scores (79 % on the later session, as with their own curves). The eight slow radios fall to 17 % against 43 %; 30EAE76, given a fast curve, goes from 100 % to 42 %. A fast curve on a radio that has a slow tail costs more than the curves gain, so the fast curves have to sit on the radios that have them. `--pn-far` adds nothing to these nets: own curves for all 24 radios score 55 % on the later session and 55 % on the 40 MS/s session with it, 55 % and 52 % without it. With every option on, less phase-noise widening in the training set (`--widen pn=0.5`, or none) moves score from one session to the other: with none the later session goes from 53 % to 57 % and the 40 MS/s session from 54 % to 49 %. Two radios carry that. 30BF796 goes from 13 % to 85 % on the later session and from 33 % to 0 % on the 40 MS/s session, and 30EAE54 goes from 79 % to 48 % and from 77 % to 50 %; with no widening, their missed runs on the 40 MS/s session go mostly to each other. Without those two radios' runs the nets score 54.7 % with `pn=1` and 55.5 % with none on the later session, and 53.5 % and 54.5 % on the 40 MS/s session. Twice the runs (600) gain nothing either, so the training recipe keeps `--widen pn=1` and 300 runs. The curve is drawn at the symbol rate, so it carries nothing above 500 kHz. `--pn-far` adds a flat level from 0.5 to 1.5 MHz, drawn per burst at the sample rate: about −111 dB(rad²/Hz), and about −101 dB for 30BF779, 30BF795 and 30BF7BE (each radio's own where its curve is its own, else the fleet median). `--pn-sample-rate` draws each run's phase process at the sample rate from `data/pn_curves_fs.json`, whose curves reach 2.5 MHz. They are fitted to three views of the July captures: the burst-rate path, the in-burst symbol deviation (to 200 kHz) and the burst-to-burst sample-rate readout (100 kHz–1.15 MHz, to 1.5 MHz for the three fastest radios). Above 200 kHz most radios share one common curve. Five radios keep their own far curve at every band (30BF779, 30BF795, 30BF7BE, 30ECB71, 30ECBC5), plus 30BF7C1 and 30ECBAD at 433 and 30EAE3E at 2400. Two of those (30ECBAD at 433, 30EAE3E at 2400) rest on the radio's enrolment session alone. The common level at 0.6–1.1 MHz is measured; its slope there and its shape above 1.15 MHz are not. Checked on a held-out July run at all six configs. A run draws a radio's own curve only for the five radios at 89_2400 by default and for every radio with `--per-radio-pn` or `--per-radio-nuisance`; every other radio draws the config's fleet curve. So the own far curves at 433 and 915, and those of 30BF7C1, 30ECBAD and 30EAE3E, are drawn only with `--per-radio-pn`.
4. **PA.** `y = u + b·u·|u|²`, `b` complex and per radio: `Re b < 0` is compression, `Im b` is AM/PM. Used at gain 89; at gain 77 the fit does not support it and `b = 0`. `--pa-gain77` uses each radio's small measured cubic at gain 77 instead; it differs per radio and carries to later sessions. `--pa-quintic` (89_433, 89_915) adds `b₅·u·|u|⁴` per radio, with the cubic moved to the joint fit. At 915 the quintic has the opposite sign (fleet b₅ −0.025, against +0.012 at 433).
5. **Gain-89 modulation (I/Q-path compression product).** Called PA modulation in earlier versions. A phasor `r_j = exp(j(2π·f_m·t_j + φ₀))` per burst, `t_j` the burst's start time, `f_m` = −2.15 Hz (433 MHz), −2.39 Hz (915 MHz) or −4.77 Hz (2400 MHz), `φ₀` drawn per run around the measured start phase. At 89_433 the default is the I/Q-path compression product described at the end of this block. At the other configs, and at 89_433 with `--gain-step-mod`, `--pa-mod-full` or `--pa-mod-shaped`, the modulation is a gain step with swings: on the data portion of burst `j`: the cubic becomes `b + d·β·r_j`, the ISI taps `c + d·γ·r_j`, and the gain `1 + a·r_j`. `a`, `β`, `γ` and the depth `d` are measured and shared by the fleet. At 433 MHz the gain step is per radio: `a = k·|b|`, with `k` a fleet constant per unit of the radio's own cubic. On real captures the modulation is proportionally stronger on radios with a more compressed PA, and its strength identifies a radio in a later capture session. On real captures only about 25 % (40 % at 915 MHz) of the swing has the cubic's shape. `--pa-mod-full` adds the rest. First, the cubic swing again at depth `e`, filtered to the signal band (the SRRC spectrum), so the symbols swing as much as real without changing the regrowth. Second, a broadband part: the whole burst times `(1 + m[n]·r_j)`, with `m` a white pattern drawn once per run at a measured rms on the preamble and on the data. The same modulation is present at gain 77, at the band's rate, about 0.1-0.2 % in gain. `--pa-mod-full` also turns it on there (gain step, cubic and tap swing, broadband part). `--pa-mod-shaped` (89_433) replaces the white broadband pattern with the one measured on real captures: an additive pattern `e[n]·r_j`, drawn once per run, that peaks at the band edges (±0.7 MHz), is gone by ±1.8 MHz and scales with the signal envelope. Its rms is 0.254·|b| on the data and 0.387·|b| on the preamble. At 89_433 the default (from 2026-11-17) models the effect as what it is, the I/Q-path compression product: the I and Q paths compress separately while the signal turns against them, which adds `v = κ_j·(1.390·conj(s)³ − 0.286·|s|²·conj(s)³) + conj(κ_j)·(p5·s⁵ + p7·|s|²·s⁵)` at the PA output, before the ISI taps, over the whole burst (`s` the PA input, `κ_j = −K·r_j`, coefficients rounded; exact values in `data/pa_gain_mod.json`). `K = 0.945·a`, so it is per radio as the gain step (fleet 0.046). The counter-rotating pair `p5`, `p7` is each radio's own (`pair_per_radio`; fleet p5 = 0.277−0.074j, p7 = −0.150+0.031j for radios that do not exist, such as `--population`). Measured on real July bursts, it repeats from run to run (split-half r 0.96–0.99) and its real parts carry to the later sessions (r 0.91–0.99). The term is built from the PA input without its phase noise and without the burst transient's phase, and then given both, as the I and Q paths come before the mixer and both phases come from the LO. On real July bursts the term does not turn with the transient between preamble and data. The conj(s)³ term has a component along the signal, and that component is the gain step. On real July 89_433 bursts the conj(s)³ term alone explains 92 % of the burst-to-burst deviation, and the whole block 95 %. The two counter-rotating terms are the fifth- and seventh-order products of separate I and Q paths. With it, the gain step, the cubic and tap swings, the in-band swing and the broadband part are all off. The term gets the PA's output gain and goes through the taps, settling and ripple with the burst; the data-power normalisation is taken without it, so its magnitude swing is kept. Checked on twins against real July 89_433 with the same fits, it matches the burst-to-burst waveform (95 % of the deviation explained on both), the strength `K` (0.0470 against 0.0468), the gain line, the regrowth swing over the cycle, the term's angle on the preamble against the data (+0.9° on both) and each radio's own counter-rotating pair (per radio r 0.99 to 1.00). The block moves the fitted cubic's imaginary part by +0.0004, the same for every radio, so the radios' order is unchanged. The stored counter-rotating pair is turned by −0.51° so that it reads back as on real July, within 0.001 on each part. The 89_433 phase-noise curves are fitted with the term's own share taken off the real spectra, so the phase-noise round trip reads the in-burst phase rms at 0.984 of real (median over radios; 1.02 when the curves still held the term), the level the fit gave before the term existed. Above 300 kHz the term alone supplies more tangential phase than the real captures hold, and the twins sit about 1 dB above real at 256–500 kHz. The PA cubic was calibrated under the gain-step model. Known gap: the symbol histograms move more than on real. The |symbol| width swings 1.22 % once per modulation cycle against 1.03 % on real. The phase width swings 0.09° against 0.03° once per cycle and 0.16° against 0.06° twice per cycle. Two parts of the real signal are not modelled. Real bursts carry two small parts that turn at twice the modulation rate, each 49 dB below the signal and nearly equal across radios. On real, a small part of the main term also follows the fixed phase pattern of the symbols. Both sit 25 dB below the main term. On real captures these parts are mostly higher envelope orders of the same I/Q-path products (|s|⁴·conj(s)³ and up, conj(s)⁷, s⁹). At every sample they explain 64–80 % of what the default leaves of each rotating part, on the July and the later session alike. They are not modelled. `--static-swing` (opt-in) is a stand-in for them at the symbol instants, where QPSK makes those orders proportional to the symbol, so that they look like the symbols' fixed distortion. Per burst it adds `w_j = F[b_j − c_j·s_j]·(a₁κ_j + b₁·conj(κ_j) + a₂κ_j² + b₂·conj(κ_j)²)`, with `b_j` the burst after blocks 4, 6 and 7, `s_j` the PA input, `c_j` their gain over the data portion and `F` the signal band (|f| ≤ 0.675 MHz), so the regrowth is unchanged. It is formed after block 7 and added with the I/Q-path term, before the rescale ahead of block 8. The four constants are real minus twin, measured at the symbol instants and divided by the factor at which twins read them back (0.70–0.92, angles within 1.2°); the later session repeats the real values within 12 % and 10°. Checked on twins (24 radios × 10 runs × 50 bursts, the default as control) against held-out July runs: the phase width's swing is 0.04° from real once per cycle (default 0.11°) and 0.05° twice per cycle (default 0.10°), and the |symbol| width swings 0.98 % and 0.36 % (real 1.03 % and 0.33 %, default 1.22 % and 0.24 %). With it on, `K` reads 1 % lower than by default (0.0465 against 0.0470, real 0.0468), the main term's level 0.16 dB lower (0.09 dB below real), and the counter-rotating pair, which was calibrated without it, 5–9 % higher. Its waveform is not the real one: once the higher orders are fitted, it adds at most 1.1 % on real. `--pa-mod-full --pa-mod-shaped` comes closer on the symbol histograms, but its broadband part has the wrong waveform, and it closes the regrowth and scatter gaps less well (see "Closest match to the real captures").
6. **ISI (linear response after the PA).** `y[n] = w[n] + Σ c_d·w[n − 5d]` over `d = −1, +1` symbols, with `c_d = A_d·exp(j2π·d·Δf·T)`, `T` = 1 µs. `A_d` is the fleet response (two complex taps per config); `Δf` is `isi_shift_khz`, drawn per run.
7. **Band ripple.** Convolution with a 301-tap complex FIR, one per config, shared by the fleet.
8. **IQ imbalance.** `I′ = g_I·I`, `Q′ = g_Q·(I·sin φ + Q·cos φ)`, with `g_I = 10^(a/40)`, `g_Q = 10^(−a/40)`, then rescaled to the same power. `a` is `iq_amp_db` and `φ` is `iq_phase_deg`, both drawn per run from the fleet. With `--per-radio-iq-phase` (77_433), `φ` is the radio's July mean plus a fleet run-to-run spread of 0.0028°, and the block is applied first, to the shaped burst, before blocks 2–7. That is where the I/Q modulator sits: the LO's phases (burst transient, phase noise), the PA and the linear response all come after it, so the image goes through them as the signal does. In the default position the image goes through their conjugate. The burst transient's phase then turns the twins' image ratio by about 3° at 77_433 and 18° at 77_2400, and the amplitude imbalance leaks into the measured phase at 0.44° per dB at 77_433. With the block first, the leak is gone (−0.002° per dB). The radios' means differ by 0.007° (sd), and each radio's mean carries to the later session (r 0.76) and to the 40 MS/s session (r 0.98). With `--pa-gain77` the PA then acts on the burst with its image, as in the radio. `--iq-at-modulator` uses the same position with the fleet draws; `--iq-before-pa` puts the block on the PA input, after phase noise. With either, the normalisations after the block include the image, and the I/Q-path term (block 5) is built from the burst without it.
9. **TX LO leakage.** `+ 10^(ℓ/20)·exp(j(θ + 2π·f_o·t))`, added before the carrier offset, so the tone sits `f_o` from it. `ℓ` (dBc) is per radio and drawn per run; `f_o` is a fleet constant per band (−0.54, −0.60, −1.19 Hz); `θ` is uniform per run. On real captures `θ`, measured against the signal at the run's first burst, is a fixed value per radio: it carries from July to the later session (circular r 0.83, 0.68, 0.83, 0.42 at 89_433, 89_2400, 77_433, 77_2400) and wanders 6–17° run to run, against 20–43° between radios. `--leak-phase` draws `θ` per run from a Gaussian around each radio's value, with its measured spread. The centres are the real angles minus the generator's own offset (3–10°, the same for every radio), measured on twins built with `θ` = 0. On this receiver DC sits 15–23 dB below the leakage, and its phase stays uniform per run: it is added after the channel. On real captures the null-tail tone reads 0.2–0.7 dB above the table level, plus a fixed part near −72 dBc (−59 dBc at 77_2400). `--leak-tail-cal` injects that level, so the tone reads as on real captures. With `--leak-before-pa` the PA also acts on the leak: `D = s₀·g·(A(u + l) − A(u) − A(l))` is added to the burst, with `A` the PA of block 4, `u` the PA input at unit data power, `g` the PA's output rescale, and `l` the tone at the PA input, scaled by the DC gain of blocks 6, 7 and the normalisation so the tail reads as without the option. In the burst the DC is then `1 + 2b` times the tone. Where the gain-89 modulation is the gain step (89_915, 89_2400), the cross terms carry the step with the burst; the tone does not. The leak at the PA input does not see the phase noise or the burst transient.
    - **Channel** (`--channel` only). `y[n] = Σ h[l]·x[n − l]` with one tap set from the bank per run (per burst with `--channel-per-burst`), applied to everything transmitted, leakage included. Then the data power is put back unless `--channel-fade`.
10. **Carrier offset.** `×exp(j(2π·ε·f_c·t + φ))`, phase continuous across the bursts of a run. `ε` (ppm) is per radio and drawn per run.
11. **Receiver DC.** `+ D·exp(jθ)`, `D` relative to the data-portion rms, drawn per run from the fleet.
12. **Sampling clock.** Burst `j` is delayed by `τ₀ − ε_c·10⁻⁶·6525·j` samples (6525 = burst spacing). `ε_c` is the clock offset in ppm, tied to the carrier offset; `τ₀` is uniform in ±0.5 sample. The whole-sample part moves the burst, the rest is a 25-tap fractional-delay filter.
13. **Noise.** Complex white Gaussian noise. `snr_db` is the data-portion power over the null-tail power (noise, leakage and DC together) after the receive filter, drawn per run. With `--channel` the tail's first samples also hold data echoes, up to the bank's longest delay (see `--channel` in the options table). The 25 samples between bursts (6525 − 6500, plus the clock drift) are more null tail, as on real captures, where the transmitter loops a 6525-sample file that ends in zeros: the leakage tone, the DC and noise at the burst's level carry on through them. The stored 6500-sample bursts do not include them.
14. **Receiver spur** (default at 433 and 2400 MHz; `--rx-spur` at 915 MHz). One fleet level and phase per config. `×exp(jψ(n))`, `ψ(n) = Σ a_h·sin(2π·h·n/1168 + θ_h)` over `h = 1, 2`, `n` counted from the start of the capture (4.28 kHz and its second harmonic).
15. **Receive filter.** A 601-tap zero-phase FIR fitted to the real null-tail noise spectrum, applied once over the whole capture to signal and noise: flat to 1.7 MHz, then −1.7 dB at 1.80 MHz, −8.4 dB at 1.90 MHz, −24.8 dB at 2.00 MHz, −63 dB at 2.10 MHz, and the BB60C's ~−75 dB stopband beyond 2.15 MHz. The fitted blocks were measured with this filter at the end of their forward model (`"_fit_rx": "tail"` in the ripple file). The generator picks the filter the data folder's fits were made with: data fitted with the elliptic's passband rise divided out of the captures (`_bb60_equalised`, the 2026-10-04 data) get the elliptic response itself, which rises +0.42 dB at 500 kHz. That rise is the elliptic's 1 dB equal ripple and does not appear in real captures.
16. **Post-filter floor.** White noise 45 dB below the in-band noise, present only while a burst is being transmitted.

| Data file | What it sets |
| :--- | :--- |
| `data/radio_characterisation.json` | Per-run measurements (clock, IQ, SNR, ...) that set each parameter's centre and spread. Each radio's first capture session, as for every fit. |
| `data/isi_taps.json` | Per radio/config: ISI taps, PA cubic and burst transient. |
| `data/srrc_ripple_per_config.json` | Common-mode band ripple, one FIR per config. |
| `data/pn_curves.json` | Phase noise: one curve per radio/config (1.5 Hz–500 kHz), drawn as one process per run. By default every radio uses the fleet's median curve, except the radios listed in `own_curve_default` (five at 89_2400). |
| `data/srrc_preamble_transient.json` | Measured burst transient over the preamble, per config. |
| `data/pa_gain_mod.json` | Gain-89 modulation: the I/Q-path terms used by default at 89_433, with each radio's counter-rotating pair, and the fleet-wide gain-step model with the measured broadband shape for `--pa-mod-shaped`. |
| `data/lo_leakage.json` | TX LO leakage level and precise carrier offset, per run. |
| `data/rx_spur.json` | Receiver phase spur, used by default at 433 and 2400 MHz and with `--rx-spur`. |
| `data/bb60_rx_fir_5msps_n10.npy` | BB60C anti-alias response, an order-10 elliptic fitted to the measured one; its stopband sets the receive filters' stopband. |
| `data/bb60_rx_fir_tail_5msps.npy` | Receive filter fitted to the real null-tail spectrum. The shipped fits were made with it, so signal and noise go through it. |
| `data/pa_quintic.json` | Per-radio quintic at 89_433 and 89_915, and the cubic shift of the joint fit, used only with `--pa-quintic`. |
| `data/pa_77.json` | Per-radio cubic at gain 77, used only with `--pa-gain77`. |
| `data/pn_far.json` | Phase-noise level from 0.5 to 1.5 MHz per radio at 2400 MHz, used only with `--pn-far`. |
| `data/pn_curves_fs.json` | Phase noise at the sample rate: one curve per radio/config to 2.5 MHz, used only with `--pn-sample-rate`. Its `inputs` key holds the md5 of every file it was fitted from (`analysis_scripts/fit_pn_curve_fs.py`). |
| `data/static_swing.json` | The four constants of `--static-swing` at 89_433 (real July minus twin), used only with that option. Its `inputs` key holds the md5 of every input. |
| `data/leak_tail_cal.json` | Leakage gain and fixed tone part per config, used only with `--leak-tail-cal`. |
| `data/leak_phase.json` | Leakage angle per radio at 433 and 2400 MHz (centre and run-to-run spread), used only with `--leak-phase`. |
| `data/channels/chan_*.npz` | Channel tap banks for `--channel`: 2000 realisations each of a 3GPP TDL model (Sionna `tr38901.TDL` sampled at 5 MS/s by `cir_to_time_channel`); `chan_mix_5msps.npz` holds 2004, 334 from each of six of them (no channel, TDL-D 30, TDL-A 30, TDL-A 100, TDL-D 300, TDL-A 300 ns), zero-padded to one tap length. Each bank stores the taps (zero delay = the model's first path), and each realisation's gain and mean and rms delay. `make_channel_bank.py` rebuilds them (needs Sionna). `channel_bank.py` applies them (NumPy only). `check_channel_bank.py` checks them. They are read from `data/channels/` beside the script, not from `SG_DATA_DIR`; the environment variable `SG_CHANNEL_DIR` points elsewhere. At speed 0, Sionna still builds each path from 20 sinusoids, so path amplitudes are close to Rayleigh, not exactly Rayleigh. At 5 MS/s a sample is 200 ns, so a 30 ns delay spread is flat fading and selectivity grows with delay spread. Median peak-to-peak response over ±0.675 MHz: 1.2 dB at TDL-A 30 ns, 9.4 dB at 300 ns, 28.8 dB at 3000 ns. |
| `data/repeat_log.json`, `data/fitted_blocks_30BF779_89_433.npz` | Data for the cross-session and fidelity figures. |

Each fitted file records the measurements it came from and how. A missing data file stops the generator with the file's name, except the files read only by an opt-in, which are checked when that option is used. `rx_spur.py` estimates, removes or adds the receiver spur on any capture.

### Parameter count

Real-valued numbers, default settings.

**Per radio and config (9):**

| Block | Parameters |
| :--- | :--- |
| PA cubic *b* (complex) | 2 |
| Carrier offset: centre and run-to-run spread | 2 |
| Clock offset from the carrier offset | 1 |
| TX LO leakage: centre, spread, bounds | 4 (8 where a two-state mixture is used) |

The shipped data has 144 radio/config profiles (24 radios), so about 1,300 per-radio numbers, plus the own phase-noise curves (19 each) of the five radios with fast phase noise at 89_2400. `--per-radio-pn`, `--per-radio-transient` and `--per-radio-nuisance` add each radio's own phase-noise curve (19), transient level (1) and ISI shift (1). `--pa-quintic` and `--pa-gain77` add a complex PA term per radio (2), `--pn-far` a phase-noise level (1), and `--leak-phase` the leakage angle and its spread (2).

**Shared by all radios, per config:**

| Block | Parameters |
| :--- | :--- |
| Band ripple | 48 (24 complex frequency bins, applied as a 301-tap FIR) |
| Phase-noise curve (fleet median) | 19 (levels at 1.5 Hz–500 kHz) |
| Burst-transient shape (complex cubic), and the level's mean and spread | 6 + 2 |
| Post-PA response: two fixed taps at ±1 symbol, slid in frequency by `isi_shift_khz` | 4 |
| Preamble transient profile | 10 |
| Gain-89 modulation | 89_433: rate, start phase and its spread, strength, and 4 more (scale, three complex term ratios), with each radio's counter-rotating pair; elsewhere 11 (rate, gain step, complex cubic swing, two complex tap swings, swing depth, start phase and its spread), and 3 more with `--pa-mod-full` (in-band depth, broadband rms on the preamble and on the data) |
| Leakage tone offset from the carrier | 1 per band |
| Fleet pools: IQ imbalance, receiver DC | 3 × 101 quantiles |
| SNR range, carrier drift, ISI shift spread | 4 |
| Receiver spur (default at 433 and 2400 MHz) | 4 |

The BB60C anti-alias filter is a measured receiver response.

With `--per-radio-nuisance`, each radio/config also carries its own IQ imbalance (4), SNR (2), receiver DC (1) and carrier-offset memory (1), while the fleet pools and SNR range are not used.

## Results

One radio, 30BF7B6, in all six configurations: a real capture from the session its fits come from, against the generator's output for that radio (`--per-radio-nuisance`, so SNR and the other nuisance terms are the radio's own), demodulated the same way, with the receiver spur removed from the real capture.

**Spectrum.** The in-band shape, the noise floor and, at gain 89 (433 and 915 MHz), the PA's spectral regrowth all line up.

<p align="center"><img src="figures/results_30BF7B6_psd.png" width="760" alt="30BF7B6 power spectrum, real against synthetic, six configurations"></p>

**Constellation.** The synthetic clusters reproduce the real shapes, including the elongated gain-89 clusters.

<p align="center"><img src="figures/results_30BF7B6_constellation.png" width="760" alt="30BF7B6 (+,+) constellation cluster, real against synthetic, six configurations"></p>

**Per-symbol deviation.** The tangential and radial spreads are within about 12 % of real in every configuration. The synthetic constellation is slightly tighter in most of them, most at 77 / 2400 MHz (2.65° against 2.89° tangential); at 89 / 433 MHz it is 3.31° against 3.52°.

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

- **Bursts are slightly too clean.** Measured before 2026-11-17 with the gain-step model: the burst-to-burst deviation is 0.5–1 dB below real at gain 77 and 1–2.5 dB at gain 89, the gain-89 AM/AM droop is off by 0.2–0.35 dB, and within a run the per-symbol spread is about 8–9 % narrower than real throughout the gain-89 modulation cycle. These still hold at 89_915 and 89_2400, where the model is unchanged. The default's wider SNR range masks the burst-to-burst part. At 89_433 the 2026-11-17 default closes the amplitude and phase scatter gaps to real July (−0.04 % and +0.03°, radios in the real order, r 0.97), and the burst-to-burst deviation from the run's mean burst matches real within 0.1 dB (−22.48 dB against −22.56 dB of the signal). Still short there: the two parts that turn at twice the modulation rate are about 5 dB weak, and the phase width swings about twice as much as on real (block 5). The per-symbol spread figure has not been re-measured at 89_433.
- **The 89_433 cubic reads low.** The gap depends on how it is measured:
  - **Burst features against the mean of real July runs 21-100:** under the 2026-11-17 default, alone or with the closest-match row, every radio's cubic reads 0.0029 low, about half a radio sd (0.0021 with the earlier gain-step model). With the closest-match flags of 2026-11-11 (`--pa-quintic --pa-mod-shaped --leak-tail-cal`) it read 0.0056 low, and scaling every radio's cubic by 1.03 removed it. That scaling is an option of the measurement repository's dataset builder (`--pa-b-scale`), not of this generator.
  - **Against one real run with the same payload:** 0.0027 low, removed by 1.014 (CHANGELOG 2026-11-11).
  - The previous recipe used 1.025, and the value to use is chosen on dev-session scoring.
- **In-burst frequency pull is not modelled.** While transmitting data, real radios sit about 7 ppb below their long-term frequency.
- **Phase noise above ~200 kHz** is below the thermal noise at 2400 MHz and on some 89_433 radios, so there the curve is set by the total in-burst variance and a no-rise constraint. Above 500 kHz the curve carries nothing; `--pn-far` adds the measured level at 2400 MHz.
- **89_433 phase-noise level with `--per-radio-nuisance` or `--per-radio-pn`.** Both options draw each radio's own curve. One failed per-run fit (30ECB71, run 60) puts that radio's stored level at 10 kHz 35 dB below the fleet (−126 dB against −91 dB; the other 23 radios lie within 0.4 dB). The level rule then keeps each radio's own level at 89_433, where the fleet-mean level is intended. The default draws the fleet curve at 89_433 and is unaffected. The synthetic set of the "Radio identification" table was built with `--per-radio-nuisance` and carries this. A fix will change the output of these two options.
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

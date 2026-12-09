# Reproduce the radio identification table

This folder reproduces the table "Radio identification with synthetic training data" in the main [README](../README.md#radio-identification-with-synthetic-training-data). The setup and the limits of the test are below.

## Setup

- **Real data.** One recording session, 100 runs of 50 bursts per radio. Runs 1–10 and 21–90 are for training and runs 91–100 for testing.
- **Synthetic data.** 100 runs of 50 bursts per radio from this generator, with each radio's own measured values and run-to-run spreads (`--per-radio-nuisance --match-captures`), generated before 2026-12-06 with the earlier block order (`--iq-after-pa --leak-after-pa`) and the `--match-captures` list of 2026-11-17 (`--old-match-captures` from 2026-12-09). Blocks that the generator models as common to the fleet stay common. The burst sets were cut with the measurement repository's dataset builder, which generates each run as 762 bursts and keeps 50 evenly spread bursts, as the real sets were sampled. 80 of the 100 runs are used for training, as for the real data. The per-radio and fleet values behind this set were refitted on the training runs only, runs 1–10 and 21–90; Limits of this comparison lists what still rests on the whole session. That fit is a separate data folder, `heldout_data_89_433.zip` in the release; the generator reads it when the environment variable `SG_DATA_DIR` points to the unpacked folder.
- **Real + synthetic.** Each training batch holds equal numbers of real and synthetic runs per radio.
- **Network.** A ResNet-18-style 1-D encoder that turns a burst into a vector of 128 numbers, trained for 4000 steps with the same settings in every row. The last checkpoint is used.
- **Inputs.** Raw IQ is the burst as received, with its carrier frequency offset. The residual is the burst with the carrier frequency offset removed and the fitted transmitted burst subtracted.
- **Enrolment and scoring.** In every row, each radio is enrolled with its real runs 21–30: the mean vector over those runs is its reference. A test run of 50 bursts is assigned to the closest reference. The 12-radio column scores the same networks on a fixed subset of 12 radios.

## Limits of this comparison

- One configuration, one recording session and two training seeds. The test runs come from the same session as the training runs.
- The synthetic set was built from a fit without the test runs: every per-radio and fleet value the synthetic radios read at this configuration comes from runs 1–10 and 21–90. Four things still rest on the whole session:
  - the two receive filters and the level of the post-filter floor, which belong to the receiver and are the same for every radio;
  - the choices of model: the I/Q-path product for the gain-89 modulation, the quintic order of the PA, and the list of options behind `--match-captures`;
  - one correction of the 89_433 phase-noise curves, which was measured on synthetic bursts built from the whole-session fit;
  - the leakage angle of one radio, 30EAE3E, where the refit's estimator differs from the shipped value by 1.6° on the same runs.
- An earlier version of this table used the generator fitted on the whole session: 76 % for synthetic only and 80 % for real + synthetic (24 radios). Its files are in the [classifier-repro-v1 release](https://github.com/SuperStupidness/RF-Fingerprint-Synth/releases/tag/classifier-repro-v1). Against the data shipped at the time, three changes at 89_433 that follow from the change of runs are worth naming: every radio's phase-noise level is the fleet mean (the shipped data give it too since one failed fit was left out on 2026-12-06), the top of the phase-noise curves moved (500 kHz by a median of 3.4 dB), and the leakage tail calibration gain is −0.11 dB in place of −0.01 dB. The two versions of the table differ by about as much as two seeds do.

## Reproduce the table

```bash
pip install -r classifier_repro/requirements.txt
python classifier_repro/reproduce_classifier_table.py --assets ASSETS
```

`ASSETS` is the folder that holds `classifier_checkpoints_v2.zip` and `classifier_eval_bursts_89_433.zip` of the [classifier-repro-v2 release](https://github.com/SuperStupidness/RF-Fingerprint-Synth/releases/tag/classifier-repro-v2), unpacked (1.4 GB). It holds the trained networks and the real bursts they are scored on.

The script runs on a CPU in about 40 minutes with four threads and needs about 3 GB of memory. `--smoke` runs the whole pipeline in seconds on made-up data.

## The download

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

**`heldout_data_89_433.zip` (49 MB): the generator data behind the synthetic sets.** The script does not need it. It is the generator's data folder refitted on the training runs only (runs 1–10 and 21–90); the synthetic bursts the networks were trained on were generated from it, with `SG_DATA_DIR` pointing to the unpacked folder. Each refitted file has a `.provenance.json` beside it that names its inputs and runs.

The first version of the table, with the generator fitted on the whole session, is commit `64415a9` with the [classifier-repro-v1 release](https://github.com/SuperStupidness/RF-Fingerprint-Synth/releases/tag/classifier-repro-v1).

## What the script does

It scores the ten trained networks on the real bursts. It trains nothing.

1. Checks every downloaded file against `classifier_repro/assets_md5.txt`.
2. Loads the real bursts of the 24 radios.
3. For each network, passes the enrolment and test bursts through it, so that each burst becomes a vector of 128 numbers. For the residual networks it first removes the carrier frequency offset and subtracts the fitted transmitted burst.
4. Averages each radio's enrolment vectors into one reference per radio.
5. Adds up the 50 vectors of each test run and assigns the run to the radio whose reference is closest in direction.
6. Counts the share of test runs assigned to the right radio, over all 24 radios and over the subset of 12.
7. Prints the table with each seed and the mean, writes `table.txt` and `picks.csv` (the radio chosen for every test run), and reports whether they equal `expected_table.txt` and `expected_picks.csv`.

## Files in this folder

| File | Content |
| :--- | :--- |
| `reproduce_classifier_table.py` | The script. |
| `test_reproduce_classifier_table.py` | Its tests. They need `torch` and are skipped where it is not installed. |
| `model.py`, `features.py` | Unchanged copies of the training code: the network and the residual input. |
| `make_july_eval.py` | The script that cut the real evaluation bursts from the real captures. The captures themselves are not public. |
| `assets_md5.txt` | The md5 of every file inside the two archives. |
| `expected_table.txt`, `expected_picks.csv` | The table and the per-run picks the script should print. |
| `requirements.txt` | `numpy` and `torch`. |

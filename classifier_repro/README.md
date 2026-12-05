# Reproduce the radio identification table

This folder reproduces the table "Radio identification with synthetic training data" in the main [README](../README.md#radio-identification-with-synthetic-training-data). The setup and the limits of the test are described there.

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

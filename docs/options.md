# Command-line options

`python synth_dataset.py -h` lists the same groups. Block numbers refer to [`signal_chain.md`](signal_chain.md).

```bash
# preview the profile and variation spec
python synth_dataset.py --radio 30BF7B6 --config 77_433 --dry-run

# generate 2 runs of 6 bursts
python synth_dataset.py --radio 30BF7B6 --config 77_433 --runs 2 --bursts 6 --out ./out
```

`--config` is `<gain>_<band MHz>`: gain 77 or 89, band 433, 915 or 2400. `--dry-run` prints the profile and variation spec and writes nothing.

## Variation

What is per radio and what is drawn from the fleet. The default split is the table "Fingerprint-only variation" in the [README](../README.md#fingerprint-only-variation-default).

| Flag | Effect |
| :--- | :--- |
| `--per-radio-nuisance` | Every impairment at this radio's own measured spread, in place of the fleet's (ISI shift, IQ imbalance, receiver DC, SNR, carrier-offset spread). It also gives the radio its own phase-noise curve (block 3) and its own burst-transient level (block 2). |
| `--per-radio-pn` | Every radio's own phase-noise curve, in place of the fleet median (block 3). By default only five radios keep their own, at 89_2400: 30BF779, 30BF795, 30BF7BE, 30ECBC5 and 30ECB71, which have faster phase noise above 100 kHz. |
| `--per-radio-transient` | This radio's own burst transient level, fixed, in place of a per-run fleet draw (block 2). |
| `--snr-drop-db X` | How far below the fleet's 10th-percentile SNR the per-run SNR reaches (default 10 dB). It acts in the default fingerprint-only variation and has no effect with `--per-radio-nuisance`. |

## Optional blocks

| Flag | Effect |
| :--- | :--- |
| `--no-gain89-mod` | Leave out the gain-89 modulation (block 5). |
| `--rx-spur` | Add the BB60 receiver's phase spur at 915 MHz too (block 14). It is on by default at 433 and 2400 MHz, as real captures carry it there. |
| `--channel NAME` | A propagation channel from a tap bank in `data/channels/`, for example `--channel tdla_300ns`. Off = no channel. See "The channel option" below. |
| `--channel-per-burst` | With `--channel`: a new realisation every burst. |
| `--channel-fade` | With `--channel`: the SNR follows the channel gain. |

### The channel option

- **Banks.** TDL-A at 30/100/300/1000/3000 ns delay spread, TDL-D at 30/300 ns, and `mix` (equal shares of no channel, TDL-D 30, TDL-A 30, TDL-A 100, TDL-D 300 and TDL-A 300 ns).
- **Where it sits.** Applied after the TX leakage and before CFO, RX DC, clock and noise.
- **Draws.** One realisation per run, drawn independently for each radio and config; the data power is restored, so the SNR is as set. `--channel-per-burst` draws a new realisation every burst. `--channel-fade` lets the SNR follow the channel gain.
- **Ground truth.** It adds `chan_idx`, `chan_seed`, `chan_gain_db` (the bank's wideband gain), `chan_fade_db` (the in-band power change the bursts saw, mean over the run) and `chan_rms_delay_ns`; with `--channel-per-burst` also `chan_fade_db_burst`, one value per generated burst (its SNR shift under `--channel-fade`). `profile.json` records the bank file used.

What to watch for when reading a channel run:

- **Null tail.** The leakage tone goes through the channel, so a channel run's null-tail SNR and tone level do not read back `snr_db` and `lo_leak_dbc`. Data echoes also spill into the start of the null tail, up to the bank's longest delay (151 samples at TDL-A 3000 ns, 55 at 1000 ns, 25 or fewer for the rest): there the tail sits up to 20 dB above the noise, so a null-tail estimator should start after it.
- **Burst detection.** With `--channel-per-burst --channel-fade`, a burst detector run on the output (such as the real captures' peak finder) misses the deeply faded bursts. A set extracted that way holds mostly the stronger bursts, and its runs have uneven numbers of bursts.
- **CFO estimation.** An x^4 CFO estimator with an unbounded peak search can lock onto a symbol-rate sideline under strong selectivity (TDL-A 1000 and 3000 ns: about +249 kHz). Limit the search to the plausible CFO range (e.g. ±25 kHz).

## Closer match to real captures

Opt-in; each brings one block closer to the real radios. A closer match has not always made better training sets (see [`training_sets.md`](training_sets.md)).

| Flag | Effect |
| :--- | :--- |
| `--match-captures` | The flags below that bring the twins closest to real captures for the config being generated (table under "Closest match to the real captures" in [`training_sets.md`](training_sets.md)). None at 915 MHz. |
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

## Earlier versions

Options that reproduce earlier versions bit for bit still work but are not listed here or in `-h`; [`CHANGELOG.md`](../CHANGELOG.md) lists them under "Reproducing earlier versions". `--no-pa-mod`, `--pa-77` and `--leak-cal` are accepted as the earlier spellings of `--no-gain89-mod`, `--pa-gain77` and `--leak-tail-cal`.

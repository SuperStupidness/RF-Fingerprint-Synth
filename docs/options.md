# Command-line options

`python synth_dataset.py -h` lists the basics, the variation options, the optional blocks and `--match-captures`; `python synth_dataset.py --help-advanced` lists every option below. Block numbers refer to [`signal_chain.md`](signal_chain.md).

```bash
# preview the profile and variation spec
python synth_dataset.py --radio 30BF7B6 --config 77_433 --dry-run

# generate 2 runs of 6 bursts
python synth_dataset.py --radio 30BF7B6 --config 77_433 --runs 2 --bursts 6 --out ./out
```

`--config` is `<gain>_<band MHz>`: gain 77 or 89, band 433, 915 or 2400. `--dry-run` prints the profile and variation spec and writes nothing; a normal run prints a short summary. `--list-radios` lists the radios and the configs each has, then exits; other options are ignored. With no options at all the script prints its usage and the quick start, and writes nothing.

One `--seed` gives every radio the same carrier phase, sampling offset and SNR (with `--no-match-captures` also the leak angle and IQ imbalance), so give each radio of a set its own seed. A relative `--out` is taken from the folder the command is run from; the runs, `profile.json` and `ground_truth.json` go in `<out>/<radio>/<config>/`, so one `--out` holds a set of radios. A radio/config folder that already holds a set (a `profile.json` or a `run_NNN` folder) stops the run before anything is written. Without `--out` the set goes in `New_captures/4QAM_<radio>syn_sweep_<UTC date>_<time>_syn/<config>/`, the layout of a real sweep, which already names the radio.

## Variation

What is per radio and what is drawn from the fleet. The default split is the table "Fingerprint-only variation" in the [README](../README.md#fingerprint-only-variation-default).

| Flag | Effect |
| :--- | :--- |
| `--per-radio-nuisance` | Every impairment at this radio's own measured spread, in place of the fleet's (ISI shift, IQ imbalance, receiver DC, SNR, carrier-offset spread). It also gives the radio its own phase-noise curve (block 4) and its own burst-transient level (block 3). |
| `--per-radio-pn` | Every radio's own phase-noise curve, in place of the fleet median (block 4). By default only five radios keep their own, at 89_2400: 30BF779, 30BF795, 30BF7BE, 30ECBC5 and 30ECB71, which have faster phase noise above 100 kHz. |
| `--per-radio-transient` | This radio's own burst transient level, fixed, in place of a per-run fleet draw (block 3). |
| `--snr-drop-db X` | How far below the fleet's 10th-percentile SNR the per-run SNR reaches (default 10 dB). It acts in the default fingerprint-only variation and has no effect with `--per-radio-nuisance`. |

## Optional blocks

| Flag | Effect |
| :--- | :--- |
| `--no-gain89-mod` | Leave out the gain-89 modulation (block 7). |
| `--rx-spur` | Add the BB60 receiver's phase spur at 915 MHz too (block 14). It is on by default at 433 and 2400 MHz, as real captures carry it there. |
| `--no-rx-spur` | Leave the receiver spur out at 433 and 2400 MHz too, the command line's default before 2026-11-18 (`rx_spur=False` from Python). `--help-advanced` lists it. |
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

Each brings one block closer to the real radios. Since 2026-12-09 a plain run takes the config's set below (the match set), from the command line and from Python (`profile_from_log`, `match_captures=None`); `--no-match-captures` (`match_captures=False`) gives the chain without them, the default before, and each flag can then be given alone. A closer match has not always made better training sets (see [`training_sets.md`](training_sets.md)).

| Flag | Effect |
| :--- | :--- |
| `--match-captures` | The default: the flags below that bring the twins closest to real captures for the config being generated (table under "Closest match to the real captures" in [`training_sets.md`](training_sets.md)): `--no-rx-dc --hw-frame --leak-pn` at every config, `--leak-lattice --inburst-leak --hw-image --hw-swing` where the lattice runs, and the config's own. A listed flag the run cannot take with the options given is left out and named. `--old-match-captures` gives the list of 2026-11-17 ([`CHANGELOG.md`](../CHANGELOG.md#reproducing-earlier-versions)). |
| `--pa-quintic` | 89_433, 89_915. Each radio's measured quintic term on top of the cubic (block 6). |
| `--pa-gain77` | Gain 77. Each radio's small measured cubic in place of 0 (block 6). |
| `--per-radio-iq-phase` | 77_433. Each radio's measured IQ phase imbalance in place of the fleet draw, applied as given at the modulator, without the inverse calibration (block 2, `data/iq_phase.json`). Amplitude keeps its draw. |
| `--iq-at-modulator` | The IQ block where the default puts it, at the modulator, with the stored values applied as given, without the inverse calibration through the PA (block 2). Not with `--per-radio-iq-phase` or `--iq-before-pa`. |
| `--iq-before-pa` | The IQ block on the PA input, after block 4 and before block 6, with the values as given, so the image goes through the PA, the linear response and the ripple but not the LO's phases (block 2). Round trip, run with the leak after the PA (`--leak-after-pa`), passes at 89_433 and 89_915; not resolved at 89_2400, where the effect is below what the estimator resolves in 10 runs. |
| `--pn-far` | 2400 MHz. Phase noise from 0.5 to 1.5 MHz, above the curve's end (block 4). |
| `--pn-sample-rate` | Phase noise drawn at the sample rate from `data/pn_curves_fs.json`, with curves to 2.5 MHz (block 4). Not with `--pn-far` or `--per-burst-pn`. |
| `--leak-tail-cal` | 433 and 2400 MHz. Leakage injected so the null-tail tone reads as on real captures (block 5). |
| `--leak-phase` | 433 and 2400 MHz. The leakage angle relative to the signal drawn around each radio's measured value, in place of uniform (block 5). |
| `--leak-lattice` | 89_433, 77_433, 89_915, 77_915 and 89_2400, the table's 24 radios. Each run's leak from the radio's measured states (block 5, `data/leak_lattice_table.json`): the steady LO part or a DC-correction state one converter step from it, picked per run with its measured weight, plus the scatter inside the state, at the angle the run's clock sets: the states' axis lies at (P + q0) / 4 against the carrier, with q0 measured per config and P the phase of the swing, which the capture start sets. At gain 89 P is read from the run's swing, whose start phase is the fleet's draw as without the option; at gain 77 P is drawn around the fleet's start phase. In place of the level and angle draws, so `--leak-tail-cal` and `--leak-phase` do nothing with it. Not with `--old-leakage`; at gain 89 not with `--no-gain89-mod`, `--pa-mod-full` or `--pa-mod-shaped`; at gain 77 not with `--pa-mod-full` or `--pa-mod-shaped`. 77_2400 is measured but left out: its states do not sit one step apart. |
| `--no-rx-dc` | No receiver DC, as on the real captures at all three bands (block 11). |
| `--hw-frame` | One clock for the terms fixed in the transmitter's I/Q frame. UHD's FPGA turns the samples at f_d against the LO, the remainder of the synthesiser's tuning on the FPGA's frequency word (UHD up to 4.9, 40 MHz tick: +0.540, +0.596 and +1.192 Hz at 433, 915 and 2400 MHz, as measured on the real captures), so the leak turns at −f_d and the gain-89 swing at −4 f_d (blocks 5 and 7). Each run draws one capture delay in seconds, which sets the swing's start and, with `--leak-lattice`, the leak's clock at both gains. Not with `--old-leakage`. [`transmitter_frame.md`](transmitter_frame.md) explains the turns. |
| `--inburst-leak` | With `--leak-lattice`. The leak under the burst from its own per-radio table (block 5, `data/inburst_dc_table.json`): on real captures it moves only 0.2–0.3 of the tail's converter step from run to run, and the rest is a per-radio part. Each run's in-burst leak is that part plus the run's tail vector times a slope per config, plus a small scatter, turning with the leak. The null tail and the gaps are unchanged. |
| `--leak-pn` | The leak takes the burst's phase noise, as the LO it is (block 5): the tone in the burst and the null tail, its PA cross terms, the `--inburst-leak` term, and the gap leak. On real captures the leak stays coherent with the carrier through a run. Not with `--per-burst-pn`. |
| `--hw-swing` | With `--leak-lattice` and `--hw-frame`. The gain-89 swing in the transmitter's frame (block 7c, `data/swing_kap_table.json`): a `conj(s)³` term, sized from the run's own PA where it compresses and at the measured floor elsewhere, and the breathing of the compression curve at the measured ratios, both turning at four times the leak's rate with the run's clock. It replaces the cubic swing of block 7 (at 89_433 the whole of block 7a), sets block 7's gain step and tap swing at 89_915 and 89_2400 to what the swing leaves of their measured values, and gives gain 77 its swing. Not with `--pa-mod-full`, `--pa-mod-shaped` or `--static-swing`. |
| `--hw-image` | With `--leak-lattice`. The IQ image at the modulator, turning at twice the leak's rate with the run's clock, from its own per-radio table (block 2, `data/iq_image_table.json`), in place of the IQ block in the carrier frame. It passes the PA as the real one does. Not with `--iq-after-pa`, `--iq-before-pa`, `--iq-at-modulator` or `--per-radio-iq-phase`. |
| `--pa-mod-full` | Earlier extension of block 7: adds an in-band-only cubic swing and a broadband part at gain 89, and turns the modulation on at gain 77. At 89_433 it brings back the earlier gain-step model in place of the default I/Q-path block. |
| `--pa-mod-shaped` | Earlier extension of block 7 (89_433): `--pa-mod-full` with the broadband part drawn with its measured spectrum and envelope dependence, in place of the default I/Q-path block. |
| `--static-swing` | 89_433, with the default I/Q-path block: a symbol-level stand-in for the parts of the gain-89 modulation the default leaves out. It adds the burst's fixed distortion (PA, ISI, settling, ripple), in the signal band, times the modulation phasor once and twice per cycle, at the size measured on real captures (block 7, `data/static_swing.json`). Not with `--gain-step-mod`, `--pa-mod-full`, `--pa-mod-shaped` or `--no-gain89-mod`. |

## Earlier versions

Options that reproduce earlier versions bit for bit still work but are not listed here or in `-h`, apart from `--no-match-captures` above; [`CHANGELOG.md`](../CHANGELOG.md) lists them under "Reproducing earlier versions". `--no-pa-mod`, `--pa-77` and `--leak-cal` are accepted as the earlier spellings of `--no-gain89-mod`, `--pa-gain77` and `--leak-tail-cal`. `--leak-before-pa` changes nothing on its own: the leak has entered the PA by default since 2026-12-06. It still stops with `--leak-after-pa`, and where the PA is not the cubic. Runs made before the fourth update of 2026-12-06 with `--iq-at-modulator` or `--iq-before-pa` had the leak after the PA; add `--leak-after-pa` to reproduce them.

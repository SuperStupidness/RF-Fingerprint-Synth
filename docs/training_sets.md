# Matching real captures, and training on twins

What the opt-in options do to the match with real captures, and to networks trained on the generator's output. Block numbers refer to [`signal_chain.md`](signal_chain.md); the options are listed in [`options.md`](options.md). Every result on this page was made before 2026-12-06, with the IQ block after the band ripple and the leak after the PA; `--iq-after-pa --leak-after-pa` give that order.

On this page:

- [Closest match to the real captures](#closest-match-to-the-real-captures)
- [Effect on training sets (89_433)](#effect-on-training-sets-89_433)
- [Phase-noise curves at 89_2400](#phase-noise-curves-at-89_2400)

## Closest match to the real captures

A plain run takes the flags of the config being generated (the match set, the default since 2026-12-09; `--match-captures` before; `--no-match-captures` leaves them out). From 2026-12-09 they include the transmitter-frame flags ([`transmitter_frame.md`](transmitter_frame.md)): `--no-rx-dc --hw-frame --leak-pn` everywhere, and `--leak-lattice --inburst-leak --hw-image --hw-swing` where the lattice runs, which then sets the leak's level and angle in place of `--leak-tail-cal --leak-phase`. Per config:

| Config | Flags |
| :--- | :--- |
| 89_433 | `--pa-quintic`, the seven transmitter-frame flags |
| 89_915 | the seven transmitter-frame flags |
| 89_2400 | `--per-radio-pn --pn-far`, the seven transmitter-frame flags |
| 77_433 | `--pa-gain77`, the seven transmitter-frame flags |
| 77_915 | the seven transmitter-frame flags |
| 77_2400 | `--pa-gain77 --per-radio-pn --pn-far --leak-tail-cal --leak-phase --no-rx-dc --hw-frame --leak-pn` |

The list of 2026-11-17 (`--old-match-captures`) had no flags at 915 MHz and `--leak-tail-cal --leak-phase` in place of the transmitter-frame flags at 433 and 2400 MHz. The measured gaps below were made with it. Those flags close the gaps in spectral regrowth and tail tone between generated and real radios, measured with the same burst features on both. At 89_433 they raise the amplitude and phase scatter slightly above the real level (+0.06 %, +0.05°).

### Measured gaps

Twins of the 24 radios at each radio's July null-tail SNR (20 runs of 50 bursts) against real July runs 21–100, with today's defaults; fleet median of the per-radio gap, with r over radios in brackets:

| Burst feature | 89_433 default | 89_433 flags | 89_2400 default | 89_2400 flags |
| :--- | :--- | :--- | :--- | :--- |
| Spectral regrowth | −0.19 dB (0.93) | −0.05 dB (0.93) | −0.11 dB (0.78) | +0.04 dB (1.00) |
| Tail tone | −0.12 dB (0.98) | −0.00 dB (0.98) | −0.52 dB (0.99) | +0.01 dB (0.99) |
| PA cubic, real part | +0.003 (1.00) | +0.003 (1.00) | 0.000 (1.00) | 0.000 (1.00) |
| Amplitude scatter | −0.04 % (0.97) | +0.06 % (0.97) | −0.01 % (0.99) | −0.01 % (0.99) |
| Phase scatter | +0.02° (0.97) | +0.05° (0.97) | −0.09° (0.98) | −0.08° (0.96) |

- The quintic, the per-radio pair and the leakage tables are fitted to the July runs these checks compare against, so the order figures show that the fit is reproduced.
- On real captures the amplitude and phase scatter stay with the radio from July to a later session (r 0.99 and 0.91).
- The leakage angle per radio matches July within 2° (r 0.99–1.00).

### Left out of the list

The per-radio transient (`--per-radio-transient`) was tested at 89_2400 and left out of the list: it changes the start-of-burst phase profile's gap to July by 0.0007 rad, inside the uncertainty of the 20-run mean (0.0011 rad), and no burst feature by more than its own uncertainty. The twins miss the real start-of-burst phase profile by 0.04–0.06 rad in its first 40 samples, the same shape for every radio, with or without it.

### The list as a training recipe

The list was also tried as a training recipe, with nets trained on twins only and scored on real captures of 12 radios over 5 seeds.

- At 89_433 it costs and gains nothing: 69.2 % on the later session and 32.8 % on HR, against 70.5 and 72.2 % on the later session and 36.7 and 36.8 % on HR for two builds of the recipe without it, within the seed ranges.
- At 89_2400 it raises the score on the July captures the list was chosen against (86.5 % per run against 74–78 %) and changes nothing on the later session (56.1 %) or the 40 MS/s session (55.1 %).

## Effect on training sets (89_433)

### Setup

- Nets were trained on twins only and scored on real captures of 12 radios (12-way, chance 8 %, 5 seeds each).
- Twin recipe: 300 runs of 20 bursts per radio, `--widen pn=1,pa=0.7`. `--widen` is an option of the measurement repository's dataset builder, which is not public; the numbers on this page were measured with its sets. The PA widening is an allowance for the change between sessions.
- [`examples/labelled_bursts.py`](../examples/labelled_bursts.py) does the builder's widening with the generator's variation spec and leaves out its other steps (the PA quintic's shift, payload pools, `--neutralise`, `--population`, burst detection). No network has been trained on its output.
- Scores are per-run accuracy, mean over seeds, on a session recorded weeks later, on a session recorded at 40 MS/s (HR), and on held-out runs of the July session the twins were fitted to.
- The kept checkpoint is chosen on July validation runs, so the July column reads somewhat high.
- The first row is the same net trained on real July bursts (2 seeds): it scores 100 % on July and much less on the later sessions, so the July column says little about how a set carries to a new session.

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

These are results on the dev sessions at one config; the 89_2400 result is [below](#phase-noise-curves-at-89_2400).

### What sets the score

- The model of the gain-89 modulation sets most of the score.
- Of the other options, only `--pa-quintic` changed the nets.
- The per-radio transient, per-radio phase noise and the two leakage options stayed within the seed spread.
- On the HR session, no set without the quintic beat `--pa-mod-full`.

### PA widening

- With the I/Q-path block, 0.35 and 0.7 give the same scores within the seed ranges (later session 64 / 63 %, HR 28 / 25 %); 1.0 is lower on the later session (56 %) and the same on HR (24 %).
- Without PA widening the nets fit the July session (later 52 %, HR 15 %).

### The quintic

- On the HR session it moved the score from 25 % to 34 %, with overlapping seed ranges (20–36 % and 27–40 %).
- On the July held-out runs it lowered the score from 96 % to 86 %, and the seed ranges overlap only between 89 and 96 %. Per burst the drop is 71 % to 52 %.
- In this recipe the cubic is redrawn per run while the quintic stays fixed per radio, and on real radios the two move together (r −0.80 between their real parts).
- At the same spread as the I/Q-path row (`pa=0.7`, built as `pa=0.3` with the earlier unit), the quintic set scores 70 % on the later session and 32 % on HR against 63 % and 25 %, and 69 % per burst on July against 71 %. These session gains are within the seed ranges.
- At the larger draw (`pa=1.6`, built as `pa=0.7` with the quintic and the earlier unit) the scores are 66 % and 34 % with the quintic against 54 % and 18 % without it. The HR gain there is outside the seed ranges (27–40 % against 10–25 %).
- July per burst is 52 % with the quintic and 61 % without it, so the larger draw accounts for the whole July drop at the working spread and for about half of it at the larger draw.
- In both pairs the gain comes from two radios, 30EAE54 and 30ECBBC, which the quintic sets identify in nearly every seed.
- Without any PA widening the quintic costs nothing on July bursts either (92 % without it, 93 % with it). Those two unwidened sets lose the later sessions (later 52 % and 45 %, HR 15 % and 10 %): without the PA widening the nets learn each radio's July PA.

### The widening unit of the quintic rows

- The quintic sets were built while the builder took its widening unit from the spread of the cubic it was given. `--pa-quintic` shifts that cubic, so at the same `pa` those sets were widened 2.3 times as much in the real part and 2.1 times as much in the imaginary part.
- Since 2026-11-17 the builder takes the unit from the cubic without the quintic's shift, so a `pa` value gives the same spread with or without the quintic, and the table gives the quintic rows' values in that unit.
- The values hold for the real part; in the imaginary part those sets were drawn about 9 % narrower than the value gives today.
- The second and third quintic rows were widened 2.3 times as much as the I/Q-path row, so their difference from it mixes the quintic with the larger draw.

### Generator versions behind the table

- The sets were built with the generator of 2026-11-15.
- Since then the gap between bursts was filled (2026-11-16), which moves the stored bursts by −74 to −84 dB, and the burst transient's phase was taken out of the I/Q-path term (2026-11-17), which moves the I/Q-path rows by −42 dB.
- A retrain of the default set on the generator of 2026-11-17 scored 60.4 % on the later session, 23.4 % on HR and 70.6 % per burst on July, inside the seed ranges of the I/Q-path row.
- The training recipe at 89_433 is now the default with `--pa-quintic` at `pa=0.7` (last row). On the generator of 2026-11-17 it scores 70.5 % on the later session and 36.7 % on HR, against 70.2 % and 31.9 % for nearly the same draw on the generator of 2026-11-15, within the seed ranges; per burst on July it scores 65 % against 69 %.

## Phase-noise curves at 89_2400

Nets trained on twins at 89_2400 (12 radios, 5 seeds, per run). The curves are block 4.

### Own curves for the five fast radios

- Own curves for these five lift the nets from 32 % to 55 % on the later session and from 38 % to 55 % on the 40 MS/s session, as much as own curves for all 24 radios.
- With the generator as shipped on 2026-11-17, where this is the default, the nets score 56 % on the later session and 55 % on the 40 MS/s session.
- On the later session the radios that gain are the four fast ones among the 12 (30BF779, 30BF795, 30ECBC5, 30ECB71) and 30BF7C1, 30ECB8A and 30ECBBC. On the 40 MS/s session the gain is the four radios with a fast tail.

### The fast curves have to sit on the right radios

- With the 24 curves shuffled among the radios, so that the five fast curves sit on five slow radios, the nets score 38 % and 37 %, close to the fleet curve (32 % and 38 %).
- The four radios with a real fast tail keep their scores (79 % on the later session, as with their own curves).
- The eight slow radios fall to 17 % against 43 %; 30EAE76, given a fast curve, goes from 100 % to 42 %.
- A fast curve on a radio that has a slow tail costs more than the curves gain, so the fast curves have to sit on the radios that have them.

### `--pn-far`, widening and more runs

- `--pn-far` adds nothing to these nets: own curves for all 24 radios score 55 % on the later session and 55 % on the 40 MS/s session with it, 55 % and 52 % without it.
- With every option on, less phase-noise widening in the training set (`--widen pn=0.5`, or none) moves score from one session to the other: with none the later session goes from 53 % to 57 % and the 40 MS/s session from 54 % to 49 %.
- Two radios carry that. 30BF796 goes from 13 % to 85 % on the later session and from 33 % to 0 % on the 40 MS/s session, and 30EAE54 goes from 79 % to 48 % and from 77 % to 50 %; with no widening, their missed runs on the 40 MS/s session go mostly to each other.
- Without those two radios' runs the nets score 54.7 % with `pn=1` and 55.5 % with none on the later session, and 53.5 % and 54.5 % on the 40 MS/s session.
- Twice the runs (600) gain nothing either, so the training recipe keeps `--widen pn=1` and 300 runs.

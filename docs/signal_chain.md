# Signal chain

<p align="center"><img src="../figures/signal_chain_flags.png" width="900" alt="Signal chain in block order, as the default (the match set) runs it: transmit path (burst, IQ image, burst transient, phase noise, TX LO leak, PA, gain-89 swing, ISI, band ripple), then the optional channel and the receive path (carrier offset, receiver DC off by default, sampling clock, noise, receiver spur, receive filter, post-filter floor), each block coloured by where its parameters come from, with the options that act on it"></p>

Blocks are numbered as below and coloured by where their parameters come from by default: per radio, drawn from the fleet each run, fixed for the fleet, or the receiver's. Dashed blocks are off unless their option is given. The options beside a block are the ones that act on it. `analysis_scripts/fig_signal_chain.py` draws it.

On this page:

- [Block models](#block-models)
- [Data files](#data-files)
- [Parameter count](#parameter-count)
- [Variation kinds](#variation-kinds)
- [Known gaps in detail](#known-gaps-in-detail)

Results of networks trained on the generator's output are in [`training_sets.md`](training_sets.md). Every option is listed in [`options.md`](options.md).

## Block models

In the order the generator applies them. Since 2026-12-09 the default is the match set: the options that `--match-captures` lists for the config ([`options.md`](options.md#closer-match-to-real-captures)) are on in a plain run, so at every config but 77_2400 the IQ image (block 2, `--hw-image`), the LO leak (block 5, `--leak-lattice --inburst-leak --leak-pn`) and the gain-89 swing (block 7c, `--hw-swing`) turn with one clock (`--hw-frame`), and there is no receiver DC (block 11, `--no-rx-dc`). The blocks below are described with their options; `--no-match-captures` gives the chain without them, the default before. The signal is rescaled to unit power over the data portion before the PA and again after the band ripple. Before 2026-12-06 the IQ block came after the band ripple and the leak after the PA; `--iq-after-pa --leak-after-pa` give that order ([CHANGELOG](../CHANGELOG.md#reproducing-earlier-versions)). "Per radio", "fleet" and "per run" refer to the default (fingerprint-only) settings.

### 1. Burst

100 preamble symbols (the same in every burst), 1000 QPSK data symbols (drawn per run) and 200 null symbols, shaped by a square-root raised-cosine pulse (β = 0.35, 10-symbol span) at 5 samples per symbol, 5 Msps.

### 2. IQ imbalance

**Model.** `I′ = g_I·I`, `Q′ = g_Q·(I·sin φ + Q·cos φ)`, with `g_I = 10^(a/40)`, `g_Q = 10^(−a/40)`, then rescaled to the same power. `a` is `iq_amp_db` and `φ` is `iq_phase_deg`, both drawn per run from the fleet.

The block is applied first, to the shaped burst, where the I/Q modulator sits: the LO's phases (blocks 3 and 4), the PA and the linear response all come after it, so the image goes through them as the signal does. A profile built by hand without placement keys gets this placement too.

**`--hw-image`** (with `--leak-lattice`) replaces this block. On real captures the image turns against the data at twice the leak's rate (−2 f_d) in every config and on every radio, its angle follows the run's clock, and nothing of it stays fixed against the carrier from run to run; a fit over a whole run reads it about 21 dB low at 433 MHz because it turns. With the option the run's image as the burst fit reads it (conj(t) over c0) is `(re + j im) e^(j 2a)` plus a per-run scatter (`data/iq_image_table.json`), built at the modulator as `rho0 conj(burst)` turning at twice the leak's rate, `rho0` the target over the PA's first-order gain for an image. [`transmitter_frame.md`](transmitter_frame.md) explains the turn.

**Inverse calibration.** `a` and `φ` are measured on real captures at the output, as the image over the signal in a widely linear fit. Where the run's PA bends (a cubic with `b` or `b₅` nonzero: gain 89, gain 77 with `--pa-gain77`, or a `b` set or drawn after the profile is built), the image put in at the modulator is set so that it reads as the stored values after the PA.

- With `ρ` the stored image ratio and `t` the run's burst at unit power over the data portion, the applied ratio `ρ_m` solves `P·ρ_m + Q·conj(ρ_m) = ρ·conj(α₀)`, to first order in `ρ`.
- `P = ⟨|t|²(1 + 2b|t|² + 3b₅|t|⁴)⟩`, `Q = ⟨t⁴(b + 2b₅|t|²)⟩`, `α₀ = ⟨|t|²(1 + b|t|² + b₅|t|⁴)⟩`. For the cubic, `P = 1 + 2b·m₄`, `Q = b·μ₄` and `α₀ = 1 + b·m₄`, with `m₄ = ⟨|t|⁴⟩` and `μ₄ = ⟨t⁴⟩`.
- The ground truth keeps the stored values under `iq_amp_db` and `iq_phase_deg` and adds the applied ratio as `iq_mod_image_re` and `iq_mod_image_im`.
- At the worst image phase `|ρ_m|/|ρ| = |α₀|/||P| − |Q||`. Where `|P| − |Q|` is below `|α₀|/4` (real `b` between about −0.25 and −0.68 on SRRC bursts; the shipped radios reach a ratio of at most 2.4), the stored values are applied as given, with a warning, and `iq_mod_image_re` and `iq_mod_image_im` hold them.
- The image's passage through the LO phases and the linear blocks is not calibrated. On twins it moves the image's reading by a median of 2 % of its size at 433 MHz, 4 % at 915 MHz and 10–15 % at 2400 MHz (up to 31 %), where the burst transient turns the most.
- Round trip on 24 radios × 10 runs × 50 bursts with fresh seeds, read with a widely linear fit against the block after the PA: the calibrated image reads as the stored values within three standard errors on 22, 18 and 15 radios at 89_433, 89_915 and 89_2400 and fails on none. The other 2, 6 and 9 are not resolved: there the PA's effect on the image is smaller than 10 runs resolve. A rerun at 89_2400 on new seeds gave 12 passes and 12 not resolved. Applied as given (`--iq-at-modulator`), the image reads off by the PA's first-order effect.

**Measurements.**

- In the earlier position, after the band ripple, the burst transient's phase turned the twins' image ratio by about 3° at 77_433 and 18° at 77_2400, and the amplitude imbalance leaked into the measured phase at 0.44° per dB at 77_433. With the block first, the leak is gone (−0.002° per dB).
- The radios' means differ by 0.007° (sd), and each radio's mean carries to the later session (r 0.76) and to the 40 MS/s session (r 0.98).

**Options.**

- `--per-radio-iq-phase` (77_433): `φ` is the radio's July mean plus a fleet run-to-run spread of 0.0028°, applied as given at the same place.
- `--iq-at-modulator`: the same place, with the stored values applied as given, without the inverse calibration.
- `--iq-before-pa` puts the block on the PA input, after phase noise (block 4), with the values as given.
- The normalisations after the block include the image, and the I/Q-path term (block 7) is built from the burst without it.

### 3. Burst transient

`x·g(t)` with `g(t) = 1 + L·(s₁t + s₂t² + s₃t³)`, `t` = sample index / burst length. `s₁..s₃` are complex and shared by the fleet, scaled to 1° rms phase over the data portion; `L` is the level in degrees, drawn per run. Over the preamble the measured fleet phase profile replaces the cubic.

### 4. Phase noise

**Model.** `x·exp(jφ(t))`. `φ` is one Gaussian process per run with spectrum `S_φ(f)` given at 19 frequencies from 1.5 Hz to 500 kHz (log-log interpolation), so the bursts of a run share the slow wander. The curve is drawn at the symbol rate, so it carries nothing above 500 kHz.

**Which curve a radio gets.**

- One curve per config, the fleet's median, except at 89_2400 for the five radios with fast phase noise (30BF779, 30BF795, 30BF7BE, 30ECBC5, 30ECB71), which keep their own.
- Above 100 kHz their in-burst phase noise sits 1–7 dB above the other radios' in every run checked in two sessions. Over the fleet this tail is mostly tangential and rises about 5 dB from 915 to 2400 MHz (8.4 dB for a pure LO).
- A run draws a radio's own curve only for the five radios at 89_2400 by default and for every radio with `--per-radio-pn` or `--per-radio-nuisance`; every other radio draws the config's fleet curve.
- An own curve keeps its own level only where the radios' levels are resolved: the spread of their levels at 10 kHz over the median run-to-run spread must reach 1.5. With the shipped data that holds only at 89_2400 (1.89); at the other configs (0.55–1.22) the own curve is moved to the fleet-mean level.

**Options.**

- `--pn-far` adds a flat level from 0.5 to 1.5 MHz, drawn per burst at the sample rate: about −111 dB(rad²/Hz), and about −101 dB for 30BF779, 30BF795 and 30BF7BE (each radio's own where its curve is its own, else the fleet median).
- `--pn-sample-rate` draws each run's phase process at the sample rate from `data/pn_curves_fs.json`, whose curves reach 2.5 MHz.
  - They are fitted to three views of the July captures: the burst-rate path, the in-burst symbol deviation (to 200 kHz) and the burst-to-burst sample-rate readout (100 kHz–1.15 MHz, to 1.5 MHz for the three fastest radios).
  - Above 200 kHz most radios share one common curve. Five radios keep their own far curve at every band (30BF779, 30BF795, 30BF7BE, 30ECB71, 30ECBC5), plus 30BF7C1 and 30ECBAD at 433 and 30EAE3E at 2400. Two of those (30ECBAD at 433, 30EAE3E at 2400) rest on the radio's enrolment session alone.
  - The common level at 0.6–1.1 MHz is measured; its slope there and its shape above 1.15 MHz are not.
  - Checked on a held-out July run at all six configs.
  - The own far curves at 433 and 915, and those of 30BF7C1, 30ECBAD and 30EAE3E, are drawn only with `--per-radio-pn` or `--per-radio-nuisance`.

What the curves do to networks trained on twins at 89_2400 is in [`training_sets.md`](training_sets.md#phase-noise-curves-at-89_2400).

### 5. TX LO leakage

**Model.** `+ 10^(ℓ/20)·exp(j(θ + 2π·f_o·t))`, added before the carrier offset, so the tone sits `f_o` from it. `ℓ` (dBc) is per radio and drawn per run; `f_o` is a fleet constant per band (−0.54, −0.60, −1.19 Hz); `θ` is uniform per run.

The leak enters the PA with the burst. Where the run's PA bends, its cross terms `D = s₀·g·(A(u + l) − A(u) − A(l))` are added to the burst, with `A` the PA of block 6, `u` the PA input at unit data power, `g` the PA's output rescale, and `l` the tone at the PA input, scaled by the DC gain of blocks 8, 9 and the normalisation. Where the burst is zero the PA adds nothing, so the null tail and the gap read the stored level.

- In the burst the DC is then `1 + 2b` times the tone.
- Where the gain-89 modulation is the gain step (89_915, 89_2400), the cross terms carry the step with the burst; the tone does not.
- The leak at the PA input does not see the phase noise or the burst transient. With `--leak-pn` the leak takes the burst's phase noise everywhere (see below).
- At gain 77 `b = 0` and the PA adds nothing.
- Round trip on the same twins: the in-burst DC change reads as `1 + 2b` predicts on 24, 24 and 23 radios at 89_433, 89_915 and 89_2400. The 24th radio at 89_2400 was at 1.03 times the tolerance; a rerun at 89_2400 on new seeds, declared before it was run, passed on all 24.

**On real captures.**

- `θ`, measured against the signal at the run's first burst, is a fixed value per radio: it carries from July to the later session (circular r 0.83, 0.68, 0.83, 0.42 at 89_433, 89_2400, 77_433, 77_2400) and wanders 6–17° run to run, against 20–43° between radios.
- On this receiver DC sits 15–23 dB below the leakage, and its phase stays uniform per run: it is added after the channel.
- The null-tail tone reads 0.2–0.7 dB above the table level, plus a fixed part near −72 dBc (−59 dBc at 77_2400).

**Options.**

- `--leak-phase` draws `θ` per run from a Gaussian around each radio's value, with its measured spread. The centres are the real angles minus the generator's own offset (3–10°, the same for every radio), measured on twins built with `θ` = 0.
- `--leak-tail-cal` injects the level read on real captures, so the tone reads as on real captures.
- `--leak-lattice` (89_433, 77_433, 89_915, 77_915, 89_2400) follows the structure a joint fit of the leak over each run's bursts finds on real captures (2026-12-08, July): a run's leak is the radio's steady LO part plus a DC-correction state. The transmitter's calibration sets the state anew whenever a transmit stream opens (once per run in the capture script), and the states sit about one step of a 12-bit converter apart, so each radio's runs fall into two or three groups. One clock per run turns the leak and the axis of the step (1x) and the swing of block 7 (4x): the axis lies at (P + q0) / 4 against the carrier, P the swing's phase and q0 a constant per config (−178° at 89_433). The option picks a group per run with its measured weight (`data/leak_lattice_table.json`), adds the scatter inside it and turns it by the run's clock, which the capture start sets: at gain 89 the phase of the run's swing as the burst fit reads it (the swing's start phase stays the fleet's draw); at gain 77 a draw around the fleet's start phase with the measured run-to-run spread (18–21° by config). It replaces the level and angle draws. 77_2400 is measured but left out: its groups do not sit one converter step apart.
- `--hw-frame` gives the leak and the gain-89 swing one clock. UHD's FPGA turns the samples at `f_d` against the transmitter's LO, the remainder of the synthesiser's fractional-N tuning on the FPGA's 32-bit frequency word (UHD up to 4.9, 40 MHz tick: +0.540167, +0.596046 and +1.192093 Hz at 433, 915 and 2400 MHz; the measured leak offsets are −0.540112, −0.596205 and −1.192507 Hz). Terms fixed in the I/Q frame therefore turn against the data at a multiple of `f_d`: the leak at −f_d, the swing at −4 f_d. Each run draws one capture delay τ in seconds, which sets the swing's start (fleet start − 8π f_d τ) and, with `--leak-lattice`, the gain-77 clock. [`transmitter_frame.md`](transmitter_frame.md) explains why the leak, the image and the swing turn at one, two and four times `f_d`.
- `--inburst-leak` (with `--leak-lattice`) gives the leak under the burst its own value. On real captures, as the burst fit over the data portion reads it, it moves only 0.2–0.3 of the tail's converter step from run to run; the rest is a per-radio part `K`. Each run's in-burst leak is `(K + slope z) e^(j a)` plus a per-run scatter, with `z` and `a` the run's `--leak-lattice` draw, applied as a DC over the whole burst turning with the leak. That value is the turning part of the fit's constant; the burst's own constant without the leak (about 1e-3 of the data rms, from the burst itself) stays with the carrier and is left as it is. The null tail and the gaps are unchanged. Only the data portion is measured on real captures; the preamble's in-burst leak is not.
- `--leak-pn` gives the leak the burst's phase noise. The leak is the LO, so both LOs' phase noise moves it as it moves the data: the tone in the burst and the null tail, its PA cross terms and the `--inburst-leak` term take the burst's phase (the run's continuous process and the far part), and the gap leak takes the continuous process. Without it, the leak over the burst's carrier gain wanders as the phase noise does; at 2400 MHz its coherence over a run falls below the real one.

### 6. PA

**Model.** `y = u + b·u·|u|²`, `b` complex and per radio: `Re b < 0` is compression, `Im b` is AM/PM. Used at gain 89; at gain 77 the fit does not support it and `b = 0`.

**Options.**

- `--pa-gain77` uses each radio's small measured cubic at gain 77 instead; it differs per radio and carries to later sessions.
- `--pa-quintic` (89_433, 89_915) adds `b₅·u·|u|⁴` per radio, with the cubic moved to the joint fit. At 915 the quintic has the opposite sign (fleet b₅ −0.025, against +0.012 at 433).

### 7. Gain-89 modulation (I/Q-path compression product)

Called PA modulation in earlier versions.

**Phasor.** `r_j = exp(j(2π·f_m·t_j + φ₀))` per burst, `t_j` the burst's start time, `f_m` = −2.15 Hz (433 MHz), −2.39 Hz (915 MHz) or −4.77 Hz (2400 MHz), `φ₀` drawn per run around the measured start phase.

The block has two models. At 89_433 the default is the I/Q-path compression product. At the other configs, and at 89_433 with `--gain-step-mod`, `--pa-mod-full` or `--pa-mod-shaped`, the modulation is a gain step with swings.

#### 7a. I/Q-path compression product (89_433 default, from 2026-11-17)

**Model.** The I and Q paths compress separately while the signal turns against them, which adds

`v = κ_j·(1.390·conj(s)³ − 0.286·|s|²·conj(s)³) + conj(κ_j)·(p5·s⁵ + p7·|s|²·s⁵)`

at the PA output, before the ISI taps, over the whole burst (`s` the PA input, `κ_j = −K·r_j`, coefficients rounded; exact values in `data/pa_gain_mod.json`).

- `K = 0.945·a`, so it is per radio as the gain step (fleet 0.046).
- The counter-rotating pair `p5`, `p7` is each radio's own (`pair_per_radio`; fleet p5 = 0.277−0.074j, p7 = −0.150+0.031j for radios that do not exist, such as the synthetic radios of the measurement repository's dataset builder, `--population`).
- The term is built from the PA input without its phase noise and without the burst transient's phase, and then given both, as the I and Q paths come before the mixer and both phases come from the LO.
- With it, the gain step, the cubic and tap swings, the in-band swing and the broadband part are all off.
- The term gets the PA's output gain and goes through the taps, settling and ripple with the burst; the data-power normalisation is taken without it, so its magnitude swing is kept.

**On real captures.**

- Measured on real July bursts, the pair repeats from run to run (split-half r 0.96–0.99) and its real parts carry to the later sessions (r 0.91–0.99).
- On real July bursts the term does not turn with the transient between preamble and data.
- The conj(s)³ term has a component along the signal, and that component is the gain step. On real July 89_433 bursts the conj(s)³ term alone explains 92 % of the burst-to-burst deviation, and the whole block 95 %.
- The two counter-rotating terms are the fifth- and seventh-order products of separate I and Q paths.

**Checks on twins** against real July 89_433 with the same fits.

- It matches the burst-to-burst waveform (95 % of the deviation explained on both), the strength `K` (0.0470 against 0.0468), the gain line, the regrowth swing over the cycle, the term's angle on the preamble against the data (+0.9° on both) and each radio's own counter-rotating pair (per radio r 0.99 to 1.00).
- The block moves the fitted cubic's imaginary part by +0.0004, the same for every radio, so the radios' order is unchanged.
- The stored counter-rotating pair is turned by −0.51° so that it reads back as on real July, within 0.001 on each part.
- The 89_433 phase-noise curves are fitted with the term's own share taken off the real spectra, so the phase-noise round trip reads the in-burst phase rms at 0.984 of real (median over radios; 1.02 when the curves still held the term), the level the fit gave before the term existed.
- Above 300 kHz the term alone supplies more tangential phase than the real captures hold, and the twins sit about 1 dB above real at 256–500 kHz.
- The PA cubic was calibrated under the gain-step model.

**Known gap.** The symbol histograms move more than on real.

- The |symbol| width swings 1.22 % once per modulation cycle against 1.03 % on real. The phase width swings 0.09° against 0.03° once per cycle and 0.16° against 0.06° twice per cycle.
- Two parts of the real signal are not modelled. Real bursts carry two small parts that turn at twice the modulation rate, each 49 dB below the signal and nearly equal across radios. On real, a small part of the main term also follows the fixed phase pattern of the symbols. Both sit 25 dB below the main term.
- On real captures these parts are mostly higher envelope orders of the same I/Q-path products (|s|⁴·conj(s)³ and up, conj(s)⁷, s⁹). At every sample they explain 64–80 % of what the default leaves of each rotating part, on the July and the later session alike. They are not modelled.

**`--static-swing`** (opt-in) is a stand-in for them at the symbol instants, where QPSK makes those orders proportional to the symbol, so that they look like the symbols' fixed distortion.

- Per burst it adds `w_j = F[b_j − c_j·s_j]·(a₁κ_j + b₁·conj(κ_j) + a₂κ_j² + b₂·conj(κ_j)²)`, with `b_j` the burst after blocks 6, 8 and 9, `s_j` the PA input, `c_j` their gain over the data portion and `F` the signal band (|f| ≤ 0.675 MHz), so the regrowth is unchanged.
- It is formed after block 9 and added with the I/Q-path term, before the rescale that follows block 9.
- The four constants are real minus twin, measured at the symbol instants and divided by the factor at which twins read them back (0.70–0.92, angles within 1.2°); the later session repeats the real values within 12 % and 10°.
- Checked on twins (24 radios × 10 runs × 50 bursts, the default as control) against held-out July runs: the phase width's swing is 0.04° from real once per cycle (default 0.11°) and 0.05° twice per cycle (default 0.10°), and the |symbol| width swings 0.98 % and 0.36 % (real 1.03 % and 0.33 %, default 1.22 % and 0.24 %).
- With it on, `K` reads 1 % lower than by default (0.0465 against 0.0470, real 0.0468), the main term's level 0.16 dB lower (0.09 dB below real), and the counter-rotating pair, which was calibrated without it, 5–9 % higher.
- Its waveform is not the real one: once the higher orders are fitted, it adds at most 1.1 % on real.

#### 7b. Gain step with swings

Used at every config other than 89_433, and at 89_433 with `--gain-step-mod`, `--pa-mod-full` or `--pa-mod-shaped`.

**Model.** On the data portion of burst `j`: the cubic becomes `b + d·β·r_j`, the ISI taps `c + d·γ·r_j`, and the gain `1 + a·r_j`. `a`, `β`, `γ` and the depth `d` are measured and shared by the fleet.

- At 433 MHz the gain step is per radio: `a = k·|b|`, with `k` a fleet constant per unit of the radio's own cubic. On real captures the modulation is proportionally stronger on radios with a more compressed PA, and its strength identifies a radio in a later capture session.
- On real captures only about 25 % (40 % at 915 MHz) of the swing has the cubic's shape.

**Options.**

- `--pa-mod-full` adds the rest.
  - First, the cubic swing again at depth `e`, filtered to the signal band (the SRRC spectrum), so the symbols swing as much as real without changing the regrowth.
  - Second, a broadband part: the whole burst times `(1 + m[n]·r_j)`, with `m` a white pattern drawn once per run at a measured rms on the preamble and on the data.
  - The same modulation is present at gain 77, at the band's rate, about 0.1-0.2 % in gain. `--pa-mod-full` also turns it on there (gain step, cubic and tap swing, broadband part).
- `--pa-mod-shaped` (89_433) replaces the white broadband pattern with the one measured on real captures: an additive pattern `e[n]·r_j`, drawn once per run, that peaks at the band edges (±0.7 MHz), is gone by ±1.8 MHz and scales with the signal envelope. Its rms is 0.254·|b| on the data and 0.387·|b| on the preamble.
- `--pa-mod-full --pa-mod-shaped` comes closer on the symbol histograms, but its broadband part has the wrong waveform, and it closes the regrowth and scatter gaps less well (see "Closest match to the real captures" in [`training_sets.md`](training_sets.md)).

#### 7c. The swing in the transmitter's frame (`--hw-swing`, opt-in, 2026-12-09)

With `--leak-lattice` and `--hw-frame`. On real captures the swing starts from the same clock as the leak and the image and turns at four times the leak's rate (−4 f_d); [`transmitter_frame.md`](transmitter_frame.md) explains why. The option builds it from two measured parts, each as the six-column burst fit reads it (columns `t`, `t|t|²`, `t|t|⁴`, `t*`, `1`, `t*³` over the data portion, coefficients over c0):

- **The `conj(s)³` term**, the PA's compression on a switched mixer's output. At the run's first burst its coefficient is `size·e^(j(angle + 4a))`, with `a` the run's `--leak-lattice` axis angle and `angle` the fleet's (`data/swing_kap_table.json`). At 89_433 and 89_915, where the PA compresses, the size is `η/3·|b + 1.5·b₅·m₄|` from the run's own PA (η 0.740 and 0.394; ideal square waves give 1). Elsewhere it is the fleet's measured floor. At 89_433 the term keeps block 7a's waveform (its envelope term and counter-turning pair); elsewhere it is `conj(s)³` alone.
- **The breathing of the compression curve**, `β₁|s|²s + β₂|s|⁴s`, sized so that the fit's `t|t|²` and `t|t|⁴` columns swing at the measured ratios to the `conj(t)³` term (vector means over the 24 July radios, `HW_SWING_BREATH`). On real captures the two columns swing in opposite directions. Not at 77_433, where the real one is not coherent.

Both are built from the PA input as block 7a's term is, go through the taps, settling and ripple, are added after the normalisation, and turn with `exp(j·4·2π·(−f_d)·t_j)`.

- At the first burst their sizes are solved from small probes, so that each column's line over the run reads its target. The probes are read through the receive filter, which cuts the regrowth of `|s|²s` and `|s|⁴s` (the received columns carry 0.78 and 0.85 of the unfiltered increment).
- With the option, block 7a is off at 89_433, and gain 77 gets a swing. At 89_915 and 89_2400 block 7b drops its cubic swing and keeps its data gain step and tap swing. Their measured values hold, on real captures, the `conj(s)³` term's and the breathing's projections, so one joint solve at the first burst sets the step and the taps together with the term and the breathing. Each is read as it was measured: the taps at lags −1 and +1 over the lag-0 tap of the Hammerstein fit (`measure_pa_mod_cubic.py`), and the data's complex gain against the burst without the swing, its phase set on the preamble (`july_fleet_blocks.py pamod`). Their lines are the measured tap swings and gain line. At 89_915 the step falls from 0.0163 to about 0.003 and the tap swings to about 0.6 of the measured ones; the term and the breathing carry the rest of the gain line.

**Checks on twins** (8 radios, one noise-free run of 800 bursts each, every burst read at its clock):

- Without phase noise every column's line reads its target within 0.4 % (`conj(t)³` 0.999–1.004, the two breathing columns 0.999–1.002).
- Against real July, the four-column fit's swing (columns `t`, `t|t|²`, `t*`, `1`) and the share of it left with `conj(t)³` in the fit: 89_433 0.0431 and 0.62 (real 0.0449 and 0.61); 89_915 0.0214 and 0.32 (0.0215 and 0.34); 89_2400 0.0044 and 0.93 (0.0045 and 0.93); 77_915 0.0019 and 0.43 (0.0019 and 0.50).
- With phase noise on, the weak columns scatter by 1e-3 to 6e-3 of c0 from burst to burst, and the reads sit 1–6 % high. Readings of real runs carry the same bias.
- Burst to burst at 89_433 (24 radios × 10 runs × 50 bursts, against real July and against block 7a): the share of the deviation explained by `conj(s)³` alone is 0.919 (block 7a 0.925, real 0.922), and the regrowth swing over the cycle 2.23 dB (2.25, real 2.18). The term's strength on that split reads 2.6 % below real (block 7a 0.4 % above), as the four-column swing does: the term is sized on the six-column reading.

### 8. ISI (linear response after the PA)

`y[n] = w[n] + Σ c_d·w[n − 5d]` over `d = −1, +1` symbols, with `c_d = A_d·exp(j2π·d·Δf·T)`, `T` = 1 µs. `A_d` is the fleet response (two complex taps per config); `Δf` is `isi_shift_khz`, drawn per run.

### 9. Band ripple

Convolution with a 301-tap complex FIR, one per config, shared by the fleet.

### Channel (`--channel` only)

`y[n] = Σ h[l]·x[n − l]` with one tap set from the bank per run (per burst with `--channel-per-burst`), applied to everything transmitted, leakage included. Then the data power is put back unless `--channel-fade`.

### 10. Carrier offset

`×exp(j(2π·ε·f_c·t + φ))`, phase continuous across the bursts of a run. `ε` (ppm) is per radio and drawn per run.

### 11. Receiver DC

`+ D·exp(jθ)`, `D` relative to the data-portion rms, drawn per run from the fleet.

- `--no-rx-dc` sets `D` to 0: a constant in the receiver frame fitted together with the leak over each run's bursts stays under −96 dB re the data on the real 433 MHz captures and under −77 dB at 915 and 2400 MHz (no radio shows one).

### 12. Sampling clock

Burst `j` is delayed by `τ₀ − ε_c·10⁻⁶·6525·j` samples (6525 = burst spacing). `ε_c` is the clock offset in ppm, tied to the carrier offset; `τ₀` is uniform in ±0.5 sample. The whole-sample part moves the burst, the rest is a 25-tap fractional-delay filter.

### 13. Noise

Complex white Gaussian noise. `snr_db` is the data-portion power over the null-tail power (noise, leakage and DC together) after the receive filter, drawn per run.

- With `--channel` the tail's first samples also hold data echoes, up to the bank's longest delay (see "The channel option" in [`options.md`](options.md)).
- The 25 samples between bursts (6525 − 6500, plus the clock drift) are more null tail, as on real captures, where the transmitter loops a 6525-sample file that ends in zeros: the leakage tone, the DC and noise at the burst's level carry on through them. The stored 6500-sample bursts do not include them.

### 14. Receiver spur

Default at 433 and 2400 MHz; `--rx-spur` at 915 MHz. One fleet level and phase per config. `×exp(jψ(n))`, `ψ(n) = Σ a_h·sin(2π·h·n/1168 + θ_h)` over `h = 1, 2`, `n` counted from the start of the capture (4.28 kHz and its second harmonic).

### 15. Receive filter

A 601-tap zero-phase FIR fitted to the real null-tail noise spectrum, applied once over the whole capture to signal and noise: flat to 1.7 MHz, then −1.7 dB at 1.80 MHz, −8.4 dB at 1.90 MHz, −24.8 dB at 2.00 MHz, −63 dB at 2.10 MHz, and the BB60C's ~−75 dB stopband beyond 2.15 MHz.

- The fitted blocks were measured with this filter at the end of their forward model (`"_fit_rx": "tail"` in the ripple file).
- The generator picks the filter the data folder's fits were made with: data fitted with the elliptic's passband rise divided out of the captures (`_bb60_equalised`, the 2026-10-04 data) get the elliptic response itself, which rises +0.42 dB at 500 kHz. That rise is the elliptic's 1 dB equal ripple and does not appear in real captures.

### 16. Post-filter floor

White noise 45 dB below the in-band noise, present only while a burst is being transmitted.

## Data files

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
| `data/iq_image_table.json` | The IQ image per radio in six configs (July, version 1): re, im of the image over the data's own gain at the run's first burst in the frame of `leak_lattice_table.json` (turned by twice its axis angle), its spread and parts (`sd_fit`, `sd_clock`, `sd_excess`), its coherence over the runs and `f_img`, the PA's gain for an image from the radio's cubic and quintic; used only with `--hw-image`. |
| `data/swing_kap_table.json` | The swing's `conj(t)³` term per radio in six configs (July, version 1, a copy of review/hwframe/kap_table.json): re, im over the data's own gain at the run's first burst in the frame of `leak_lattice_table.json` (turned by four times its axis angle), its spread and coherence, the radio's fitted cubic and `a_eff`, and per config the fleet's median size, angle and η; used only with `--hw-swing`. The breathing ratios (`HW_SWING_BREATH` in `synth_dataset.py`) come from the same runs (review/hwframe/swing_ratio2.out). |
| `data/inburst_dc_table.json` | The leak under the burst (July, version 3), as the burst fit's constant over c0 times \|c0\| (units of the data rms, in the carrier's phase): per radio in six configs `K` (re, im), the residual spread and its parts (`sd_fit`, `sd_clock`, `sd_excess`), and per config the slope on the run's tail vector, in the frame of `leak_lattice_table.json`; used only with `--inburst-leak`. |
| `data/leak_lattice_table.json` | Leak groups per radio in six configs (July, version 2): weight, centre in the frame of the run's clock, scatter along and across, the radio's swing phase, and per config the clock constant `q0_deg` and the swing phase's run-to-run spread `p_sd_deg`; used only with `--leak-lattice` (77_2400 is in the table but not used). Its `inputs_md5` key holds the md5 of every input. |
| `data/channels/chan_*.npz` | Channel tap banks for `--channel`. See "Channel banks" below. |
| `data/repeat_log.json`, `data/fitted_blocks_30BF779_89_433.npz` | Data for the cross-session and fidelity figures. |

Each fitted file records the measurements it came from and how. A missing data file stops the generator with the file's name, except the files read only by an opt-in, which are checked when that option is used. `rx_spur.py` estimates, removes or adds the receiver spur on any capture.

### Channel banks

- **Content.** 2000 realisations each of a 3GPP TDL model (Sionna `tr38901.TDL` sampled at 5 MS/s by `cir_to_time_channel`); `chan_mix_5msps.npz` holds 2004, 334 from each of six of them (no channel, TDL-D 30, TDL-A 30, TDL-A 100, TDL-D 300, TDL-A 300 ns), zero-padded to one tap length. Each bank stores the taps (zero delay = the model's first path), and each realisation's gain and mean and rms delay.
- **Scripts.** `make_channel_bank.py` rebuilds them (needs Sionna). `channel_bank.py` applies them (NumPy only). `check_channel_bank.py` checks them.
- **Location.** They are read from `data/channels/` beside the script, not from `SG_DATA_DIR`; the environment variable `SG_CHANNEL_DIR` points elsewhere.
- **Fading statistics.** At speed 0, Sionna still builds each path from 20 sinusoids, so path amplitudes are close to Rayleigh, not exactly Rayleigh.
- **Selectivity.** At 5 MS/s a sample is 200 ns, so a 30 ns delay spread is flat fading and selectivity grows with delay spread. Median peak-to-peak response over ±0.675 MHz: 1.2 dB at TDL-A 30 ns, 9.4 dB at 300 ns, 28.8 dB at 3000 ns.

## Parameter count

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

## Known gaps in detail

The [README](../README.md#known-limitations) lists three limitations of the profiles. The other known gaps are below; the first two have their measurements in the sections after the list.

- **Bursts are slightly too clean.** Measured with the gain-step model, before 2026-11-17, the burst-to-burst deviation is 0.5–1 dB below real at gain 77 and 1–2.5 dB at gain 89; this still holds at 89_915 and 89_2400. At 89_433 the 2026-11-17 default matches real within 0.1 dB.
- **The 89_433 cubic reads low** by 0.0027–0.0029, about half a radio sd, depending on how it is measured.
- **In-burst frequency pull is not modelled.** While transmitting data, real radios sit about 7 ppb below their long-term frequency.
- **Phase noise above ~200 kHz** is below the thermal noise at 2400 MHz and on some 89_433 radios, so there the curve is set by the total in-burst variance and a no-rise constraint. The top knot is weakly set: refitting the 89_433 curves without the test runs moves the 500 kHz knot by a median of 3.4 dB, against 0.1 dB from 1.5 Hz to 51 kHz. Above 500 kHz the curve carries nothing; `--pn-far` adds the measured level at 2400 MHz.
- **The leakage phase is random per run by default.** On real captures it is a fixed value per radio; `--leak-phase` sets it at 433 and 2400 MHz. 915 MHz has no measured angles yet and stays uniform.
- **A few profiles carry wideband tangential noise that is not LO phase noise** (30BF7C1/89_433, and milder 30ECB71/89_915); one curve reproduces 0.82–0.90× of it.
- **ISI is three fixed taps**, so amplitude states are slightly sharper than on real hardware.
- **Two-state leakage at gain 89** is fitted as a mixture; its mechanism is unresolved.
- **`clock_phase_mean_samp`** in the log is a wrapping artifact.

### Bursts are slightly too clean

- **Measured before 2026-11-17 with the gain-step model:** the burst-to-burst deviation is 0.5–1 dB below real at gain 77 and 1–2.5 dB at gain 89, the gain-89 AM/AM droop is off by 0.2–0.35 dB, and within a run the per-symbol spread is about 8–9 % narrower than real throughout the gain-89 modulation cycle.
- These still hold at 89_915 and 89_2400, where the model is unchanged. The default's wider SNR range masks the burst-to-burst part.
- **At 89_433** the 2026-11-17 default closes the amplitude and phase scatter gaps to real July (−0.04 % and +0.03°, radios in the real order, r 0.97), and the burst-to-burst deviation from the run's mean burst matches real within 0.1 dB (−22.48 dB against −22.56 dB of the signal).
- **Still short at 89_433:** the two parts that turn at twice the modulation rate are about 5 dB weak, and the phase width swings about twice as much as on real (block 7). The per-symbol spread figure has not been re-measured at 89_433.

### The 89_433 cubic reads low

The gap depends on how it is measured:

- **Burst features against the mean of real July runs 21-100:** under the 2026-11-17 default, alone or with the closest-match row, every radio's cubic reads 0.0029 low, about half a radio sd (0.0021 with the earlier gain-step model). With the closest-match flags of 2026-11-11 (`--pa-quintic --pa-mod-shaped --leak-tail-cal`) it read 0.0056 low, and scaling every radio's cubic by 1.03 removed it. That scaling is an option of the measurement repository's dataset builder (`--pa-b-scale`), not of this generator.
- **Against one real run with the same payload:** 0.0027 low, removed by 1.014 (CHANGELOG 2026-11-11).
- The previous recipe used 1.025, and the value to use is chosen on dev-session scoring.

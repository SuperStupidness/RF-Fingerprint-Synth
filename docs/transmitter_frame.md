# Why the leak, the image and the swing turn

On the real captures three small distortions turn slowly against the signal, burst by burst within a run: the LO leak, the IQ image and the gain-89 swing (block 7). They turn at one, two and four times the same rate. All three come from the way the B210 tunes its transmitter. `--hw-frame` uses this (see "In the generator" below).

## The slow turn

UHD tunes the transmitter's oscillator (the LO) with a fractional-N synthesiser, which can only land on fine steps. The FPGA makes up the difference by shifting the samples by the remainder `f_d`, so the signal lands on the requested frequency. The FPGA's shift is itself a 32-bit frequency word at its 40 MHz clock, so `f_d` is the remainder rounded to that word (at 433.92 MHz, 0.5436 Hz becomes 58 steps, 0.5402 Hz):

```
LO      = requested − f_d
samples shifted by + f_d          (in the FPGA)
carrier = LO + f_d = requested
```

| Band | `f_d` from UHD's formula | Leak against the data, measured | Swing, measured |
| :--- | ---: | ---: | ---: |
| 433.92 MHz | +0.5402 Hz | −0.5401 Hz | −2.15 Hz |
| 915 MHz | +0.5960 Hz | −0.5962 Hz | −2.39 Hz |
| 2450 MHz | +1.1921 Hz | −1.1925 Hz | −4.77 Hz |

`f_d` follows UHD up to version 4.9, which truncates the synthesiser's fraction, at 5 MS/s (UHD picks the 40 MHz clock for that rate). UHD 4.10 and later round the fraction, which changes `f_d` (433.92 MHz: −0.05 Hz; 915 and 2450 MHz: the sign flips). `uhd_tx_shift_hz()` in `synth_dataset.py` computes it.

So inside the transmitter the signal slowly turns against the hardware, once every 1.85 s at 433 MHz. Picture the signal drawn on a record that turns slowly, with the hardware as the room around it. The receiver is a camera glued to the record: it locks onto the signal, so in its picture the signal stands still and the room turns backwards.

## Terms fixed to the hardware

The DC correction, the I and Q paths and the mixer belong to the hardware, so they act on the turned signal. The chain as the hardware runs it:

```
data  →  × e^{jθ}  →  DC correction  →  I and Q converters  →  IQ imbalance  →  switched mixer  →  + LO leak  →  PA  →  × e^{−jθ}  →  ISI ...
          θ = 2π f_d t
```

The first rotation is the FPGA's shift. The last is the mixer and the receiver together: the mixer moves everything up by the LO frequency and the receiver, locked to the data, moves it down by the requested frequency, a net shift of −f_d. The data comes back still; everything fixed to the hardware keeps a turn.

### The leak: once per turn

The leak is the LO itself, a constant `L` in the hardware's frame. Back in the data's frame:

```
L · e^{−jθ}        turns at −f_d
```

### The image: twice per turn

The image comes from the I and Q paths being slightly unmatched: one path slightly louder than the other, and the mixer's two LO copies not exactly 90° apart. The output is the signal plus a small mirrored copy:

```
y = μ·x + ν·x*        x = s·e^{jθ}, |ν| ≪ 1
```

The mirrored copy turns the other way in the hardware's frame, and the data turns forwards, so against the data it turns twice:

```
ν·x*·e^{−jθ} = ν·s*·e^{−jθ}·e^{−jθ} = ν·s*·e^{−j2θ}        turns at −2 f_d
```

In the I/Q plane the image stretches the constellation into a slight ellipse fixed to the hardware. An ellipse looks the same after half a turn, so its long axis passes the data twice per turn.

### The squeeze on a switched mixer: four times per turn

The mixer works as a switch: it multiplies I and Q by square waves. The RF wave then takes the values ±I ± Q, so its peak is `|I| + |Q|`. That peak is largest when a point faces a diagonal (√2 times its distance from the centre) and smallest when it faces the I or Q axis. At gain 89 the PA squeezes the peaks, so points facing the diagonals are squeezed more.

With `x = I·S_c − Q·S_s` (square waves, `S² = 1`) and a PA cubic `a₃` < 0, the cube is `x³ = (I³ + 3IQ²)·S_c − (3I²Q + Q³)·S_s`, and at the carrier:

```
y = x + a₃·[(3/2)|x|²x − (1/2)x*³]
```

The `|x|²x` part depends only on the distance from the centre: a round squeeze that does not turn. The `x*³` part depends on the angle against the I and Q axes. On an axis `y = x(1 + a₃)`; on a diagonal `y = x(1 + 2a₃)`, twice the squeeze. Back in the data's frame:

```
x*³·e^{−jθ} = s*³·e^{−j3θ}·e^{−jθ} = s*³·e^{−j4θ}        turns at −4 f_d
```

Cubing the conjugate turns the term three times backwards while the data turns once forwards: four turns against the data. For QPSK, `s⁴ = −1`, so at the symbol instants `s*³ = −s`, and the term is a copy of the signal:

```
y ≈ s · [1 + (3/2)a₃ + (1/2)a₃·e^{−j4θ}]
```

The burst's gain swings at −4 f_d: squeezed most when the points face the diagonals, least when they face the axes. This is the gain-89 swing. With a sine-wave mixer the PA's squeeze would be round and give no swing. Its size follows the PA's cubic, which is why the swing is strong only at gain 89.

On the real captures, where the PA compresses (gain 89 at 433 and 915 MHz), the term has the sign this gives and about half its size: 0.21 and 0.16 of the PA's cubic, against 1/3 for ideal square waves, which fits a switch whose square waves are partly filtered before the PA. At 433 MHz it follows each radio's own cubic. A squeeze on each of the I and Q paths ahead of the mixer would turn at the same rate with the opposite sign, squeezing the axes most. The sign is measured against the directions of the leak's correction steps, taken to be the converters' I and Q axes. Where the PA barely compresses (gain 77, and gain 89 at 2400 MHz), a small term with the same sign remains, about 55 dB below the signal. A stage at fixed drive, such as the mixer's own output, could give it; that is not tested.

## One rule

A term built from `xᵏ·x*ᵐ` in the hardware's frame turns against the data at `(k − m − 1)·f_d`. The multiple is the number of times the term's pattern repeats in one turn:

| Fixed to the hardware | Term | Pattern | Turns at |
| :--- | :--- | :--- | ---: |
| LO leak | `L` | one point | −1 × f_d |
| IQ image | `ν·x*` | ellipse, repeats every half turn | −2 × f_d |
| PA on a switched mixer | `x*³` | square (peak `\|I\| + \|Q\|`), repeats every quarter turn | −4 × f_d |
| Its fifth order | `x⁵` | the counter-rotating pair of block 7a | +4 × f_d |
| Round squeeze | `\|x\|²x` | circle | 0 |

## The leak in the tail and under the burst

Each run's leak in the null tail sits on one of two or three points about one converter step apart: the transmitter's calibration, which UHD runs each time a transmit stream opens, lands on a different point from run to run. Under the burst the leak moves only 0.2–0.3 of that step, at both gains. The rest of it is a per-radio part, which kept its level from one session to the next in the one pair of sessions measured (12 radios, r 0.97). One reading, not yet tested: the converter rounds the constant correction in the null tail to a whole step, and during the burst the signal dithers the rounding, so the mean follows the finer correction.

## In the generator

A plain run takes every option below, with `--no-rx-dc` (the match set, the default since 2026-12-09); the ones that need `--leak-lattice` only where it runs (not 77_2400). `--no-match-captures` leaves them out, and each can then be given alone.

- `--hw-frame` (2026-12-09) turns the leak at −f_d and the gain-89 swing at −4 f_d, and draws one capture delay per run, in seconds, which sets where both start. With `--leak-lattice` the leak's states turn with the same clock.
- Without `--hw-swing` the swing still comes from the fitted I/Q-path block (block 7a in [`signal_chain.md`](signal_chain.md)), whose terms are the ones above; only its clock is new.
- `--inburst-leak` (with `--leak-lattice`) gives the leak under the burst its own per-radio value, which moves only 0.2–0.3 of the tail's step.
- `--leak-pn` gives the leak the burst's phase noise: the leak is the LO, so it stays coherent with the carrier through a run, as on the real captures.
- `--hw-image` (with `--leak-lattice`) puts the image at the modulator, turning at −2 f_d with the run's clock, in place of the IQ block in the data's frame; it passes the PA, which adds its own counter-turning line.
- `--hw-swing` (with `--leak-lattice` and `--hw-frame`) builds the swing in this frame: the `x*³` term, sized from the run's own PA cubic where the PA compresses and at the measured floor elsewhere, plus a breathing of the compression curve (`|x|²x` and `|x|⁴x` swinging at measured ratios to it). It gives gain 77 its swing too (block 7c in [`signal_chain.md`](signal_chain.md)).

What rests on what:

- **Measured on the real captures:** the three rates; that the leak, the image and the swing start from one clock; the sign and size of the `x*³` term where the PA compresses; the breathing of the compression curve, whose cause is not modelled; the leak under the burst.
- **From UHD's source:** the remainder `f_d` and the FPGA's frequency word (`ad9361_device.cpp`, `multi_usrp.cpp`, `dsp_core_utils.hpp`), and that the transmitter's calibration, which sets the DC correction, runs each time a transmit stream opens.
- **Not checked in the chip's documentation:** that the AD9361's mixer switches, and the rounding reading of the leak under the burst.

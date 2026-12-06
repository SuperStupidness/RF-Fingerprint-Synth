"""Signal chain of synth_dataset.py with the command-line options beside the block each one acts on.

Block numbers and order follow docs/signal_chain.md, "Block models". Edit BLOCKS when an option is added, renamed or retired,
then run from the repository root:

    python analysis_scripts/fig_signal_chain.py            # -> figures/signal_chain_flags.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent.parent / "figures" / "signal_chain_flags.png"

# how the block's parameters are set by default (fingerprint-only variation)
ROLE = {
    "radio": ("#F6E3C5", "#B26A00", "per radio"),
    "run": ("#DCE8F7", "#2F6DB5", "fleet, drawn per run"),
    "fleet": ("#E4F1E1", "#3F8A3A", "fleet, fixed"),
    "rx": ("#EFE3EF", "#7D4A80", "receiver"),
    "none": ("#FFFFFF", "#222222", None),
}

# (column, number, title, model, role, optional, [(flag, what it does)])
BLOCKS = [
    (0, "1", "Burst", "preamble + QPSK data + null tail, SRRC", "none", False, []),
    (0, "2", "IQ imbalance", "skew at the modulator, inverse-calibrated", "run", False,
     [("--iq-at-modulator", "values as given, not calibrated"),
      ("--iq-before-pa", "on the PA input, values as given"),
      ("--per-radio-iq-phase", "phase: this radio's own (77_433)")]),
    (0, "3", "Burst transient", "x g(t),  g = 1 + L (s1 t + s2 t^2 + s3 t^3)", "run", False,
     [("--per-radio-transient", "level: this radio's own")]),
    (0, "4", "Phase noise", "x exp(j phi(t)), one process per run", "fleet", False,
     [("--per-radio-pn", "every radio's own (default: 5 at 2400)"),
      ("--pn-far", "adds 0.5-1.5 MHz (2400 MHz)"),
      ("--pn-sample-rate", "drawn at the sample rate, to 2.5 MHz")]),
    (0, "5", "TX LO leakage", "+ tone next to the carrier, into the PA", "radio", False,
     [("--leak-tail-cal", "level as read in the null tail"),
      ("--leak-phase", "angle: this radio's own")]),
    (0, "6", "PA", "u + b u|u|^2", "radio", False,
     [("--pa-quintic", "adds b5 u|u|^4 (89_433, 89_915)"),
      ("--pa-gain77", "small cubic at gain 77")]),
    (0, "7", "Gain-89 modulation", "I/Q-path product (89_433) or gain step", "fleet", False,
     [("--no-gain89-mod", "block off"),
      ("--pa-mod-full", "earlier: gain step + in-band, broadband"),
      ("--pa-mod-shaped", "earlier: broadband with real spectrum"),
      ("--static-swing", "fixed distortion's swing (89_433)")]),
    (0, "8", "ISI", "taps at -1, +1 symbol, slid in frequency", "run", False, []),
    (0, "9", "Band ripple", "301-tap FIR per config", "fleet", False, []),
    (1, "", "Channel", "off by default; 3GPP TDL tap bank", "none", True,
     [("--channel NAME", "on, one draw per run"),
      ("--channel-per-burst", "new draw every burst"),
      ("--channel-fade", "SNR follows the channel gain")]),
    (1, "10", "Carrier offset", "x exp(j 2 pi eps fc t)", "radio", False, []),
    (1, "11", "Receiver DC", "+ D exp(j theta)", "run", False, []),
    (1, "12", "Sampling clock", "delay per burst, tied to the carrier offset", "radio", False, []),
    (1, "13", "Noise", "white Gaussian, level from snr_db", "run", False,
     [("--snr-drop-db X", "how far down the SNR reaches")]),
    (1, "14", "Receiver spur", "phase tone, 1168 samples; 433 / 2400 MHz", "rx", False,
     [("--rx-spur", "on at 915 MHz too"),
      ("--no-rx-spur", "off at 433 / 2400 MHz too")]),
    (1, "15", "Receive filter", "FIR fitted to the null-tail spectrum", "rx", False, []),
    (1, "16", "Post-filter floor", "45 dB below the noise, while transmitting", "rx", False, []),
    (1, "", "Synthetic capture", "SigMF, real capture layout", "none", False, []),
]
NOTE = ("--per-radio-nuisance: blocks 2, 3, 4, 8, 11 and 13 and the carrier-offset spread use this radio's own measured "
        "values in place of the fleet's.\n"
        "--match-captures: the options above that bring the twins closest to real captures for the config "
        "(docs/training_sets.md, \"Closest match to the real captures\"); none at 915 MHz.")

BW, BH, GAP = 3.7, 0.66, 0.30                      # box width, height, vertical gap
X0 = (0.2, 9.5)                                    # left edge of each column
FLAG_DX = 0.14


def main():
    fig, ax = plt.subplots(figsize=(18.1, 9.6))
    top = 9.55
    ax.set_xlim(0, 18.1); ax.set_ylim(0, 10.6); ax.axis("off")
    for c, title in enumerate(("TRANSMIT PATH", "CHANNEL AND RECEIVE PATH")):
        ax.text(X0[c] + BW / 2, top + 0.22, title, ha="center", va="bottom", fontsize=11, color="#555555")
    ax.text(X0[0] + BW + FLAG_DX, top + 0.22, "options", ha="left", va="bottom", fontsize=11, color="#555555")
    ax.text(X0[1] + BW + FLAG_DX, top + 0.22, "options", ha="left", va="bottom", fontsize=11, color="#555555")
    row = [0, 0]
    centre = {}
    for i, (c, num, title, model, role, optional, flags) in enumerate(BLOCKS):
        y = top - row[c] * (BH + GAP) - BH
        row[c] += 1
        fill, edge, _ = ROLE[role]
        ax.add_patch(Rectangle((X0[c], y), BW, BH, facecolor=fill, edgecolor=edge, linewidth=1.6,
                               linestyle="--" if optional else "-"))
        label = f"{num}. {title}" if num else title
        ax.text(X0[c] + BW / 2, y + BH * 0.64, label, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(X0[c] + BW / 2, y + BH * 0.25, model, ha="center", va="center", fontsize=8.5, color="#444444")
        centre[i] = (X0[c] + BW / 2, y)
        n = len(flags)
        for k, (flag, what) in enumerate(flags):
            yy = y + BH / 2 + (n - 1) * 0.095 - k * 0.19
            ax.text(X0[c] + BW + FLAG_DX, yy, flag, ha="left", va="center", fontsize=8.6, family="monospace",
                    color="#111111")
            ax.text(X0[c] + BW + FLAG_DX + 2.2, yy, what, ha="left", va="center", fontsize=8.2, color="#555555")
    idx = {0: [i for i, b in enumerate(BLOCKS) if b[0] == 0], 1: [i for i, b in enumerate(BLOCKS) if b[0] == 1]}
    for c in (0, 1):
        for a, b in zip(idx[c][:-1], idx[c][1:]):
            x, y = centre[a]
            ax.add_patch(FancyArrowPatch((x, y), (x, centre[b][1] + BH), arrowstyle="-|>", mutation_scale=12,
                                         color="#222222", linewidth=1.2))
    # from the last transmit block to the first block of the second column
    xa, ya = centre[idx[0][-1]]
    xb, yb = centre[idx[1][0]]
    xm = X0[1] - 0.22
    ybot = ya - 0.28
    ax.plot([xa, xa, xm, xm], [ya, ybot, ybot, yb + BH / 2], color="#222222", linewidth=1.2)
    ax.add_patch(FancyArrowPatch((xm, yb + BH / 2), (X0[1], yb + BH / 2), arrowstyle="-|>", mutation_scale=12,
                                 color="#222222", linewidth=1.2))
    # legend
    lx, ly = 0.2, 10.28
    ax.text(lx, ly, "Default source of the block's parameters:", ha="left", va="center", fontsize=9.5)
    lx += 3.95
    for key in ("radio", "run", "fleet", "rx"):
        fill, edge, name = ROLE[key]
        ax.add_patch(Rectangle((lx, ly - 0.11), 0.3, 0.22, facecolor=fill, edgecolor=edge, linewidth=1.4))
        ax.text(lx + 0.4, ly, name, ha="left", va="center", fontsize=9.5)
        lx += 0.4 + 0.1 * len(name) + 0.6
    ax.add_patch(Rectangle((lx, ly - 0.11), 0.3, 0.22, facecolor="white", edgecolor="#222222", linewidth=1.4,
                           linestyle="--"))
    ax.text(lx + 0.4, ly, "off unless its option is given", ha="left", va="center", fontsize=9.5)
    ax.text(0.2, 0.25, NOTE, ha="left", va="center", fontsize=9, color="#111111")
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

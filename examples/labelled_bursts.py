"""Labelled bursts for a radio-identification network: an EXAMPLE, not the recipe behind the README's table.

The numbers in the README and docs/training_sets.md were measured on sets made by the measurement repository's
dataset builder (not public). This script does that builder's run-to-run widening (its --widen pn=1,pa=0.7) with the
generator's variation spec, and leaves out the builder's other steps: the PA quintic's shift, payload pools and
shared payloads, --neutralise, --population and burst detection. No network has been trained on its output.

Each radio gets its own seed, numpy default_rng([seed, i]) with i its place among the config's radios in serial
order, and runs of bursts cut at fixed slots of BURST_SPACING samples. A burst starts within one sample of its slot
for 20 bursts or fewer (the clock moves it by at most 2.4e-6 x 6525 x 19 = 0.3 sample). Written radio by radio in the
format of the classifier-repro release's evaluation bursts, which classifier_repro/reproduce_classifier_table.py
reads: <radio>_x.npy (runs x bursts, BURST_LEN) complex64, <radio>_run.npy, <radio>_tx.npy (runs, BURST_LEN) complex64,
<radio>_txrun.npy; set.json holds the labels (radios in serial order) and how the set was made.

Widening, as the builder's: per run, Re b and Im b of the PA cubic are drawn about the radio's own value with
sd = k_pa x their standard deviation (ddof 0) over all radios of the config, and the phase-noise curve is moved by a
level drawn with sd = k_pn x the standard deviation of the radios' own curve levels at 1 kHz.

    python examples/labelled_bursts.py --tiny                                   # 3 radios, 2 runs of 4 bursts: seconds
    python examples/labelled_bursts.py --config 89_433 --runs 10 --bursts 20    # 24 radios, about 250 MB
    python examples/labelled_bursts.py --config 89_433 --runs 300 --bursts 20   # the builder's run count: about 7.5 GB
"""
import argparse
import contextlib
import hashlib
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synth_dataset as sd  # noqa: E402

TINY = ("30BF779", "30BF7B6", "30ECB80")


def profile(radio: str, config: str) -> tuple[dict, dict]:
    """profile_from_log, its printed notices passed on except the CFO note (as a normal command-line run)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prof, var = sd.profile_from_log(radio, config)
    for line in buf.getvalue().splitlines():
        if not line.strip().startswith("CFO: precise per-run values for all"):
            print(line)
    return prof, var


def level_1k(curve: Sequence[Sequence[float]]) -> float:
    """dB(rad^2/Hz) at 1 kHz of a curve of (Hz, dB) points, linear in log10 f (the builder's reading)."""
    f, lv = zip(*curve)
    return float(np.interp(3.0, np.log10(f), lv))


def load(out: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The set as one array: x (N, BURST_LEN) complex64, y (N,) int64 labels in the order of set.json's radios."""
    radios = json.loads((Path(out) / "set.json").read_text())["radios"]
    xs = [np.load(Path(out) / f"{r}_x.npy") for r in radios]
    return np.concatenate(xs), np.concatenate([np.full(len(x), i, np.int64) for i, x in enumerate(xs)])


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="89_433")
    ap.add_argument("--radios", default="", help="comma-separated serials (default: every radio of the config)")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--bursts", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widen-pa", type=float, default=0.7, help="k_pa (0: the PA cubic fixed per radio)")
    ap.add_argument("--widen-pn", type=float, default=1.0, help="k_pn (0: the phase-noise level fixed)")
    ap.add_argument("--out", default="labelled_bursts")
    ap.add_argument("--tiny", action="store_true", help=f"{', '.join(TINY)}, 2 runs of 4 bursts")
    a = ap.parse_args(argv)
    if a.tiny:
        a.radios, a.runs, a.bursts = ",".join(TINY), 2, 4
    every = list(sd._radio_configs())                     # all radios, serial order: the seed index and the spreads
    radios = sorted(a.radios.split(",")) if a.radios else every
    if set(radios) - set(every):
        raise SystemExit(f"no radio {', '.join(sorted(set(radios) - set(every)))}; python synth_dataset.py --list-radios")
    out = Path(a.out)
    if (out / "set.json").exists():
        raise SystemExit(f"{out} already holds a set; choose another --out or remove it")
    n = len(radios) * a.runs * a.bursts
    print(f"{len(radios)} radios x {a.runs} runs x {a.bursts} bursts = {n} bursts, about "
          f"{n * sd.BURST_LEN * 8 / 1e6:.0f} MB, to {out}")
    profs = {r: profile(r, a.config) for r in every}
    b = np.array([complex(p["pa_b_re"], p["pa_b_im"]) for p, _ in profs.values()])
    lv = [level_1k(p.get("pn_curve_fitted") or p["pn_curve"]) for p, _ in profs.values()]
    sds = {"pa_b_re": float(np.std(b.real)), "pa_b_im": float(np.std(b.imag)), "pn_level_1k_db": float(np.std(lv))}
    out.mkdir(parents=True, exist_ok=True)
    for r in radios:
        prof, var = profs[r]
        if a.widen_pa:
            var["pa_b_re"] = {"kind": "gauss", "sd": a.widen_pa * sds["pa_b_re"]}
            var["pa_b_im"] = {"kind": "gauss", "sd": a.widen_pa * sds["pa_b_im"]}
        if a.widen_pn:
            var["pn_level_db"] = {"kind": "gauss", "sd": a.widen_pn * sds["pn_level_1k_db"]}
        rng = np.random.default_rng([a.seed, every.index(r)])
        state: dict = {}                                  # synth_run's run-to-run memory (ar1 parameters)
        x = np.empty((a.runs * a.bursts, sd.BURST_LEN), np.complex64)
        tx_runs = np.empty((a.runs, sd.BURST_LEN), np.complex64)
        for k in range(a.runs):
            tx, rx, _ = sd.synth_run(prof, var, rng, state, a.bursts)
            x[k * a.bursts:(k + 1) * a.bursts] = rx.reshape(a.bursts, sd.BURST_SPACING)[:, :sd.BURST_LEN]
            tx_runs[k] = tx[:sd.BURST_LEN]
        np.save(out / f"{r}_x.npy", x)
        np.save(out / f"{r}_run.npy", np.repeat(np.arange(1, a.runs + 1), a.bursts))
        np.save(out / f"{r}_tx.npy", tx_runs)
        np.save(out / f"{r}_txrun.npy", np.arange(1, a.runs + 1))
        print(f"  {r}: {len(x)} bursts")
    data = sd._setting("DATA")
    (out / "set.json").write_text(json.dumps({
        "radios": radios, "config": a.config, "runs": a.runs, "bursts": a.bursts, "seed": a.seed,
        "seed_rule": "numpy default_rng([seed, i]), i = the radio's place among the config's radios in serial order",
        "k_pa": a.widen_pa, "k_pn": a.widen_pn, "between_radio_sd": sds,
        "data_files_md5": {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(data.iterdir()) if p.is_file()},
        "synth_dataset_md5": hashlib.md5(Path(sd.__file__).read_bytes()).hexdigest(),
        "numpy": np.__version__, "scipy": scipy.__version__}, indent=1))
    print(f"labels and provenance -> {out / 'set.json'}")


if __name__ == "__main__":
    main()

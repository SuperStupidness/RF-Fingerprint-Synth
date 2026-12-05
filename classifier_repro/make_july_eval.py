"""The real evaluation bursts for the reviewer script (2026-12-05): July reference runs 21-30 and test runs 91-100.

    python classifier_repro/make_july_eval.py BURSTS realtrain 89_433 OUT

BURSTS/realtrain holds the real July captures cut into bursts; it is not public.

Writes OUT/<config>/<radio>_{x,run,tx,txrun}.npy for every radio of the set (x: (bursts, 6500) complex64, all 50
bursts of each kept run; tx: one transmitted burst per kept run) and OUT/manifest.json (counts, the source files' md5).
OUT must not exist."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

RUNS = list(range(21, 31)) + list(range(91, 101))


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def save(path: Path, arr: np.ndarray) -> None:
    buf = io.BytesIO()
    np.save(buf, arr)
    path.write_bytes(buf.getvalue())


def main(argv: list) -> None:
    root, name, cfg, out = Path(argv[0]), argv[1], argv[2], Path(argv[3])
    if out.exists():
        raise SystemExit(f"{out} exists: not overwritten")
    man = json.loads((root / name / "manifest.json").read_text())
    radios = sorted(r for r, n in man["counts"][cfg].items() if n)
    counts, src = {}, {}
    for r in radios:
        d = root / name / cfg
        run, txrun = np.load(d / f"{r}_run.npy"), np.load(d / f"{r}_txrun.npy")
        if not set(RUNS) <= set(run.tolist()) or not set(RUNS) <= set(txrun.tolist()):
            raise SystemExit(f"{name} {cfg} {r}: runs 21-30 and 91-100 must all be present")
        m, mt = np.isin(run, RUNS), np.isin(txrun, RUNS)
        (out / cfg).mkdir(parents=True, exist_ok=True)
        save(out / cfg / f"{r}_x.npy", np.load(d / f"{r}_x.npy", mmap_mode="r")[m])
        save(out / cfg / f"{r}_run.npy", run[m])
        save(out / cfg / f"{r}_tx.npy", np.load(d / f"{r}_tx.npy")[mt])
        save(out / cfg / f"{r}_txrun.npy", txrun[mt])
        counts[r] = int(m.sum())
        src[r] = {k: md5(d / f"{r}_{k}.npy") for k in ("x", "run", "tx", "txrun")}
        print(r, counts[r], flush=True)
    m = dict(source=f"{name} (runs 21-30 reference, 91-100 test)", configs=[cfg], radios=radios,
             counts={cfg: counts}, source_md5={cfg: src}, script="classifier_repro/make_july_eval.py")
    (out / "manifest.json").write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

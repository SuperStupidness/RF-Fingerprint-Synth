"""data/iq_phase.json for --per-radio-iq-phase, from the cyclostationary session's per-radio IQ phase tables.

Each table (iq_time/iq_phase_table.py, one per config) holds, per radio, the July run mean of iq_phase_deg (deg,
the convention fed to add_iq_imbalance), its standard error, the run-to-run sd and the estimator's floor per run.
Written per config: each radio's mean, and the fleet's run-to-run spread beyond the floor,
sqrt(mean sd^2 - mean floor^2) (deg), clipped at 0.

    python analysis_scripts/make_iq_phase.py ../cyclo_results/iq_phase_77_433.tsv [more tables] \
        --runs "1-10, 21-100 without 25-97 step 8 (80 runs)" [--out data/iq_phase.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAT = 1


def read_table(path: Path) -> tuple[str, dict[str, dict[str, float]]]:
    """(config, {radio: {mean_deg, se_deg, run_sd_deg, floor_deg, n_runs}}) from one iq_phase_<config>.tsv."""
    lines = Path(path).read_text().splitlines()
    cfg = lines[0].lstrip("# ").split(":")[0].strip()
    head = lines[1].split("\t")
    col = {k: head.index(k) for k in ("radio", "n_runs", "mean_phase_deg", "se_deg", "run_sd_deg",
                                      "floor_per_run_deg")}
    rows = {}
    for ln in lines[2:]:
        if not ln.strip():
            break
        f = ln.split("\t")
        rows[f[col["radio"]]] = dict(mean_deg=float(f[col["mean_phase_deg"]]), se_deg=float(f[col["se_deg"]]),
                                     run_sd_deg=float(f[col["run_sd_deg"]]),
                                     floor_deg=float(f[col["floor_per_run_deg"]]), n_runs=int(f[col["n_runs"]]))
    if len(cfg.split("_")) != 2 or not rows:
        raise ValueError(f"{path}: not an iq_phase table (config {cfg!r}, {len(rows)} radios)")
    return cfg, rows


def excess_deg(rows: dict[str, dict[str, float]]) -> float:
    """sqrt(mean run_sd^2 - mean floor^2) over the radios, deg, clipped at 0."""
    v = (sum(r["run_sd_deg"] ** 2 for r in rows.values()) - sum(r["floor_deg"] ** 2 for r in rows.values())) / len(rows)
    return math.sqrt(max(v, 0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tables", nargs="+")
    ap.add_argument("--out", default=str(HERE.parent / "data" / "iq_phase.json"))
    ap.add_argument("--runs", required=True, help="the July runs the tables' means cover, as text, written with each")
    a = ap.parse_args()
    configs: dict[str, dict] = {}
    inputs: dict[str, dict[str, str]] = {}
    for t in a.tables:
        cfg, rows = read_table(Path(t))
        if cfg in configs:
            raise SystemExit(f"two tables for {cfg}")
        configs[cfg] = {"excess_run_sd_deg": round(excess_deg(rows), 6), "july_runs": a.runs,
                        "radios": {r: {k: v[k] for k in ("mean_deg", "se_deg", "n_runs")} for r, v in sorted(rows.items())}}
        inputs[cfg] = {"file": Path(t).name, "md5": hashlib.md5(Path(t).read_bytes()).hexdigest()}
    doc = {"format": FORMAT,
           "what": "--per-radio-iq-phase: per radio and config, the July run mean of iq_phase_deg (deg, the convention "
                   "fed to add_iq_imbalance) from the cyclostationary session's iq_time estimator, and the fleet's "
                   "run-to-run spread beyond the estimator floor (deg; an upper estimate)",
           "script": "analysis_scripts/make_iq_phase.py",
           "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
           "inputs": inputs, "configs": configs}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    for c, v in configs.items():
        print(f"{c}: {len(v['radios'])} radios, excess {v['excess_run_sd_deg']} deg -> {a.out}")


if __name__ == "__main__":
    main()

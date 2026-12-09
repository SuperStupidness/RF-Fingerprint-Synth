"""Phase-noise level rule and the shipped levels (2026-12-06b: 30ECB71/89_433's failed run-60 fit left out).

Rule (synth_dataset.pn_level_rule): ratio = sd of the radios' levels at 10 kHz (ddof 1) / median of their run-to-run
sds; below PN_LEVEL_GAIN_MIN (1.5) every radio gets the fleet mean, else each radio keeps its own level.
Named inputs and expected outputs:
  1 levels [-91.0, -90.8, -90.6] dB, run sds [0.2, 0.2, 0.2]: sd 0.2 / 0.2 = 1.0, fleet mean. The third level at -126.2
    with run sd 86.6 (a failed per-run fit in the mean): sd 20.385 / median 0.2 = 101.9, own levels
  2 shipped data/isi_taps.json, per config: ratio 0.55 at 89_433 (41.94 with --old-pn-level), 0.76 at 89_915, 1.89 at
    89_2400, 0.67 at 77_433, 1.22 at 77_915, 0.97 at 77_2400 (two decimals): the fleet mean everywhere but 89_2400
  3 no stored level below -150 dB and no run-to-run sd above 5 dB in any entry; 30ECB71/89_433 from 5 runs, its earlier
    fields (6 runs) in its "old_pn_level" block
  4 profile_from_log at 89_433: pn_level_shared true by default, with --per-radio-nuisance and with --per-radio-pn;
    false with --old-pn-level, where 30ECB71's pn_mask is the earlier one; false at 89_2400
    python -m pytest -q tests/test_pn_level.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd  # noqa: E402

TAPS = json.loads((G / "data" / "isi_taps.json").read_text())
CFGS = ("89_433", "89_915", "89_2400", "77_433", "77_915", "77_2400")
RATIO = {"89_433": 0.55, "89_915": 0.76, "89_2400": 1.89, "77_433": 0.67, "77_915": 1.22, "77_2400": 0.97}


def _prof(radio, cfg, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return sd.profile_from_log(radio, cfg, **kw, match_captures=False)[0]


def _cfg_values(cfg, old=False):
    vals = [dict(v, **{q: w for q, w in v.get("old_pn_level", {}).items() if q.startswith("pn_")}) if old else v
            for k, v in TAPS.items() if k.endswith("/" + cfg) and isinstance(v, dict)]
    return ([v["pn_level_db_10k"] for v in vals if v.get("pn_level_db_10k") is not None],
            [v["pn_level_sd_db"] for v in vals if v.get("pn_level_sd_db")])


def test_rule_closed_form():
    # ratio = std(levels, ddof=1) / median(sds): [-91.0, -90.8, -90.6] -> 0.2 / 0.2 = 1.0 < 1.5, the fleet mean
    ratio, below = sd.pn_level_rule([-91.0, -90.8, -90.6], [0.2, 0.2, 0.2])
    assert ratio == pytest.approx(1.0, abs=1e-12) and below
    # one failed fit in a radio's mean: [-91.0, -90.8, -126.2], sds [0.2, 0.2, 86.6] -> 20.385 / 0.2 = 101.9, own levels
    ratio, below = sd.pn_level_rule([-91.0, -90.8, -126.2], [0.2, 0.2, 86.6])
    assert ratio == pytest.approx(np.sqrt(((11.6667 ** 2 + 11.8667 ** 2 + 23.5333 ** 2) / 2)) / 0.2, rel=1e-4)
    assert ratio == pytest.approx(101.9, abs=0.05) and not below


@pytest.mark.parametrize("cfg", CFGS)
def test_shipped_ratios(cfg):
    ratio, below = sd.pn_level_rule(*_cfg_values(cfg))
    assert round(ratio, 2) == RATIO[cfg]
    assert below == (cfg != "89_2400")


def test_old_fields_ratio():
    ratio, below = sd.pn_level_rule(*_cfg_values("89_433", old=True))
    assert round(ratio, 2) == 41.94 and not below


def test_no_failed_fit_stored():
    lv = {k: v for k, v in TAPS.items() if isinstance(v, dict) and v.get("pn_level_db_10k") is not None}
    assert len(lv) == 144
    assert all(v["pn_level_db_10k"] > -150 and (v.get("pn_level_sd_db") or 0) <= 5 for v in lv.values())
    e = TAPS["30ECB71/89_433"]
    assert e["pn_n_level_runs"] == 5 and e["old_pn_level"]["pn_n_level_runs"] == 6
    assert e["old_pn_level"]["pn_level_db_10k"] < -126 and e["pn_level_db_10k"] > -91


@pytest.mark.parametrize("kw", [{}, {"fingerprint_only": False}, {"per_radio_pn": True}])
def test_profile_shared_at_433(kw):
    assert _prof("30ECB71", "89_433", **kw)["pn_level_shared"] is True
    assert _prof("30BF779", "89_2400", **kw)["pn_level_shared"] is False


def test_old_pn_level_profile():
    p = _prof("30ECB71", "89_433", old_pn_level=True, fingerprint_only=False)
    assert p["pn_level_shared"] is False and p["old_pn_level"] is True
    assert p["pn_mask"] == TAPS["30ECB71/89_433"]["old_pn_level"]["pn_mask"]

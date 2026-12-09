"""The match set: the default since 2026-12-09 (third update), its opt-out and its list of 2026-11-17.

Named inputs and expected outputs (RADIO 30BF7B6, profile_from_log at the six configs; "explicit" = the options given
one by one with match_captures=False):
  1 the default (match_captures not given) and match_captures=True give exactly the profile and variation spec of the
    config's explicit list (LISTS); the printed expansion line names that list
  2 old_match_captures=True gives exactly those of the 2026-11-17 list (OLD), with or without match_captures=True;
    with match_captures=False it stops
  3 an option the run cannot take with the others given is left out, with the ones that need it, and named on a
    "left out" line; the profile equals that of the reduced explicit list (CONFLICTS). An option given explicitly is
    not left out: it stops as before
  4 the IQ and ground truth of one short run follow the profile: the default and the explicit list give the same bytes
    at 89_915 (1 and 2 cover the profile at every config)
  5 a data folder without the four transmitter-frame tables (SG_DATA_DIR, as an older refit): at 89_433 the four
    options that need them are left out, each named "not in the data folder", and --leak-tail-cal --leak-phase stay;
    the profile equals that of the reduced explicit list in the same folder
  6 the command line passes None (no option), False (--no-match-captures) or True (--match-captures), and
    profile_from_log takes MATCH_CAPTURES_BY_DEFAULT (True) for None
    python -m pytest -q tests/test_match_captures.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd  # noqa: E402

RADIO = "30BF7B6"
CFGS = ("89_433", "89_915", "89_2400", "77_433", "77_915", "77_2400")
SEVEN = dict(no_rx_dc=True, leak_lattice=True, hw_frame=True, inburst_leak=True, leak_pn=True, hw_image=True,
             hw_swing=True)
LISTS = {"89_433": dict(pa_quintic=True, **SEVEN), "89_915": SEVEN,
         "89_2400": dict(per_radio_pn=True, pn_far=True, **SEVEN), "77_433": dict(pa_77=True, **SEVEN),
         "77_915": SEVEN,
         "77_2400": dict(pa_77=True, per_radio_pn=True, pn_far=True, leak_cal=True, leak_phase=True, no_rx_dc=True,
                         hw_frame=True, leak_pn=True)}
OLD = {"89_433": dict(pa_quintic=True, leak_cal=True, leak_phase=True), "89_915": {},
       "89_2400": dict(per_radio_pn=True, pn_far=True, leak_cal=True, leak_phase=True),
       "77_433": dict(pa_77=True, leak_cal=True, leak_phase=True), "77_915": {},
       "77_2400": dict(pa_77=True, per_radio_pn=True, pn_far=True, leak_cal=True, leak_phase=True)}
_NO = ("leak_lattice", "inburst_leak", "hw_image", "hw_swing")
CONFLICTS = {    # name: (config, options given, reduced explicit list, the options named as left out)
    "no_gain89_mod": ("89_433", dict(pa_mod=False),
                      dict(pa_quintic=True, leak_cal=True, leak_phase=True, no_rx_dc=True, hw_frame=True, leak_pn=True),
                      _NO),
    "iq_after_pa": ("89_433", dict(iq_after_pa=True, leak_after_pa=True),
                    dict(pa_quintic=True, **{k: v for k, v in SEVEN.items() if k != "hw_image"}), ("hw_image",)),
    "per_burst_pn": ("89_915", dict(continuous_pn=False), {k: v for k, v in SEVEN.items() if k != "leak_pn"},
                     ("leak_pn",)),
    "static_swing": ("89_433", dict(static_swing=True),
                     dict(pa_quintic=True, **{k: v for k, v in SEVEN.items() if k != "hw_swing"}), ("hw_swing",)),
    "pa_mod_full": ("77_915", dict(pa_mod_full=True), dict(no_rx_dc=True, hw_frame=True, leak_pn=True), _NO),
    "old_leakage": ("89_2400", dict(old_leakage=True),
                    dict(per_radio_pn=True, pn_far=True, leak_cal=True, leak_phase=True, no_rx_dc=True, leak_pn=True),
                    _NO + ("hw_frame",)),
}


def _prof(cfg, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prof, var = sd.profile_from_log(RADIO, cfg, **kw)
    return json.dumps([prof, var], sort_keys=True, default=str), buf.getvalue()


def _explicit(cfg, **kw):
    return _prof(cfg, match_captures=False, **kw)[0]


def _line(out, head):
    return next(ln.strip() for ln in out.splitlines() if ln.strip().startswith(head))


@pytest.mark.parametrize("cfg", CFGS)
def test_default_equals_explicit(cfg):
    got, out = _prof(cfg)
    assert got == _explicit(cfg, **LISTS[cfg]) == _prof(cfg, match_captures=True)[0]
    named = _line(out, f"--match-captures at {cfg}:").split(":", 1)[1].split()
    assert sorted(named) == sorted(sd.MATCH_FLAGS[k] for k in LISTS[cfg])
    assert "left out" not in out


@pytest.mark.parametrize("cfg", CFGS)
def test_old_list(cfg):
    assert sd.MATCH_CAPTURES_2026_11_17.get(cfg, ()) == tuple(OLD[cfg])
    want = _explicit(cfg, **OLD[cfg])
    assert _prof(cfg, old_match_captures=True)[0] == want
    assert _prof(cfg, match_captures=True, old_match_captures=True)[0] == want


def test_old_with_opt_out_stops():
    with pytest.raises(SystemExit, match="not with --no-match-captures"):
        _prof("89_433", match_captures=False, old_match_captures=True)


@pytest.mark.parametrize("name", CONFLICTS)
def test_left_out(name):
    cfg, given, reduced, left = CONFLICTS[name]
    got, out = _prof(cfg, **given)
    assert got == _explicit(cfg, **reduced, **given)
    named = _line(out, "--match-captures left out:")
    assert sorted(f for f in sd.MATCH_FLAGS.values() if f + " (" in named) == sorted(sd.MATCH_FLAGS[k] for k in left)


def test_given_option_still_stops():
    with pytest.raises(SystemExit, match="--hw-image replaces the IQ block"):
        _prof("89_433", hw_image=True, iq_after_pa=True)


TABLES = ("leak_lattice_table.json", "inburst_dc_table.json", "iq_image_table.json", "swing_kap_table.json")


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def test_missing_tables_left_out(tmp_path, monkeypatch):
    data = tmp_path / "data"
    shutil.copytree(G / "data", data, copy_function=_link_or_copy, ignore=shutil.ignore_patterns(*TABLES))
    monkeypatch.setenv("SG_DATA_DIR", str(data))
    got, out = _prof("89_433")
    named = _line(out, "--match-captures left out:")
    for k in ("leak_lattice", "inburst_leak", "hw_image", "hw_swing"):
        assert f"{sd.MATCH_FLAGS[k]} (data/" in named and "not in the data folder" in named, named
    assert got == _explicit("89_433", pa_quintic=True, leak_cal=True, leak_phase=True, no_rx_dc=True, hw_frame=True,
                            leak_pn=True)


def test_command_line_default():
    assert sd.MATCH_CAPTURES_BY_DEFAULT is True
    seen = []
    real = sd.profile_from_log

    def spy(*a, **k):
        seen.append(k["match_captures"])
        return real(*a, **k)
    with pytest.MonkeyPatch.context() as m, contextlib.redirect_stdout(io.StringIO()):
        m.setattr(sd, "profile_from_log", spy)
        for extra in ([], ["--no-match-captures"], ["--match-captures"]):
            sd.main(["--radio", RADIO, "--config", "89_915", "--dry-run"] + extra)
    assert seen == [None, False, True]


def test_iq_follows_profile():
    runs = []
    for kw in ({}, dict(match_captures=False, **LISTS["89_915"])):
        with contextlib.redirect_stdout(io.StringIO()):
            prof, var = sd.profile_from_log(RADIO, "89_915", **kw)
            tx, rx, truth = sd.synth_run(prof, var, np.random.default_rng(5), {}, 3)[:3]
        runs.append((np.asarray(tx).tobytes(), np.asarray(rx).tobytes(), json.dumps(truth, sort_keys=True, default=str)))
    assert runs[0] == runs[1]

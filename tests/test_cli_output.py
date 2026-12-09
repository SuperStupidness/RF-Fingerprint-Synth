"""Where output goes, what a run prints and what -h shows (2026-12-06, eighth and ninth updates).

Named inputs and expected outputs (QUICK = the README's quick start: 30BF7B6, 77_433, 2 runs of 6 bursts):
  1 a relative output path is taken from the working folder: QUICK from the command line with cwd = tmp and
    --out ./out writes tmp/out/30BF7B6/77_433 and leaves the repository's out/ as it was; generate(out="rel") under a
    changed working folder writes <cwd>/rel/<radio>/<config> and returns that path. Without --out the set goes in
    New_captures/4QAM_<radio>syn_sweep_<stamp>_syn/<config> under the working folder, with no radio folder
  2 one --out holds a set of radios: a second radio goes in its own folder and the first set's files keep their md5.
    A second set into one radio/config folder stops before writing: the same radio again (the message names the radio
    and --out), and a folder holding only run_001. generate(write_data=False) on an existing set still runs and writes
    the same ground_truth.json. A profile without "radio" stops with a message
  5 the earlier layout: --no-radio-folder and generate(radio_folder=False) write <out>/<config>; the transmitted and
    received IQ, profile.json and ground_truth.json are byte-equal to the default's under <out>/<radio>/<config>.
    With it two radios meet again and the second stops, the message naming both and --out <out>/<radio>; the first
    set's files keep their md5. write_data=False replays a set in either layout, given the same radio_folder
  3 a normal run prints a short summary: at most 10 lines, the carrier, "options: none", "run 2/2" with the size to
    one decimal, the folder; the last line names it. With --match-captures at 89_433 the expansion line (the list
    of 2026-12-09) and "options: --match-captures" are printed. --dry-run prints the parameter table
  4 -h shows the basics, variation, optional blocks and --match-captures, not the twelve other closer-match options
    nor --no-rx-spur, in at most 70 lines; --help-advanced shows those and everything -h shows; hidden options in
    neither. "1 run of 2 bursts" in the summary. The receive SigMF annotation counts the samples in the file, at most
    CHUNK_SAMPLES (6 bursts: 39150; CHUNK_SAMPLES + 10 samples: CHUNK_SAMPLES)
    python -m pytest -q tests/test_cli_output.py
"""
import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd  # noqa: E402

QUICK = ["--radio", "30BF7B6", "--config", "77_433", "--runs", "2", "--bursts", "6"]
TWELVE = ("--pa-quintic", "--per-radio-iq-phase", "--iq-at-modulator", "--iq-before-pa", "--pa-gain77",
          "--pn-sample-rate", "--pn-far", "--leak-tail-cal", "--leak-phase", "--pa-mod-full", "--pa-mod-shaped",
          "--static-swing")
SHOWN = ("--radio", "--config", "--runs", "--bursts", "--seed", "--out", "--dry-run", "--list-radios",
         "--per-radio-nuisance", "--per-radio-pn", "--per-radio-transient", "--snr-drop-db", "--no-gain89-mod",
         "--rx-spur", "--channel", "--channel-per-burst", "--channel-fade", "--match-captures", "--help-advanced")
ADVANCED = TWELVE + ("--no-rx-spur",           # listed by --help-advanced only (--no-rx-spur since the ninth update)
                     "--leak-lattice", "--no-rx-dc", "--hw-frame", "--inburst-leak", "--leak-pn", "--hw-image",
                     "--hw-swing")
HIDDEN = ("--iq-after-pa", "--leak-after-pa", "--gain-step-mod", "--zero-gap", "--old-pn-level",
          "--leak-before-pa", "--fleet-pn", "--per-burst-pn", "--no-radio-folder", "--old-match-captures",
          "--no-match-captures")


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _run_main(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sd.main(argv)
    return buf.getvalue()


def _gen(radio, out, **kw):
    prof, var = _quiet(sd.profile_from_log, radio, "77_433")
    return sd.generate(prof, var, 1, 2, out, seed=0, verbose=False, **kw)


def _md5s(root):
    return {p: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.slow                    # a subprocess, a few seconds
def test_relative_out_is_working_folder(tmp_path):
    mine = G / "out" / "30BF7B6" / "77_433" / "profile.json"
    before = mine.stat().st_mtime_ns if mine.exists() else None
    r = subprocess.run([sys.executable, str(G / "synth_dataset.py"), *QUICK, "--out", "./out"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "out" / "30BF7B6" / "77_433" / "profile.json").is_file()
    assert (mine.stat().st_mtime_ns if mine.exists() else None) == before


def test_generate_relative_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = _gen("30BF7B6", "rel")
    assert root == tmp_path / "rel" / "30BF7B6" / "77_433" and (root / "profile.json").is_file()


@pytest.mark.slow                    # one run of 2 bursts written
def test_default_folder_has_no_radio_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run_main(["--radio", "30BF7B6", "--config", "77_433", "--runs", "1", "--bursts", "2"])
    (sweep,) = (tmp_path / "New_captures").iterdir()
    assert re.fullmatch(r"4QAM_30BF7B6syn_sweep_\d{8}_\d{6}_syn", sweep.name), sweep.name
    assert [p.name for p in sweep.iterdir()] == ["77_433"] and (sweep / "77_433" / "profile.json").is_file()


def test_two_radios_one_out(tmp_path):
    root = _gen("30BF7B6", tmp_path)
    before = _md5s(root)
    root2 = _gen("30BF779", tmp_path)
    assert root == tmp_path / "30BF7B6" / "77_433" and root2 == tmp_path / "30BF779" / "77_433"
    assert (root2 / "profile.json").is_file() and _md5s(root) == before


@pytest.mark.slow                    # two sets written; the stop itself stays in the fast set (cut-short set)
def test_same_radio_twice_stops(tmp_path):
    root = _gen("30BF7B6", tmp_path)
    before = _md5s(root)
    with pytest.raises(SystemExit) as e:
        _gen("30BF7B6", tmp_path)
    msg = str(e.value.code)
    assert "30BF7B6" in msg and "--out" in msg and str(root) in msg, msg
    assert _md5s(root) == before


def test_cut_short_set_stops(tmp_path):
    (tmp_path / "30BF7B6" / "77_433" / "run_001" / "valid").mkdir(parents=True)
    with pytest.raises(SystemExit):
        _gen("30BF7B6", tmp_path)
    assert not (tmp_path / "30BF7B6" / "77_433" / "profile.json").exists()


def test_profile_without_radio_stops(tmp_path):
    with pytest.raises(SystemExit, match="radio_folder=False"):        # checked before anything is drawn
        sd.generate({"config": "77_433"}, {}, 1, 2, tmp_path, seed=0, verbose=False)
    assert not any(tmp_path.iterdir())


def _four(root):
    """md5 of the transmitted and received IQ of run_001, profile.json and ground_truth.json."""
    v = root / "run_001" / "valid"
    return [hashlib.md5(p.read_bytes()).hexdigest() for p in
            (next(v.glob("4qam_srrc_syn_tx_*.sigmf-data")), next(v.glob("capture_*_combined.sigmf-data")),
             root / "profile.json", root / "ground_truth.json")]


@pytest.mark.slow                    # three sets written, one of them from the command line
def test_earlier_layout_restored(tmp_path):
    """Python's generate and the command line take the same default (the match set since 2026-12-09), so the three
    sets are of one chain."""
    new = _gen("30BF7B6", tmp_path / "new")
    old = _gen("30BF7B6", tmp_path / "old", radio_folder=False)
    _run_main(["--radio", "30BF7B6", "--config", "77_433", "--runs", "1", "--bursts", "2", "--no-radio-folder",
               "--out", str(tmp_path / "cli")])
    assert old == tmp_path / "old" / "77_433" and (tmp_path / "cli" / "77_433" / "profile.json").is_file()
    assert _four(old) == _four(new) == _four(tmp_path / "cli" / "77_433")


@pytest.mark.slow                    # two sets written; the fast set is at its 30 s line
def test_second_radio_stops(tmp_path):
    """The earlier layout (radio_folder=False): a second radio into one folder stops with the earlier advice."""
    root = _gen("30BF7B6", tmp_path, radio_folder=False)
    before = _md5s(root)
    with pytest.raises(SystemExit) as e:
        _gen("30BF779", tmp_path, radio_folder=False)
    msg = str(e.value.code)
    assert "30BF7B6" in msg and "30BF779" in msg and str(tmp_path / "30BF779") in msg and str(root) in msg, msg
    assert _md5s(root) == before


@pytest.mark.parametrize("radio_folder", [True, pytest.param(False, marks=pytest.mark.slow)])
def test_replay_existing_set(tmp_path, radio_folder):
    """write_data=False on a set in either layout; a set written before the ninth update takes radio_folder=False."""
    root = _gen("30BF7B6", tmp_path, radio_folder=radio_folder)
    truth = (root / "ground_truth.json").read_bytes()
    assert _gen("30BF7B6", tmp_path, write_data=False, radio_folder=radio_folder) == root
    assert (root / "ground_truth.json").read_bytes() == truth


def test_normal_run_summary(tmp_path):
    out = _run_main([*QUICK, "--out", str(tmp_path / "out")])
    lines = out.strip().splitlines()
    assert len(lines) <= 10, out
    assert "433.92 MHz" in out and "options: none" in out and "parameter" not in out, out
    assert re.search(r"run 2/2 +\(\d+\.\d MB\)", out), out
    assert lines[-1] == f"profile + ground truth -> {tmp_path / 'out' / '30BF7B6' / '77_433'}"


def test_match_captures_summary(tmp_path):
    out = _run_main(["--radio", "30BF7B6", "--config", "89_433", "--runs", "1", "--bursts", "2", "--match-captures",
                     "--out", str(tmp_path)])
    # the list of 2026-12-09: the transmitter-frame options joined, and the lattice sets the leak's level and angle in
    # place of --leak-tail-cal --leak-phase (before: "--pa-quintic --leak-tail-cal --leak-phase", --old-match-captures)
    assert ("--match-captures at 89_433: --pa-quintic --no-rx-dc --leak-lattice --hw-frame --inburst-leak --leak-pn "
            "--hw-image --hw-swing") in out, out
    assert "options: --match-captures" in out and ": 1 run of 2 bursts," in out, out


@pytest.mark.parametrize("n, count", [(6 * sd.BURST_SPACING, 6 * sd.BURST_SPACING),
                                      (sd.CHUNK_SAMPLES + 10, sd.CHUNK_SAMPLES)])
def test_sigmf_sample_count(tmp_path, n, count):
    """The receive annotation counts the samples in the file, at most one BB60 chunk (CHUNK_SAMPLES), as real files."""
    prof = {"config": "77_433", "fc_hz": 433.92e6, "radio": "30BF7B6"}
    stamp = datetime(2026, 12, 6, tzinfo=timezone.utc)
    sd.write_run(tmp_path, 1, np.zeros(sd.BURST_LEN, np.complex64), np.zeros(n, np.complex64), prof, stamp)
    meta = json.loads(next((tmp_path / "run_001" / "valid").glob("capture_*.sigmf-meta")).read_text())
    assert meta["annotations"][0]["core:sample_count"] == count


def test_dry_run_table():
    out = _run_main(["--radio", "30BF7B6", "--config", "77_433", "--dry-run"])
    assert "parameter" in out and "pn curve" in out and "nothing written" in out


def _help(flag):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit) as e:
        sd.main([flag])
    assert e.value.code in (0, None)
    return buf.getvalue()


def _has(text, opt):
    """opt has an entry of its own in the help (a line that starts with it), not just a mention in another's text."""
    return re.search(r"^  " + re.escape(opt) + r"(?![\w-])", text, re.M) is not None


def test_help_short_and_advanced():
    short, full = _help("-h"), _help("--help-advanced")
    assert len(short.splitlines()) <= 70, len(short.splitlines())       # 64 at 80 columns; 128 before
    assert not [o for o in ADVANCED if _has(short, o)]
    assert not [o for o in SHOWN if not _has(short, o)]
    assert not [o for o in ADVANCED + SHOWN if not _has(full, o)]
    assert not [o for o in HIDDEN if _has(short, o) or _has(full, o)]

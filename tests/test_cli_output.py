"""Where output goes, what a run prints and what -h shows (2026-12-06, eighth update).

Named inputs and expected outputs (QUICK = the README's quick start: 30BF7B6, 77_433, 2 runs of 6 bursts):
  1 a relative output path is taken from the working folder: QUICK from the command line with cwd = tmp and
    --out ./out writes tmp/out/77_433 and leaves the repository's out/ as it was; generate(out="rel") under a
    changed working folder writes <cwd>/rel/<config> and returns that path
  2 a second set into one output folder stops before writing: another radio (the message names the folder's radio,
    the new one and --out), the same radio again, and a folder holding only run_001; the first set's files keep their
    md5. generate(write_data=False) on an existing set still runs and writes the same ground_truth.json
  3 a normal run prints a short summary: at most 10 lines, the carrier, "options: none", "run 2/2" with the size to
    one decimal, the folder; the last line names it. With --match-captures at 89_433 the expansion line and
    "options: --match-captures" are printed. --dry-run prints the parameter table
  4 -h shows the basics, variation, optional blocks and --match-captures, not the twelve other closer-match options,
    in at most 70 lines; --help-advanced shows those twelve and everything -h shows; hidden options in neither
    python -m pytest -q github_generator/tests/test_cli_output.py
"""
import contextlib
import hashlib
import io
import re
import subprocess
import sys
from pathlib import Path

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
HIDDEN = ("--iq-after-pa", "--leak-after-pa", "--gain-step-mod", "--no-rx-spur", "--zero-gap", "--old-pn-level",
          "--leak-before-pa", "--fleet-pn", "--per-burst-pn")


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
    mine = G / "out" / "77_433" / "profile.json"
    before = mine.stat().st_mtime_ns if mine.exists() else None
    r = subprocess.run([sys.executable, str(G / "synth_dataset.py"), *QUICK, "--out", "./out"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "out" / "77_433" / "profile.json").is_file()
    assert (mine.stat().st_mtime_ns if mine.exists() else None) == before


def test_generate_relative_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = _gen("30BF7B6", "rel")
    assert root == tmp_path / "rel" / "77_433" and (root / "profile.json").is_file()


def test_second_radio_stops(tmp_path):
    root = _gen("30BF7B6", tmp_path)
    before = _md5s(root)
    with pytest.raises(SystemExit) as e:
        _gen("30BF779", tmp_path)
    msg = str(e.value.code)
    assert "30BF7B6" in msg and "30BF779" in msg and "--out" in msg and str(root) in msg, msg
    assert _md5s(root) == before


def test_same_radio_twice_stops(tmp_path):
    root = _gen("30BF7B6", tmp_path)
    before = _md5s(root)
    with pytest.raises(SystemExit):
        _gen("30BF7B6", tmp_path)
    assert _md5s(root) == before


def test_cut_short_set_stops(tmp_path):
    (tmp_path / "77_433" / "run_001" / "valid").mkdir(parents=True)
    with pytest.raises(SystemExit):
        _gen("30BF7B6", tmp_path)
    assert not (tmp_path / "77_433" / "profile.json").exists()


def test_replay_existing_set(tmp_path):
    root = _gen("30BF7B6", tmp_path)
    truth = (root / "ground_truth.json").read_bytes()
    _gen("30BF7B6", tmp_path, write_data=False)
    assert (root / "ground_truth.json").read_bytes() == truth


def test_normal_run_summary(tmp_path):
    out = _run_main([*QUICK, "--out", str(tmp_path / "out")])
    lines = out.strip().splitlines()
    assert len(lines) <= 10, out
    assert "433.92 MHz" in out and "options: none" in out and "parameter" not in out, out
    assert re.search(r"run 2/2 +\(\d+\.\d MB\)", out), out
    assert lines[-1] == f"profile + ground truth -> {tmp_path / 'out' / '77_433'}"


def test_match_captures_summary(tmp_path):
    out = _run_main(["--radio", "30BF7B6", "--config", "89_433", "--runs", "1", "--bursts", "2", "--match-captures",
                     "--out", str(tmp_path)])
    assert "--match-captures at 89_433: --pa-quintic --leak-tail-cal --leak-phase" in out, out
    assert "options: --match-captures" in out, out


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
    assert not [o for o in TWELVE if _has(short, o)]
    assert not [o for o in SHOWN if not _has(short, o)]
    assert not [o for o in TWELVE + SHOWN if not _has(full, o)]
    assert not [o for o in HIDDEN if _has(short, o) or _has(full, o)]

"""A new user's first commands (2026-12-06, seventh update, from a review of the public repository at 5ff2e6a).

Named inputs and expected outputs (QUICK = the README's quick start: 30BF7B6, 77_433, 2 runs of 6 bursts):
  1 QUICK with --out in tmp: the last printed line names <out>/30BF7B6/77_433 (since the ninth update), the folder
    that holds profile.json and ground_truth.json
  2 no arguments: the usage, "nothing written" and the quick-start command; exit code 2; nothing written, either from
    the command line (subprocess) or by main([])
  3 --radio MYRADIO --config 77_433, and --radio 30BF7B6 --config 77_434 (and g77_434): each stops with its own message
    ("no radio", "no config"), naming the bad value and a valid one; --config g77_433 is accepted as before
  4 --list-radios: 24 lines, a serial and its six configs each; no profile is built; the same with other options given
  5 -h: help text on --radio, --runs, --bursts, --seed and --out; the --seed text says one seed gives every radio the
    same carrier phase, sampling offset and SNR, and with --no-match-captures also the leak angle and IQ imbalance. Two
    radios (30BF7B6, 30BF779), 77_433, seed 0, one run: on the plain chain (match_captures=False) the seven
    ground-truth fields of the phases, sampling offset, IQ imbalance and SNR equal; in the default (2026-12-09) the
    carrier phase, sampling offset and SNR equal and the leak angle not; isi_shift_khz differs in both
  6 the README's "Output layout" Python block, run as written in a folder that holds QUICK's out/: bursts of shape
    (6, BURST_LEN), and the print names 30BF7B6 77_433
    python -m pytest -q tests/test_new_user.py
"""
import contextlib
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
import synth_dataset as sd  # noqa: E402

QUICK = ["--radio", "30BF7B6", "--config", "77_433", "--runs", "2", "--bursts", "6"]
CONFIGS = {"77_433", "77_915", "77_2400", "89_433", "89_915", "89_2400"}


def _run_main(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sd.main(argv)
    return buf.getvalue()


def test_last_line_names_profile_folder(tmp_path):
    out = _run_main([*QUICK, "--out", str(tmp_path / "out")])
    root = Path(out.strip().splitlines()[-1].split("->", 1)[1].strip())
    assert root == tmp_path / "out" / "30BF7B6" / "77_433"
    assert (root / "profile.json").is_file() and (root / "ground_truth.json").is_file()


def test_bare_main_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    err = io.StringIO()
    with contextlib.redirect_stderr(err), pytest.raises(SystemExit) as e:
        _run_main([])
    assert e.value.code == 2
    assert "nothing written" in err.getvalue() and "--runs 2 --bursts 6 --out ./out" in err.getvalue()
    assert not any(tmp_path.iterdir())


@pytest.mark.slow                    # a subprocess, a few seconds
def test_bare_command_writes_nothing(tmp_path):
    nc = G / "New_captures"
    before = sorted(nc.iterdir()) if nc.is_dir() else None
    r = subprocess.run([sys.executable, str(G / "synth_dataset.py")], cwd=tmp_path, capture_output=True, text=True,
                       timeout=60, check=False)
    msg = r.stdout + r.stderr
    assert r.returncode == 2, msg[-2000:]
    assert "usage:" in msg and "nothing written" in msg and "--runs 2 --bursts 6 --out ./out" in msg
    assert (sorted(nc.iterdir()) if nc.is_dir() else None) == before
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("radio, config, start, bad, good", [
    ("MYRADIO", "77_433", "no radio", "MYRADIO", "30BF7B6"),
    ("30BF7B6", "77_434", "no config", "77_434", "89_2400"),
    ("30BF7B6", "g77_434", "no config", "77_434", "89_2400")])
def test_wrong_name_message(radio, config, start, bad, good):
    with pytest.raises(SystemExit) as e:
        _run_main(["--radio", radio, "--config", config, "--dry-run"])
    msg = str(e.value.code)
    assert msg.startswith(start) and bad in msg and good in msg, msg


def test_g_prefix_accepted():
    assert "nothing written" in _run_main(["--radio", "30BF7B6", "--config", "g77_433", "--dry-run"])


@pytest.mark.parametrize("extra", [[], ["--radio", "MYRADIO", "--runs", "3", "--pa-quintic"]])
def test_list_radios(extra):
    out = _run_main(["--list-radios", *extra])
    lines = out.strip().splitlines()
    assert len(lines) == 24, out
    for line in lines:
        serial, *cfgs = line.split()
        assert re.fullmatch(r"30[0-9A-F]{5}", serial) and set(cfgs) == CONFIGS, line
    assert "CFO" not in out                      # profile_from_log's first print: no profile was built


def _one_seed(**kw):
    drawn = []
    for radio in ("30BF7B6", "30BF779"):
        with contextlib.redirect_stdout(io.StringIO()):
            prof, var = sd.profile_from_log(radio, "77_433", **kw)
            drawn.append(sd.synth_run(prof, var, np.random.default_rng(0), {}, 1)[2])
    return drawn


def test_one_seed_two_radios_plain():
    same = ("cp0_samp", "phi0_rad", "leak_phase_rad", "dc_phase_rad", "iq_amp_db", "iq_phase_deg", "snr_db")
    drawn = _one_seed(match_captures=False)
    assert all(drawn[0][k] == drawn[1][k] for k in same), {k: (drawn[0][k], drawn[1][k]) for k in same}
    assert drawn[0]["isi_shift_khz"] != drawn[1]["isi_shift_khz"]


def test_one_seed_two_radios():
    """The default (the match set, 2026-12-09): the leak's angle is the radio's own, the rest as on the plain chain."""
    same = ("cp0_samp", "phi0_rad", "snr_db")
    drawn = _one_seed()
    assert all(drawn[0][k] == drawn[1][k] for k in same), {k: (drawn[0][k], drawn[1][k]) for k in same}
    assert drawn[0]["leak_phase_rad"] != drawn[1]["leak_phase_rad"]
    assert drawn[0]["isi_shift_khz"] != drawn[1]["isi_shift_khz"]


def test_help_basics():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        sd.main(["-h"])
    h = " ".join(buf.getvalue().split())
    basics = h.index("basics:")
    for opt in ("--radio RADIO", "--runs RUNS", "--bursts BURSTS", "--seed SEED", "--out OUT"):
        i = h.index(opt + " ", basics) + len(opt) + 1
        assert not h[i:].startswith("--"), f"{opt} has no help text"
    assert "same carrier phase, sampling offset and SNR" in h and "also the leak angle and IQ imbalance" in h
    assert "its own seed" in h


def _readme_block():
    t = (G / "README.md").read_text(encoding="utf-8")
    sec = t.split("### Output layout", 1)[1].split("\n## ", 1)[0]
    m = re.search(r"```python\n(.*?)```", sec, re.S)
    assert m, "no Python block under Output layout"
    return m.group(1)


def test_readme_snippet(tmp_path, monkeypatch):
    _run_main([*QUICK, "--out", str(tmp_path / "out")])
    monkeypatch.chdir(tmp_path)
    buf, ns = io.StringIO(), {}
    with contextlib.redirect_stdout(buf):
        exec(compile(_readme_block(), "README.md", "exec"), ns)  # noqa: S102 - the README's own text
    assert ns["bursts"].shape == (6, sd.BURST_LEN)
    assert "30BF7B6 77_433" in buf.getvalue(), buf.getvalue()

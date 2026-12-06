"""reproduce_classifier_table.py: scoring in closed form, the md5 check, the comparison line, and the smoke run.

Run with pytest, or as a script (python test_reproduce_classifier_table.py) where pytest is not installed.
- run_scores: reference embeddings e_k (unit basis vectors) for radios 0-2. A test run of radio 0 whose bursts are
  e_0 scores [1, 0, 0]; a run of radio 1 whose bursts are e_2 scores [0, 0, 1]. Expected exactly up to float32
  rounding (atol 1e-6).
- picks: radios A, B, C; group A, B. A run of A scored [0.1, 0.2, 0.9] is picked C 24-way and B 12-way; a run of C
  is not among the 12-way runs.
- check_md5: a listing that matches passes; one changed byte stops with SystemExit.
- compare: the same table and picks give "equal" and "0 of 2"; one changed pick gives "1 of 2".
- --smoke: the table header plus 5 rows x 3 lines, in seconds.
- examples/labelled_bursts.py --tiny: its files load with load_radio, and the raw-IQ and residual inputs embed to
  (8, 128) per radio.
Mutation shown in the report: picks() taking argmax over all columns fails test_picks_restriction.
"""
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    import torch
except ModuleNotFoundError:             # the generator itself needs only numpy and scipy
    if __name__ == "__main__":
        raise SystemExit("torch is not installed: pip install -r requirements.txt")
    import pytest
    pytest.skip("torch is not installed", allow_module_level=True)

sys.path.insert(0,str(Path(__file__).resolve().parent))
import reproduce_classifier_table as R  # noqa: E402


def test_run_scores_closed_form() -> None:
    eye = torch.eye(4)[:3]
    e_ref, y_ref = eye.repeat_interleave(2, 0), np.repeat(np.arange(3), 2)     # two bursts per radio
    e = torch.stack([eye[0], eye[0], eye[2], eye[2]])
    y, run = np.array([0, 0, 1, 1]), np.array([91, 91, 91, 91])
    true, sc = R.run_scores(e_ref, y_ref, e, y, run, 3)
    np.testing.assert_array_equal(true, [0, 1])
    # cosine of a unit basis vector with the basis centroids: 1 on its own, 0 elsewhere
    np.testing.assert_allclose(sc, [[1, 0, 0], [0, 0, 1]], rtol=0, atol=1e-6)


def test_picks_restriction() -> None:
    radios = ["A", "B", "C"]
    true, sc = np.array([0, 2]), np.array([[0.1, 0.2, 0.9], [0.0, 0.0, 1.0]])
    t24, p24 = R.picks(true, sc, radios, None)
    assert list(t24) == ["A", "C"] and list(p24) == ["C", "C"]
    t12, p12 = R.picks(true, sc, radios, ["A", "B"])
    assert list(t12) == ["A"] and list(p12) == ["B"]


def test_md5() -> None:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "f.bin").write_bytes(b"abc")
        (d / "list.txt").write_text(f"{hashlib.md5(b'abc').hexdigest()}  f.bin\n")
        R.check_md5(d, d / "list.txt")
        (d / "f.bin").write_bytes(b"abd")
        try:
            R.check_md5(d, d / "list.txt")
        except SystemExit as e:
            assert "md5 check failed" in str(e)
        else:
            raise AssertionError("a changed file passed the md5 check")


def test_compare() -> None:
    lines, rows = ["head", "a | 1"], ["h", "x,1", "y,2"]
    with tempfile.TemporaryDirectory() as d:
        t, p = Path(d) / "t.txt", Path(d) / "p.csv"
        t.write_text("\n".join(["title"] + lines) + "\n")
        p.write_text("\n".join(rows) + "\n")
        assert R.compare(lines, rows, t, p) == "table equal to expected_table.txt; 0 of 2 run picks differ from expected_picks.csv"
        assert R.compare(lines, ["h", "x,1", "y,3"], t, p).endswith("; 1 of 2 run picks differ from expected_picks.csv")


def test_smoke() -> None:
    with tempfile.TemporaryDirectory() as d:
        lines = R.main(["--smoke", "--out", d])
    assert len(lines) == 1 + 5 * 3 and lines[0] == R.TABLE_HEAD
    assert sum(line.split(" | ")[2] == "mean" for line in lines[1:]) == 5


def test_example_set_feeds_the_encoder() -> None:
    """examples/labelled_bursts.py --tiny: load_radio reads each radio's files, and both network inputs embed to
    (8, 128) per radio (8 bursts each)."""
    import contextlib
    import io
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import labelled_bursts
    with tempfile.TemporaryDirectory() as d:
        with contextlib.redirect_stdout(io.StringIO()):
            labelled_bursts.main(["--tiny", "--out", str(Path(d) / "set")])
        for r in json.loads((Path(d) / "set" / "set.json").read_text())["radios"]:
            b = R.load_radio(Path(d) / "set", r)
            for kind, model in (("raw IQ", R.Encoder(embed_dim=128)),
                                ("residual", R.Encoder(embed_dim=128, in_ch=2, align=False))):
                assert R.embed(model, R.net_input(kind, b["x"], b["tx"][b["txidx"]])).shape == (8, 128), (r, kind)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("passed", name)

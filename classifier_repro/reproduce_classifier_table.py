"""Radio identification by networks trained on real, synthetic, and real + synthetic bursts (89_433), on a CPU.

    python reproduce_classifier_table.py --assets DIR [--out DIR] [--threads N]
    python reproduce_classifier_table.py --smoke

DIR holds the release assets: checkpoints/<net>_seed<s>.pt (ten networks) and eval_bursts/89_433/<radio>_{x,run,tx,
txrun}.npy (real captures of 24 radios: reference runs 21-30 and test runs 91-100 of the July session, 50 bursts per
run, 6500 complex64 samples per burst at 5 MS/s; tx: the transmitted burst of each run). Every file is checked
against assets_md5.txt.

For each network, the bursts of the reference and test runs are embedded (fp32, one radio at a time); each radio's
centroid is the normalised mean embedding of its reference bursts; each test run is assigned to the centroid with the
largest cosine to its normalised summed embedding. Per-run accuracy, 24-way (all radios) and 12-way (group A: rows
and columns restricted). Writes table.txt and picks.csv to --out and compares them with expected_table.txt and
expected_picks.csv. model.py and features.py are unchanged copies of the training code.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features  # noqa: E402
from model import Encoder  # noqa: E402

CFG = "89_433"
GROUP_A = ["30BF779", "30BF795", "30BF796", "30BF7C1", "30EAE54", "30EAE76",
           "30ECB71", "30ECB80", "30ECB81", "30ECB8A", "30ECBBC", "30ECBC5"]
REF_RUNS, TEST_RUNS = list(range(21, 31)), list(range(91, 101))
# (table row, input, checkpoint stem); seeds 0 and 1 each
NETS = [("real only", "raw IQ", "real_rawiq"),
        ("real only", "residual", "real_residual"),
        ("synthetic only", "raw IQ", "synthetic_rawiq"),
        ("synthetic only", "residual", "synthetic_residual"),
        ("real + synthetic", "raw IQ", "real_plus_synthetic_rawiq")]
TABLE_HEAD = "trained on | input | seed | test runs 91-100, 12-way | test runs 91-100, 24-way"


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_md5(assets: Path, listing: Path) -> None:
    """Every file named in listing ('md5  relative/path' lines) must exist under assets with that md5."""
    bad = []
    for line in listing.read_text().splitlines():
        if line.strip():
            want, rel = line.split(maxsplit=1)
            p = assets / rel.lstrip("*")
            if not p.exists() or md5(p) != want:
                bad.append(rel)
    if bad:
        raise SystemExit(f"md5 check failed for {len(bad)} file(s), e.g. {bad[:3]}")


def load_radio(root: Path, r: str) -> dict:
    """One radio's bursts: x (N, L) complex64, run (N,), tx (runs, L): each run's transmitted burst, scaled to unit
    rms over the data portion (samples 500-5500) as in training, and txidx (N,): each burst's row of tx."""
    x, run = np.load(root / f"{r}_x.npy"), np.load(root / f"{r}_run.npy").astype(np.int64)
    tx, txrun = torch.from_numpy(np.load(root / f"{r}_tx.npy")), np.load(root / f"{r}_txrun.npy").astype(np.int64)
    tx = tx / tx[:, 500:5500].abs().pow(2).mean(1, keepdim=True).sqrt()
    row = {int(v): i for i, v in enumerate(txrun)}
    return dict(x=torch.from_numpy(x), run=run, tx=tx, txidx=np.array([row[int(v)] for v in run]))


def net_input(kind: str, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """raw IQ: the bursts as received; residual: features.residual (CFO removed, minus the fitted transmitted burst)."""
    return x if kind == "raw IQ" else features.residual(x, t)


@torch.no_grad()
def embed(model: torch.nn.Module, x: torch.Tensor, bs: int = 1024) -> torch.Tensor:
    """(N, L) inputs -> (N, D) float32 embeddings, model in eval mode; batches of at most 1024 as in training."""
    model.eval()
    return torch.cat([model(x[i:i + bs]).float() for i in range(0, len(x), bs)])


def run_scores(e_ref: torch.Tensor, y_ref: np.ndarray, e: torch.Tensor, y: np.ndarray, run: np.ndarray,
               n: int) -> tuple:
    """Centroids: normalised mean embedding per radio (n radios, from e_ref). Runs: normalised sum of their bursts'
    embeddings. Returns (true radio per run (R,), cosine scores (R, n)), runs in (radio, run) order."""
    c = torch.nn.functional.normalize(torch.stack([e_ref[torch.as_tensor(y_ref == k)].mean(0) for k in range(n)]), dim=-1)
    keys = y.astype(np.int64) * 100_000 + run
    uk, inv = np.unique(keys, return_inverse=True)
    r = torch.zeros(len(uk), e.shape[1]).index_add_(0, torch.as_tensor(inv), e)
    return uk // 100_000, (torch.nn.functional.normalize(r, dim=-1) @ c.T).numpy()


def picks(true: np.ndarray, sc: np.ndarray, radios: list[str], group: list[str] | None) -> tuple:
    """Picked radio per run, all radios (group None) or only the runs and columns of the group's radios that are
    present. Returns (true names, picked names)."""
    cols = list(range(len(radios))) if group is None else [radios.index(r) for r in group if r in radios]
    keep = np.isin(true, cols)
    return (np.array([radios[i] for i in true[keep]]),
            np.array([radios[cols[j]] for j in sc[keep][:, cols].argmax(1)]))


def evaluate(ckpt_dir: Path, data: list[dict], radios: list[str], log=print) -> tuple:
    """Table lines and pick rows for every network. data: one dict per radio (load_radio)."""
    lines, rows = [TABLE_HEAD], ["trained_on,input,seed,way,run,true,picked"]
    for row, kind, stem in NETS:
        accs = []
        for s in (0, 1):
            t0 = time.time()
            model = Encoder(embed_dim=128) if kind == "raw IQ" else Encoder(embed_dim=128, in_ch=2, align=False)
            sd = torch.load(ckpt_dir / f"{stem}_seed{s}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(sd)
            e_ref, e_test, y_ref, y_test, run_test = [], [], [], [], []
            for k, d in enumerate(data):            # one radio at a time: only the embeddings are kept
                for runs, e_out, y_out in ((REF_RUNS, e_ref, y_ref), (TEST_RUNS, e_test, y_test)):
                    m = np.isin(d["run"], runs)
                    mt = torch.as_tensor(m)
                    e_out.append(embed(model, net_input(kind, d["x"][mt], d["tx"][d["txidx"][m]])))
                    y_out.append(np.full(int(m.sum()), k))
                    if runs is TEST_RUNS:
                        run_test.append(d["run"][m])
            true, sc = run_scores(torch.cat(e_ref), np.concatenate(y_ref), torch.cat(e_test), np.concatenate(y_test),
                                  np.concatenate(run_test), len(radios))
            runs_sorted = np.unique(np.concatenate(y_test).astype(np.int64) * 100_000 + np.concatenate(run_test)) % 100_000
            a = []
            for way, group in ((12, GROUP_A), (24, None)):
                tn, pn = picks(true, sc, radios, group)
                rn = runs_sorted[np.isin(true, list(range(len(radios))) if group is None
                                         else [radios.index(r) for r in group if r in radios])]
                a.append(float((tn == pn).mean()))
                rows.extend(f"{row},{kind},{s},{way},{q},{u},{v}" for q, u, v in zip(rn, tn, pn))
            accs.append(a)
            lines.append(f"{row} | {kind} | {s} | {a[0]:.4f} | {a[1]:.4f}")
            log(f"{stem}_seed{s}: {time.time() - t0:.0f} s")
        m = np.mean(accs, 0)
        lines.append(f"{row} | {kind} | mean | {m[0]:.4f} | {m[1]:.4f}")
    return lines, rows


def compare(lines: list[str], rows: list[str], exp_table: Path, exp_picks: Path) -> str:
    """One line: the table equal to the expected one or not, and how many run picks differ from the expected picks."""
    if not exp_table.exists() or not exp_picks.exists():
        return "no expected_table.txt / expected_picks.csv to compare with"
    t_ok = exp_table.read_text().splitlines()[1:] == lines            # its first line is the header
    want = exp_picks.read_text().splitlines()
    if len(want) != len(rows):
        return f"table {'equal to' if t_ok else 'DIFFERENT from'} expected_table.txt; picks file has a different length"
    n = sum(u != v for u, v in zip(want[1:], rows[1:]))
    return (f"table {'equal to' if t_ok else 'DIFFERENT from'} expected_table.txt; "
            f"{n} of {len(rows) - 1} run picks differ from expected_picks.csv")


def peak_memory_gb() -> float | None:
    """Peak resident memory (Windows: peak working set) of this process in GB, or None."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE        # the pseudo-handle, not truncated to int
        psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        c = Counters()
        c.cb = ctypes.sizeof(Counters)
        ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2 ** 30 if ok else None
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss                  # bytes on macOS, KB on Linux
    return r / 2 ** 30 if sys.platform == "darwin" else r / 2 ** 20


def smoke(out: Path) -> list[str]:
    """Made-up bursts (3 radios, 2 reference and 2 test runs of 2 bursts each) and untrained networks: the whole
    pipeline in seconds. The numbers mean nothing."""
    torch.manual_seed(0)
    g = np.random.default_rng(0)
    ckpt, radios = out / "smoke_checkpoints", ["30BF779", "30BF795", "30ECB84"]
    ckpt.mkdir(parents=True, exist_ok=True)
    for _, kind, stem in NETS:
        for s in (0, 1):
            m = Encoder(embed_dim=128) if kind == "raw IQ" else Encoder(embed_dim=128, in_ch=2, align=False)
            torch.save(m.state_dict(), ckpt / f"{stem}_seed{s}.pt")
    run = np.repeat([21, 22, 91, 92], 2)
    data = []
    for _ in radios:
        x = torch.from_numpy((g.standard_normal((len(run), 6500)) + 1j * g.standard_normal((len(run), 6500)))
                             .astype(np.complex64))
        data.append(dict(x=x, run=run, tx=x[::2].clone(), txidx=np.repeat(np.arange(4), 2)))
    lines, _ = evaluate(ckpt, data, radios, log=lambda *_: None)
    return lines


def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--assets", type=Path, help="folder with checkpoints/ and eval_bursts/")
    ap.add_argument("--out", type=Path, default=Path("."), help="folder for table.txt and picks.csv")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    ap.add_argument("--smoke", action="store_true", help="made-up data, untrained networks: the pipeline in seconds")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        lines = smoke(a.out)
        print("\n".join(lines))
        return lines
    if a.assets is None:
        ap.error("--assets is required (or --smoke)")
    t0 = time.time()
    check_md5(a.assets, HERE / "assets_md5.txt")
    root = a.assets / "eval_bursts" / CFG
    radios = sorted(p.name[:-6] for p in root.glob("*_x.npy"))
    if len(radios) != 24 or not set(GROUP_A) <= set(radios):
        raise SystemExit(f"{root}: expected the 24 radios with group A among them, found {len(radios)}")
    data = [load_radio(root, r) for r in radios]
    lines, rows = evaluate(a.assets / "checkpoints", data, radios)
    head = (f"89_433: real July test runs 91-100 of 24 radios (12-way: group A), reference runs 21-30; per-run accuracy;"
            f" CPU fp32, torch {torch.__version__}, numpy {np.__version__}")
    (a.out / "table.txt").write_text("\n".join([head] + lines) + "\n", encoding="utf-8", newline="\n")
    (a.out / "picks.csv").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print("\n".join([head] + lines))
    print(compare(lines, rows, HERE / "expected_table.txt", HERE / "expected_picks.csv"))
    mem = peak_memory_gb()
    print(f"run time {time.time() - t0:.0f} s" + (f", peak memory {mem:.1f} GB" if mem is not None else ""))
    return lines


if __name__ == "__main__":
    main()

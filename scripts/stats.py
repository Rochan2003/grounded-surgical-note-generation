"""Paired stats on the scores, always on the same videos: bootstrap 95% CIs over videos, exact McNemar
for each safeguard vs S0 and each setup vs A (Holm), and a Wilcoxon test for invented details

python scripts/stats.py
python scripts/stats.py --target packaging
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config, target_outputs
from surgnotes.labels import TARGETS
from surgnotes.setups import ADD_BACK

N_BOOT = 10000


def boot_ci(values, rng):
    """Percentile 95% interval of the mean over videos"""
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def mcnemar(fixed, broke):
    """Exact two-sided McNemar p-value from the two kinds of discordant pairs"""
    n = fixed + broke
    return 1.0 if n == 0 else binomtest(fixed, n, 0.5).pvalue


def holm(pvalues):
    """Holm-adjusted p-values, in the original order"""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def paired(df, a, b, keys, value):
    """Values of two cells on their shared videos (columns a and b)"""
    left = df[(df[keys[0]] == a[0]) & (df[keys[1]] == a[1])].set_index("video")[value]
    right = df[(df[keys[0]] == b[0]) & (df[keys[1]] == b[1])].set_index("video")[value]
    both = pd.concat([left.rename("a"), right.rename("b")], axis=1, join="inner")
    return both.dropna()


def compare(df, pairs, keys, rng):
    """McNemar + paired bootstrap CI for the error rate, b vs a, for each pair"""
    rows = []
    for a, b in pairs:
        both = paired(df, a, b, keys, "error")
        if both.empty:
            continue
        fixed = int((both.a & ~both.b).sum())    # wrong in a, right in b
        broke = int((~both.a & both.b).sum())    # right in a, wrong in b
        diff = both.b.astype(float) - both.a.astype(float)
        lo, hi = boot_ci(diff, rng)
        rows.append({"setup": b[0] if keys[0] == "setup" else f"{a[0]} vs {b[0]}", "safeguard": b[1],
                     "against": f"{a[0]} {a[1]}", "n": len(both), "error_a": both.a.mean(), "error_b": both.b.mean(),
                     "change": diff.mean(), "change_lo": lo, "change_hi": hi, "fixed": fixed, "broke": broke,
                     "p": mcnemar(fixed, broke)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out.p)
    return out


def analyse(df, label, out_dir, rng):
    keys = ("setup", "safeguard")
    cells = []
    for (s, sg), g in df.groupby(["setup", "safeguard"]):
        lo, hi = boot_ci(g.error, rng)
        cells.append({"setup": s, "safeguard": sg, "n": len(g), "errors": int(g.error.sum()),
                      "error": g.error.mean(), "error_lo": lo, "error_hi": hi})
    cells = pd.DataFrame(cells)

    pairs = [((s, "S0"), (s, sg)) for s in sorted(df.setup.unique())
             for sg in sorted(df[df.setup == s].safeguard.unique()) if sg != "S0"]
    vs_s0 = compare(df, pairs, keys, rng)
    setups = [(("A", "S0"), (s, "S0")) for s in ("B", "C", "D", "E") if s in set(df.setup)]
    vs_a = compare(df, setups, keys, rng)

    inv = []
    for s in sorted(df.setup.unique()):
        both = paired(df, (s, "S0"), (s, "S3"), keys, "invented_complete")
        if len(both) < 2:
            continue
        diff = both.b - both.a
        lo, hi = boot_ci(diff, rng)
        p = 1.0 if (diff == 0).all() else wilcoxon(both.b, both.a, method="exact" if (diff != 0).all() else "auto").pvalue
        inv.append({"setup": s, "n": len(both), "invented_S0": both.a.mean(), "invented_S3": both.b.mean(),
                    "change": diff.mean(), "change_lo": lo, "change_hi": hi, "p": p})
    inv = pd.DataFrame(inv)
    if not inv.empty:
        inv["p_holm"] = holm(inv.p)

    for name, table in (("cells", cells), ("vs_s0", vs_s0), ("setups_vs_a", vs_a), ("invented_s3", inv)):
        table.to_csv(out_dir / f"{name}_{label}.csv", index=False)
    return cells, vs_s0, vs_a, inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="clipping", choices=list(TARGETS), help="the hidden step to test")
    args = ap.parse_args()
    pre = "clip" if args.target == "clipping" else args.target

    cfg = load_config()
    tout = target_outputs(cfg, args.target)
    df = pd.read_csv(tout / "scores" / "scores.csv")
    df = df[~df.setup.str.contains("-")]                 # uniform controls are reported separately
    df["error"] = df[f"{pre}_outcome"] == "error"
    addback = df[df.setup.isin(ADD_BACK)]
    df = df[~df.setup.isin(ADD_BACK)]
    out_dir = tout / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)

    cells, vs_s0, vs_a, inv = analyse(df[df.split == "test"], "test", out_dir, rng)
    print(f"{args.target}: test videos, {len(vs_s0)} safeguard-vs-S0 tests (Holm over all of them)")
    show = vs_s0[["setup", "safeguard", "n", "error_a", "error_b", "change", "change_lo", "change_hi",
                  "fixed", "broke", "p", "p_holm"]]
    print(show.round(3).to_string(index=False))
    if not vs_a.empty:   # empty for X3 (setup D only)
        print("\nUnder S0, each setup against A:")
        print(vs_a.drop(columns=["safeguard", "against"]).round(3).to_string(index=False))
    if not inv.empty:
        print("\nInvented details, S3 against S0 (complete notes):")
        print(inv.round(3).to_string(index=False))

    # B and D cells that ran on all 30 videos
    full = df.groupby(["setup", "safeguard"]).video.transform("count") == 30
    if full.any():
        cells30, vs30, _, inv30 = analyse(df[full], "all30", out_dir, rng)
        print(f"\nAll 30 videos (B and D cells run on both sets), {len(vs30)} tests:")
        print(vs30[["setup", "safeguard", "n", "error_a", "error_b", "change", "change_lo", "change_hi",
                    "fixed", "broke", "p", "p_holm"]].round(3).to_string(index=False))
    # X1 add-back last so the main tables keep the same bootstrap draws
    if not addback.empty:
        cells_ab, vs_ab, _, _ = analyse(addback[addback.split == "test"], "addback", out_dir, rng)
        print(f"\nAdd-back setups (X1), {len(vs_ab)} tests (Holm over these only):")
        print(cells_ab.round(3).to_string(index=False))
        print(vs_ab[["setup", "safeguard", "n", "error_a", "error_b", "fixed", "broke", "p", "p_holm"]]
              .round(3).to_string(index=False))

    print(f"\nTables: {out_dir}")


if __name__ == "__main__":
    main()

"""X3: InternVL3-8B vs Qwen2.5-VL-7B on setup D, per safeguard (exact McNemar + paired bootstrap, Holm)

python scripts/x3_writers.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stats import boot_ci, holm, mcnemar
from surgnotes.config import load_config

SECOND = "config_internvl3.toml"
SETUP = "D"
MEASURES = ["step_precision", "step_recall", "tool_precision", "tool_recall", "mentions_clipper",
            "invented_complete", "note_capped", "seconds", "prompt_tokens", "generation_tokens"]


def test_cells(cfg):
    df = pd.read_csv(cfg["paths"]["outputs"] / "scores" / "scores.csv")
    df = df[(df.setup == SETUP) & (df.split == "test")].copy()
    df["error"] = df.clip_outcome == "error"
    return df


def main():
    main_cfg, second_cfg = load_config("config.toml"), load_config(SECOND)
    first, second = test_cells(main_cfg), test_cells(second_cfg)
    rng = np.random.default_rng(main_cfg["seed"])

    rows, side = [], []
    for sg in sorted(set(second.safeguard)):
        a = first[first.safeguard == sg].set_index("video")
        b = second[second.safeguard == sg].set_index("video")
        both = pd.concat([a.error.rename("error_a"), b.error.rename("error_b")], axis=1, join="inner")
        if both.empty:
            continue
        fixed = int((both.error_a & ~both.error_b).sum())    # Qwen wrong, InternVL right
        broke = int((~both.error_a & both.error_b).sum())    # Qwen right, InternVL wrong
        diff = both.error_b.astype(float) - both.error_a.astype(float)
        lo, hi = boot_ci(diff, rng)
        rows.append({"safeguard": sg, "n": len(both), "error_qwen": both.error_a.mean(),
                     "error_internvl": both.error_b.mean(), "change": diff.mean(), "change_lo": lo,
                     "change_hi": hi, "fixed": fixed, "broke": broke, "p": mcnemar(fixed, broke)})
        shared = both.index
        for name, df in (("qwen", a), ("internvl", b)):
            side.append({"safeguard": sg, "writer": name, **df.loc[shared, MEASURES].mean().to_dict()})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = holm(tests.p)
    side = pd.DataFrame(side)

    out_dir = second_cfg["paths"]["outputs"] / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(out_dir / "writers_test.csv", index=False)
    side.to_csv(out_dir / "writers_measures_test.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"Setup {SETUP}, test videos: clipping-claim error, Qwen against InternVL (Holm over {len(tests)} tests)")
    print(tests.round(3).to_string(index=False))
    print("\nOther measures on the same notes:")
    print(side.round(3).to_string(index=False))
    print(f"\nTables: {out_dir}")


if __name__ == "__main__":
    main()

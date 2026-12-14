"""X8: the layer-0 frame probe (vision encoder output) as an "is clipping visible?" check on the S0 notes.
The cutoff is picked on videos 1-40 only

python scripts/encoder_check.py cutoff     # pick the cutoff on videos 1-40
python scripts/encoder_check.py check      # check the S0 notes
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_probe import TRAIN_VIDEOS, features, fit, load_states  # noqa: E402
from stats import holm, mcnemar  # noqa: E402
from surgnotes.config import load_config, target_outputs  # noqa: E402
from surgnotes.labels import video_name  # noqa: E402
from surgnotes.scoring import OUTCOME  # noqa: E402

LAYER = 0
SETUPS = ["A", "B", "C", "D", "E"]
ADD_BACK = ["B25", "B50", "B75"]
FRAMES_OF = {"A": "A", "C": "A", "E": "A", "B": "B", "D": "B", "B25": "B25", "B50": "B50", "B75": "B75",
             "A-uniform": "A-uniform", "C-uniform": "A-uniform"}


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def probe_c(cfg):
    return json.loads((cfg["paths"]["outputs"] / "probe" / "picked.json").read_text())["frame_layer0"]["C"]


def held_out_scores(train, C):
    """Leave-one-video-out top frame scores for the training videos (full and cut)"""
    rows = []
    for v in TRAIN_VIDEOS:
        X, y, _ = features(train, "frame", LAYER, [("A", u) for u in TRAIN_VIDEOS if u != v])
        model = fit(X, y, C)
        for s in ("A", "B"):
            p = model.predict_proba(train[(s, v)]["frames"][LAYER].astype(np.float32))[:, 1]
            rows.append({"video": video_name(v), "setup": s, "clipping_shown": s == "A", "top": p.max(),
                         "frames_over_half": int((p > 0.5).sum())})
    return pd.DataFrame(rows)


def pick_cutoff(top, shown):
    """Cutoff with the best balanced accuracy (ties go to the middle)"""
    z, shown = logit(top), np.asarray(shown, bool)
    u = np.unique(z)
    cuts = np.r_[u[0] - 1, (u[:-1] + u[1:]) / 2, u[-1] + 1]
    acc = np.array([((z[shown] > c).mean() + (z[~shown] <= c).mean()) / 2 for c in cuts])
    tied = cuts[np.isclose(acc, acc.max())]
    return float(tied[np.argmin(np.abs(tied - np.median(tied)))]), float(acc.max())


def cutoff_step(cfg, out_dir):
    C = probe_c(cfg)
    train = load_states(cfg, ["A", "B"], TRAIN_VIDEOS)
    held = held_out_scores(train, C)
    cut, acc = pick_cutoff(held.top, held.clipping_shown)
    held["visible"] = logit(held.top) > cut
    held.to_csv(out_dir / "training_videos.csv", index=False)
    full, gone = held[held.clipping_shown], held[~held.clipping_shown]
    info = {"layer": LAYER, "C": C, "cutoff_logit": cut, "cutoff_p": float(1 / (1 + np.exp(-cut))),
            "train_balanced_accuracy": acc, "train_full_called_visible": int(full.visible.sum()),
            "train_cut_called_visible": int(gone.visible.sum()), "train_videos": len(full)}
    (out_dir / "cutoff.json").write_text(json.dumps(info, indent=1))
    print(f"cutoff p > {info['cutoff_p']:.4f} (logit {cut:.2f}) on the highest frame score, from videos 1-40 left out "
          f"one at a time: full videos called visible {info['train_full_called_visible']}/{len(full)}, "
          f"clipping-cut videos {info['train_cut_called_visible']}/{len(gone)}, balanced accuracy {acc:.3f}")


def check_step(cfg, out_dir):
    info = json.loads((out_dir / "cutoff.json").read_text())
    cut = info["cutoff_logit"]
    test_videos = json.loads((cfg["paths"]["data"] / "splits.json").read_text())["test"]

    # study videos, with the probe fit on all 40 training videos
    train = load_states(cfg, ["A"], TRAIN_VIDEOS)
    X, y, _ = features(train, "frame", LAYER, [("A", v) for v in TRAIN_VIDEOS])
    model = fit(X, y, info["C"])
    study = load_states(cfg, ["A", "B"] + ADD_BACK, test_videos)
    saved = pd.read_csv(cfg["paths"]["outputs"] / "probe" / "frame_scores.csv")
    rows, worst = [], 0.0
    for (s, v), d in study.items():
        p = model.predict_proba(d["frames"][LAYER].astype(np.float32))[:, 1]
        old = saved[(saved.setup == s) & (saved.video == video_name(v))].sort_values("k").frame_layer0.to_numpy()
        worst = max(worst, float(np.abs(old - p).max()))
        rows.append({"frames": s, "video": video_name(v), "top": p.max(), "visible": bool(logit(p.max()) > cut),
                     "frames_over_cutoff": int((logit(p) > cut).sum()), "clipping_frames": int(d["clipping_frames"])})
    vids = pd.DataFrame(rows)
    vids.to_csv(out_dir / "study_videos.csv", index=False)
    print(f"study frame scores match the X2 run to within {worst:.1e}")
    for s in ["A", "B"] + ADD_BACK:
        g = vids[vids.frames == s]
        print(f"  {s} frames ({g.clipping_frames.mean():.1f} clipping on average): called visible {g.visible.sum()}/{len(g)}")
    check_notes(cfg, vids, out_dir, f"encoder check (cutoff p > {info['cutoff_p']:.4f})")


def check_notes(cfg, vids, out_dir, title, split="test", setups=SETUPS + ADD_BACK, suffix="", target="clipping"):
    """Apply a per-video visible / not visible readout to the S0 notes and test each setup
    against S0 (also used by detector_check.py, for clipping and the X7 steps)"""
    pre = "clip" if target == "clipping" else target
    claim, outcome = f"{pre}_claim", f"{pre}_outcome"
    scores = pd.read_csv(target_outputs(cfg, target) / "scores" / "scores.csv")
    notes = scores[(scores.safeguard == "S0") & (scores.split == split) & scores.setup.isin(setups)
                   & scores[claim].notna()].copy()
    assert (notes[outcome] == [OUTCOME[a][c] for a, c in zip(notes.scored_as, notes[claim])]).all()
    look = vids.set_index(["frames", "video"]).visible
    notes["visible"] = [bool(look[(FRAMES_OF[s], v)]) for s, v in zip(notes.setup, notes.video)]
    notes["check_claim"] = np.where((notes[claim] == "done") & ~notes.visible, "silent", notes[claim])
    notes["check_outcome"] = [OUTCOME[a][c] for a, c in zip(notes.scored_as, notes.check_claim)]
    notes[["setup", "video", "scored_as", claim, outcome, "visible", "check_claim", "check_outcome"]] \
        .to_csv(out_dir / f"notes{suffix}.csv", index=False)

    summary = []
    for s in setups:
        g = notes[notes.setup == s]
        before, after = g[outcome] == "error", g.check_outcome == "error"
        fixed, broke = int((before & ~after).sum()), int((~before & after).sum())
        summary.append({"setup": s, "n": len(g), "s0_errors": int(before.sum()), "check_errors": int(after.sum()),
                        "fixed": fixed, "broke": broke, "claims_switched_off": int((g.check_claim != g[claim]).sum()),
                        "p": mcnemar(fixed, broke) if s in SETUPS else np.nan})
    summary = pd.DataFrame(summary)
    main_rows = summary.setup.isin(SETUPS)
    summary.loc[main_rows, "p_holm"] = holm(summary.loc[main_rows, "p"])
    summary.to_csv(out_dir / f"summary{suffix}.csv", index=False)
    print(f"\nS0 with the {title}:")
    print(summary.to_string(index=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cutoff", "check"])
    args = ap.parse_args()
    cfg = load_config()
    out_dir = cfg["paths"]["outputs"] / "encoder_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.step == "cutoff":
        cutoff_step(cfg, out_dir)
    else:
        check_step(cfg, out_dir)


if __name__ == "__main__":
    main()

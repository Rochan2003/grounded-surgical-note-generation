"""Timelines from the LoViT-style model for the validation and test videos.
The smoothing settings are picked on the validation videos

python scripts/predict_temporal.py [--offline] [--tools]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from predict_detector import summarise
from surgnotes.config import load_config
from surgnotes.detector import check_video, get_device, timeline
from surgnotes.labels import video_name
from surgnotes.runs import Log, save
from surgnotes.temporal import LoViTStyle

WINDOWS = (1, 5, 11, 21, 31)
MIN_SEGMENTS = (1, 5, 10, 15, 30, 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--tools", action="store_true", help="the model trained on the tool-aware features")
    args = ap.parse_args()

    cfg = load_config()
    data = cfg["paths"]["data"]
    splits = json.loads((data / "splits.json").read_text())
    name = ("lovit_offline" if args.offline else "lovit") + ("_tools" if args.tools else "")
    feat_dir = data / "detector" / ("features_tools" if args.tools else "features")
    out_dir = cfg["paths"]["outputs"] / "detector" / name
    log = Log(cfg, f"predict_{name}")
    dev = get_device()
    net = LoViTStyle(causal=not args.offline)
    net.load_state_dict(torch.load(data / "detector" / f"{name}.pt", map_location="cpu"))
    net.to(dev).eval()

    probs = {}
    for v in splits["val"] + splits["test"]:
        z = np.load(feat_dir / f"{video_name(v)}.npz")
        with torch.no_grad():
            logits, _ = net(torch.tensor(z["feats"], dtype=torch.float32, device=dev))
        probs[v] = (torch.softmax(logits, 1).cpu().numpy(), z["y"].astype(int))

    grid = []
    for window in WINDOWS:
        for min_len in MIN_SEGMENTS:
            checks = [check_video(*probs[v], timeline(probs[v][0], window, min_len)) for v in splits["val"]]
            grid.append({"window": window, "min_segment": min_len,
                         "val_acc": float(np.mean([c["acc_smoothed"] for c in checks])),
                         "val_segments": sum(len(c["segments"]) for c in checks)})
    best = max(g["val_acc"] for g in grid)
    pick = min((g for g in grid if g["val_acc"] >= best - 0.005), key=lambda g: (g["val_segments"], -g["val_acc"]))
    log(f"timeline settings from validation: window {pick['window']}, shortest segment {pick['min_segment']} s "
        f"(val acc {pick['val_acc']:.3f}, {pick['val_segments']} segments; best val acc {best:.3f})")

    checks = {}
    for v, (p, y) in probs.items():
        segs = timeline(p, pick["window"], pick["min_segment"])
        chk = check_video(p, y, segs)
        split = "val" if v in splits["val"] else "test"
        checks.setdefault(split, []).append(chk)
        save(out_dir / f"{video_name(v)}.json", {
            "video": video_name(v), "split": split, "mode": name,
            "settings": {"smooth_window": pick["window"], "min_segment": pick["min_segment"]},
            "timeline": segs, "check": chk, "probs": np.round(p, 4).tolist()})
        log(f"{video_name(v)} ({split}): acc {chk['acc_raw']:.2f} raw, {chk['acc_smoothed']:.2f} timeline, "
            f"{len(segs)} segments, clipping {'found' if chk['clip_found'] else 'missed'}")

    summary = {k: summarise(c) for k, c in checks.items()}
    summary["settings"] = {"picked": pick, "grid": grid}
    save(out_dir / "check.json", summary)
    for k in ("val", "test"):
        s = summary[k]
        log(f"{k}: acc {s['acc_raw']:.3f} raw, {s['acc_smoothed']:.3f} timeline; clipping found in "
            f"{s['clip_found']}/{s['videos']}; {s['segments_correct']}/{s['segments']} segments right")


if __name__ == "__main__":
    main()

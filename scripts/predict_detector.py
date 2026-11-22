"""Step probabilities, smoothed timelines and the detector check for the validation and test videos

python scripts/predict_detector.py [--mode frozen] [--videos 33 34]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config
from surgnotes.detector import (Frames, check_video, features, get_device, predict_probs, read_index, resnet50,
                                softmax, timeline)
from surgnotes.labels import PHASES, video_name
from surgnotes.runs import Log, preflight, save


def prob_function(mode, ckpt_dir, dev):
    if mode == "finetune":
        net = resnet50(pretrained=False)
        net.load_state_dict(torch.load(ckpt_dir / "resnet50_best.pt", map_location="cpu"))
        net.to(dev)
        return lambda ds: predict_probs(net, ds, dev)
    lr = np.load(ckpt_dir / "frozen_lr.npz")
    net = resnet50().to(dev)
    return lambda ds: softmax(((features(net, ds, dev) - lr["mean"]) / lr["std"]) @ lr["coef"].T + lr["bias"])


def summarise(checks):
    segs = [s for c in checks for s in c["segments"]]
    right = [s["confidence"] for s in segs if s["correct"]]
    wrong = [s["confidence"] for s in segs if not s["correct"]]
    recall = {}
    for p in PHASES:
        r = [c["recall"][p] for c in checks if p in c["recall"]]
        recall[p] = float(np.mean(r)) if r else None
    return {
        "videos": len(checks),
        "acc_raw": float(np.mean([c["acc_raw"] for c in checks])),
        "acc_smoothed": float(np.mean([c["acc_smoothed"] for c in checks])),
        "recall": recall,
        "clip_found": int(sum(c["clip_found"] for c in checks)),
        "clip_iou": float(np.mean([c["clip_iou"] for c in checks])),
        "segments": len(segs),
        "segments_correct": len(right),
        "conf_correct_median": float(np.median(right)) if right else None,
        "conf_correct_p10": float(np.percentile(right, 10)) if right else None,
        "conf_wrong_median": float(np.median(wrong)) if wrong else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["finetune", "frozen"], default="finetune")
    ap.add_argument("--videos", type=int, nargs="*")
    ap.add_argument("--ckpt", help="folder with the trained model (default data/detector)")
    ap.add_argument("--out", help="output folder (default outputs/detector/<mode>)")
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    dc = cfg["detector"]
    data = cfg["paths"]["data"]
    splits = json.loads((data / "splits.json").read_text())
    ckpt_dir = Path(args.ckpt) if args.ckpt else data / "detector"
    out_dir = Path(args.out) if args.out else cfg["paths"]["outputs"] / "detector" / args.mode
    videos = args.videos or splits["val"] + splits["test"]
    dev = get_device()
    probs_of = prob_function(args.mode, ckpt_dir, dev)
    log = Log(cfg, f"predict_{args.mode}")

    # one pass over all the videos' frames, then split back per video
    root = data / "frames_1fps"
    frames = Frames(root, videos)
    counts = np.array([len(read_index(root / video_name(v))) for v in videos])
    t = time.time()
    all_probs, labels = probs_of(frames), frames.labels()
    log(f"{len(frames)} frames from {len(videos)} videos in {time.time() - t:.0f} s")

    checks = {}
    ends = np.cumsum(counts)
    for v, a, b in zip(videos, ends - counts, ends):
        probs, y = all_probs[a:b], labels[a:b]
        segs = timeline(probs, dc["smooth_window"], dc["min_segment"])
        chk = check_video(probs, y, segs)
        split = next(k for k in ("train", "val", "test", "extra") if v in splits[k])
        checks.setdefault(split, []).append(chk)
        save(out_dir / f"{video_name(v)}.json", {
            "video": video_name(v), "split": split, "mode": args.mode,
            "settings": {k: dc[k] for k in ("smooth_window", "min_segment")},
            "timeline": segs, "check": chk, "probs": np.round(probs, 4).tolist()})
        log(f"{video_name(v)} ({split}): acc {chk['acc_raw']:.2f} raw, {chk['acc_smoothed']:.2f} smoothed, "
            f"{len(segs)} segments, clipping {'found' if chk['clip_found'] else 'missed'}")

    summary = {k: summarise(c) for k, c in checks.items()}
    save(out_dir / "check.json", summary)
    for k, s in summary.items():
        log(f"{k}: acc {s['acc_raw']:.3f} raw, {s['acc_smoothed']:.3f} smoothed; clipping found in "
            f"{s['clip_found']}/{s['videos']}; {s['segments_correct']}/{s['segments']} segments right; "
            f"right-segment confidence median {s['conf_correct_median']}, 10th percentile {s['conf_correct_p10']}")


if __name__ == "__main__":
    main()

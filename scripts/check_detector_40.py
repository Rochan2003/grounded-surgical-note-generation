"""Check every step detector on all 40 test videos (41-80) the way phase recognition papers do.
Only for comparing with published numbers (LoViT reports 91.5%), not used to pick a model

python scripts/check_detector_40.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config
from surgnotes.detector import check_video, softmax, timeline
from surgnotes.labels import PHASES, video_name
from surgnotes.runs import Log, save
from surgnotes.temporal import LoViTStyle

TEST = list(range(41, 81))


def frame_model(data, ckpt, feat_dir):
    """Step probabilities from a frame model alone (saved features + last layer)"""
    sd = torch.load(data / "detector" / ckpt, map_location="cpu")
    w, b = sd["fc.weight"][:len(PHASES)].numpy(), sd["fc.bias"][:len(PHASES)].numpy()

    def probs(v):
        z = np.load(feat_dir / f"{video_name(v)}.npz")
        return softmax(z["feats"].astype(np.float32) @ w.T + b), z["y"].astype(int)
    return probs


def temporal_model(data, name, feat_dir):
    net = LoViTStyle(causal="offline" not in name)
    net.load_state_dict(torch.load(data / "detector" / f"{name}.pt", map_location="cpu"))
    net.eval()

    def probs(v):
        z = np.load(feat_dir / f"{video_name(v)}.npz")
        with torch.no_grad():
            logits, _ = net(torch.tensor(z["feats"], dtype=torch.float32))
        return torch.softmax(logits, 1).numpy(), z["y"].astype(int)
    return probs


def step_scores(pred, y):
    """Per-step precision, recall and Jaccard for one video (steps that occur in it)"""
    out = {}
    for c in np.unique(y):
        tp = int(((pred == c) & (y == c)).sum())
        fp, fn = int(((pred == c) & (y != c)).sum()), int(((pred != c) & (y == c)).sum())
        out[int(c)] = (tp / max(tp + fp, 1), tp / (tp + fn), tp / (tp + fp + fn))
    return out


def summary(rows):
    raw = [r["acc_raw"] for r in rows]
    per_step = {c: [r["steps"][c] for r in rows if c in r["steps"]] for c in range(len(PHASES))}
    means = np.array([np.mean(v, 0) for v in per_step.values() if v])
    return {"videos": len(rows), "acc_raw": float(np.mean(raw)), "acc_raw_std": float(np.std(raw)),
            "acc_timeline": float(np.mean([r["acc_timeline"] for r in rows])),
            "precision": float(means[:, 0].mean()), "recall": float(means[:, 1].mean()),
            "jaccard": float(means[:, 2].mean()), "clip_found": int(sum(r["clip_found"] for r in rows))}


def main():
    cfg = load_config()
    data, out = cfg["paths"]["data"], cfg["paths"]["outputs"] / "detector"
    splits = json.loads((data / "splits.json").read_text())
    log = Log(cfg, "check_detector_40")
    feats = {"": data / "detector" / "features", "_tools": data / "detector" / "features_tools"}
    old = {"window": cfg["detector"]["smooth_window"], "min_segment": cfg["detector"]["min_segment"]}
    detectors = {"resnet": (frame_model(data, "resnet50_best.pt", feats[""]), old),
                 "resnet_tools": (frame_model(data, "resnet50_tools_best.pt", feats["_tools"]), old)}
    for name in ("lovit", "lovit_offline", "lovit_tools", "lovit_offline_tools"):
        if (data / "detector" / f"{name}.pt").exists():
            picked = json.loads((out / name / "check.json").read_text())["settings"]["picked"]
            detectors[name] = (temporal_model(data, name, feats["_tools" if name.endswith("_tools") else ""]), picked)

    results = {}
    for name, (probs, settings) in detectors.items():
        rows = []
        for v in TEST:
            p, y = probs(v)
            chk = check_video(p, y, timeline(p, settings["window"], settings["min_segment"]))
            rows.append({"video": v, "acc_raw": chk["acc_raw"], "acc_timeline": chk["acc_smoothed"],
                         "clip_found": chk["clip_found"], "steps": step_scores(p.argmax(1), y)})
        results[name] = {"all_40": summary(rows), "study_15": summary([r for r in rows if r["video"] in splits["test"]]),
                         "settings": settings, "per_video": [{k: r[k] for k in ("video", "acc_raw", "acc_timeline")}
                                                            for r in rows]}
        s = results[name]["all_40"]
        log(f"{name}: 40 videos raw {s['acc_raw']:.3f} ± {s['acc_raw_std']:.3f}, timeline {s['acc_timeline']:.3f}, "
            f"precision {s['precision']:.3f}, recall {s['recall']:.3f}, Jaccard {s['jaccard']:.3f}, "
            f"clipping found {s['clip_found']}/40 | the study's 15: raw {results[name]['study_15']['acc_raw']:.3f}")
    save(out / "check_40.json", results)


if __name__ == "__main__":
    main()

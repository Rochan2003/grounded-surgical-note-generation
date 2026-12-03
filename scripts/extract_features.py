"""Save 2048-d ResNet-50 features of every 1 fps frame, per video, for the temporal model

python scripts/extract_features.py [--videos 33 34]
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
from surgnotes.detector import Frames, features, get_device, read_index, resnet50
from surgnotes.labels import video_name
from surgnotes.runs import Log, preflight


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, nargs="*")
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    data = cfg["paths"]["data"]
    splits = json.loads((data / "splits.json").read_text())
    root = data / "frames_1fps"
    out_dir = data / "detector" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Log(cfg, "extract_features")

    dev = get_device()
    net = resnet50(pretrained=False)
    net.load_state_dict(torch.load(data / "detector" / "resnet50_best.pt", map_location="cpu"))
    net.to(dev)

    # one pass per split (restarting the workers for every video is slow)
    groups = [args.videos] if args.videos else [splits[k] for k in ("train", "val", "test")]
    t_start = time.time()
    for videos in groups:
        videos = [v for v in videos if not (out_dir / f"{video_name(v)}.npz").exists()]
        if not videos:
            continue
        ds = Frames(root, videos)
        t = time.time()
        f = features(net, ds, dev)
        y, sec = ds.labels(), ds.seconds()
        counts = np.array([len(read_index(root / video_name(v))) for v in videos])
        ends = np.cumsum(counts)
        for v, a, b in zip(videos, ends - counts, ends):
            np.savez(out_dir / f"{video_name(v)}.npz", feats=f[a:b].astype(np.float16), y=y[a:b].astype(np.int8),
                     seconds=sec[a:b].astype(np.int32))
        log(f"{len(ds)} frames from {len(videos)} videos in {time.time() - t:.0f} s")
    log(f"finished in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

"""X1 frame budget: extra phase-aware samples (8-64 frames, 448 or 224 px) for the test videos

python scripts/extract_budget_frames.py --videos test
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config
from surgnotes.frames import BUDGETS, budget_name, extract_budget_frames
from surgnotes.labels import CLIP, open_zip, video_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="test")
    args = ap.parse_args()
    cfg = load_config()
    data = cfg["paths"]["data"]
    split = json.loads((data / "splits.json").read_text())
    videos = split[args.videos] if args.videos in split else [int(x) for x in args.videos.split(",")]
    z = open_zip(cfg)
    for v in videos:
        t0 = time.time()
        sheet = json.loads((data / "fact_sheets" / f"{video_name(v)}.json").read_text())
        log = extract_budget_frames(z, v, sheet, cfg)
        counts = ", ".join(f"{budget_name(n, w)}: {sum(f['phase'] == CLIP for f in log[budget_name(n, w)])} clipping"
                           for n, w in BUDGETS)
        print(f"{video_name(v)} ({time.time() - t0:.0f} s): {counts}", flush=True)


if __name__ == "__main__":
    main()

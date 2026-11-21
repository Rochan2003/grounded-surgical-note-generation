"""One 224x224 frame per second with phase and tool labels, for the step detector

python scripts/extract_detector_frames.py [--videos 1 2 3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config
from surgnotes.frames import extract_1fps
from surgnotes.labels import open_zip, read_phases, read_tools, video_name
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
    videos = args.videos or splits["train"] + splits["val"] + splits["test"]
    size = cfg["detector"]["size"]
    log = Log(cfg, "detector_frames")
    log(f"{len(videos)} videos at {size} px")

    z = open_zip(cfg)
    start = time.time()
    for i, v in enumerate(videos, 1):
        t = time.time()
        phases = read_phases(z, v)
        n = extract_1fps(z, v, phases, read_tools(z, v), data / "frames_1fps" / video_name(v),
                         cfg["paths"]["temp"], size, cfg["frames"]["fps"])
        expected = (len(phases) + cfg["frames"]["fps"] - 1) // cfg["frames"]["fps"]
        note = "" if n == expected else f" (labels say {expected})"
        log(f"[{i}/{len(videos)}] {video_name(v)}: {n} frames{note}, {time.time() - t:.0f} s")
    log(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()

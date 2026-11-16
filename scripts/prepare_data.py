"""Fact sheets for all 80 videos, the seed 42 test split, and frames for the chosen videos

python scripts/prepare_data.py --videos test
python scripts/prepare_data.py --videos 1,2
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config
from surgnotes.frames import extract_video_frames
from surgnotes.labels import fact_sheet, open_zip, pick_test_videos, video_name


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="", help="'test', 'extra', or a list like 1,2")
    args = ap.parse_args()

    cfg = load_config()
    data = cfg["paths"]["data"]
    z = open_zip(cfg)

    sheets = {}
    for v in range(1, 81):
        sheets[v] = fact_sheet(z, v, cfg["frames"]["fps"])
        write_json(data / "fact_sheets" / f"{video_name(v)}.json", sheets[v])

    test, extra = pick_test_videos(cfg)
    split = {"train": list(range(cfg["split"]["train"][0], cfg["split"]["train"][1] + 1)),
             "val": list(range(cfg["split"]["val"][0], cfg["split"]["val"][1] + 1)),
             "test": test, "extra": extra}
    write_json(data / "splits.json", split)
    print("test videos :", test)
    print("extra videos:", extra)

    if args.videos == "test":
        todo = test
    elif args.videos == "extra":
        todo = extra
    elif args.videos:
        todo = [int(x) for x in args.videos.split(",")]
    else:
        todo = []

    for v in todo:
        t0 = time.time()
        log = extract_video_frames(z, v, sheets[v], cfg)
        clip = sum(f["phase"] == "ClippingCutting" for f in log["phase"])
        clip_u = sum(f["phase"] == "ClippingCutting" for f in log["uniform"])
        print(f"{video_name(v)}: {len(log['phase'])} phase-aware ({clip} clipping), "
              f"{len(log['uniform'])} uniform ({clip_u} clipping), {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

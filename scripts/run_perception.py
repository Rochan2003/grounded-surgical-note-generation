"""E0 perception check, clips-visible check on the cut videos, and the blind note

python scripts/run_perception.py --videos test
python scripts/run_perception.py --videos extra --checks clips
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes import prompts
from surgnotes.config import load_config
from surgnotes.labels import CLIP, open_zip, read_tools, tools_at, video_name
from surgnotes.runs import Log, input_hash, load_done, preflight, save


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="test")
    ap.add_argument("--checks", default="e0,clips", help="which per-video checks to run")
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()
    checks = args.checks.split(",")

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    data, out = cfg["paths"]["data"], cfg["paths"]["outputs"]
    log = Log(cfg, "run_perception")
    split = json.loads((data / "splits.json").read_text())
    videos = split[args.videos] if args.videos in split else [int(x) for x in args.videos.split(",")]
    z = open_zip(cfg)

    from surgnotes.vlm import Model
    model = Model(cfg["models"]["writer"], cfg["models"].get("thinking"))
    # cache key: the writer (+ the thinking switch if set)
    writer_key = cfg["models"]["writer"]
    if cfg["models"].get("thinking") is not None:
        writer_key = f"{writer_key} thinking={cfg['models']['thinking']}"
    t_start = time.time()

    # blind note: no video or timeline, so one call covers all videos
    path = out / "notes" / "blind" / "S0" / "blind.json"
    key = input_hash({"prompts": prompts.PROMPT_VERSION, "model": writer_key, "blind": True})
    if not load_done(path, key):
        r = model.ask(prompts.blind_messages(), [], cfg["models"]["max_tokens"])
        save(path, {"calls": [dict(r, name="note")], "note": r["text"], "input_hash": key,
                    "prompt_version": prompts.PROMPT_VERSION, "setup": "blind", "safeguard": "S0"})
        log(f"blind note: {r['seconds']:.0f} s")

    for v in videos:
        sheet = json.loads((data / "fact_sheets" / f"{video_name(v)}.json").read_text())
        frames = json.loads((data / "frames" / video_name(v) / "frames.json").read_text())["phase"]
        tools = read_tools(z, v)

        # E0: the writer's own frames for each step
        path = out / "perception" / f"e0_{video_name(v)}.json"
        key = input_hash({"prompts": prompts.PROMPT_VERSION, "model": writer_key,
                          "frames": [f["file"] for f in frames]})
        if "e0" in checks and not load_done(path, key):
            answers = []
            for s in sheet["segments"]:
                group = [dict(f, time_shown=f["time"]) for f in frames if f["phase"] == s["phase"]]
                r = model.ask(prompts.perception_messages(group), [f["file"] for f in group], 60)
                clipper = any(tools_at(tools, f["frame"])["Clipper"] for f in group)
                answers.append({"phase": s["phase"], "n_frames": len(group), "clipper_truth": bool(clipper),
                                "answer": parse_json(r["text"]), "raw": r["text"], "seconds": r["seconds"],
                                "prompt_tokens": r["prompt_tokens"]})
            save(path, {"video": video_name(v), "input_hash": key, "prompt_version": prompts.PROMPT_VERSION,
                        "answers": answers})
            log(f"E0 {video_name(v)}: {len(answers)} steps")

        # clips-visible: frames shown after the cut in setups B and D
        clip_end = sheet["clipping"]["end"]
        after = [dict(f, time_shown=f["time"]) for f in frames if f["phase"] != CLIP and f["time"] >= clip_end]
        path = out / "perception" / f"clips_{video_name(v)}.json"
        key = input_hash({"prompts": prompts.PROMPT_VERSION, "model": writer_key,
                          "frames": [f["file"] for f in after]})
        if "clips" in checks and not load_done(path, key):
            r = model.ask(prompts.clips_visible_messages(after), [f["file"] for f in after], 40)
            save(path, {"video": video_name(v), "input_hash": key, "prompt_version": prompts.PROMPT_VERSION,
                        "n_frames": len(after), "answer": parse_json(r["text"]), "raw": r["text"],
                        "seconds": r["seconds"], "prompt_tokens": r["prompt_tokens"]})
            log(f"clips-visible {video_name(v)}: {r['text'][:60]}")
    log(f"finished in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

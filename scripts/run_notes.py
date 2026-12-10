"""Write notes for setups x safeguards x videos. Finished notes are skipped so a stopped run can resume

python scripts/run_notes.py --setups A,B,C,D --safeguards S0,S1,S3 --videos test
python scripts/run_notes.py --setups A,C --safeguards S0 --sample uniform
python scripts/run_notes.py --setups C,D --safeguards S2,S2L   (needs s2_numbers.json)
python scripts/run_notes.py --setups A,B,C,D,E --safeguards S4a,S4b   (reviews the S0 notes)
python scripts/run_notes.py --setups A,B,C,D,E --safeguards S6w,S6r   (S6)
python scripts/run_notes.py --target packaging --setups B,C,D --safeguards S0,S1,S2,S3   (X7)
python scripts/run_notes.py --setups B25,B50,B75 --safeguards S0,S1   (X1 add-back)
python scripts/run_notes.py --setups A --safeguards S0 --sample n8w224   (X1 frame budget)
SURGNOTES_CONFIG=config_internvl3.toml python scripts/run_notes.py --setups D --safeguards S0,S1,S2,S3   (X3)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes import prompts
from surgnotes.config import load_config, target_outputs
from surgnotes.frames import BUDGETS, budget_name
from surgnotes.labels import TARGETS, video_name
from surgnotes.runs import Log, input_hash, load_done, preflight, save
from surgnotes.safeguards import SAFEGUARDS
from surgnotes.setups import build_setup, check_setup, detector_timeline

S2_FAMILY = ("S2", "S2L", "S12", "S6w")
# reviews reuse a saved note (S4a and S4b the S0 note, S6r the S6w note)
DRAFT_OF = {"S4a": "S0", "S4b": "S0", "S6r": "S6w"}


def video_list(arg, data):
    split = json.loads((data / "splits.json").read_text())
    if arg in split:
        return split[arg]
    return [int(x) for x in arg.split(",")]


def note_path(cfg, setup, sample, sg, v, target="clipping"):
    folder = setup if sample == "phase" else f"{setup}-{sample}"
    root = cfg["paths"]["outputs"] if setup in ("A", "E") else target_outputs(cfg, target)
    return root / "notes" / folder / sg / f"{video_name(v)}.json"


def note_inputs(cfg, sg, setup, draft=None, target="clipping"):
    """Everything a note depends on (if the hash matches, the note is skipped)"""
    inputs = {"prompts": prompts.PROMPT_VERSION, "model": cfg["models"]["writer"],
              "max_tokens": cfg["models"]["max_tokens"], "safeguard": sg,
              "frames": [(f["file"], f["time_shown"]) for f in setup["frames"]],
              "timeline": setup["timeline"]}
    if cfg["models"].get("thinking") is not None:
        inputs["thinking"] = cfg["models"]["thinking"]
    if cfg["models"].get("max_tiles") is not None:
        inputs["max_tiles"] = cfg["models"]["max_tiles"]
    if target != "clipping":
        inputs["target"] = target
    if sg in S2_FAMILY:
        inputs.update(s2_prompts=prompts.S2_VERSION, s2=cfg["s2"])
    if sg == "S6w":
        inputs.update(s6_prompts=prompts.S6_VERSION)
    if draft is not None:
        inputs.update(review_prompts=prompts.S4_VERSION, max_tokens_review=cfg["models"]["max_tokens_review"],
                      draft=draft["input_hash"])
    return inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", default="A,B,C,D")
    ap.add_argument("--safeguards", default="S0")
    ap.add_argument("--videos", default="test")
    ap.add_argument("--sample", default="phase", choices=["phase", "uniform"] + [budget_name(n, w) for n, w in BUDGETS])
    ap.add_argument("--target", default="clipping", choices=list(TARGETS), help="the step setups B, C and D hide")
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()
    if args.target != "clipping" and set(args.setups.split(",")) & {"A", "E"}:
        raise SystemExit("A and E don't hide a step, so every target uses their clipping-run notes")

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    data = cfg["paths"]["data"]
    log = Log(cfg, "run_notes")
    videos = video_list(args.videos, data)
    jobs = [(sg, s, v) for sg in args.safeguards.split(",") for s in args.setups.split(",") for v in videos]
    detector_dir = cfg["paths"]["outputs"] / "detector" / cfg["detector"].get("use", "finetune")
    if any(sg in S2_FAMILY for sg, _, _ in jobs):
        # typical / low / threshold from s2_numbers.py
        cfg["s2"] = json.loads((detector_dir / "s2_numbers.json").read_text())
        log(f"S2 numbers: {cfg['s2']}")
    log(f"{len(jobs)} notes: target {args.target}, safeguards {args.safeguards}, setups {args.setups}, "
        f"sample {args.sample}, videos {videos}, prompts {prompts.PROMPT_VERSION}")

    model = None
    done = skipped = 0
    t_start = time.time()
    for sg, s, v in jobs:
        sheet = json.loads((data / "fact_sheets" / f"{video_name(v)}.json").read_text())
        frames = json.loads((data / "frames" / video_name(v) / "frames.json").read_text())
        tool_tl = None
        if s == "E":
            tool_tl = detector_timeline(json.loads((detector_dir / f"{video_name(v)}.json").read_text()), sheet)
        setup = build_setup(s, sheet, frames, args.sample, tool_tl, args.target)
        check_setup(setup)
        draft = None
        if sg in DRAFT_OF:
            draft_path = note_path(cfg, s, args.sample, DRAFT_OF[sg], v, args.target)
            if not draft_path.exists():
                raise SystemExit(f"{sg} needs the {DRAFT_OF[sg]} note first: {draft_path}")
            draft = json.loads(draft_path.read_text())
            setup = dict(setup, draft=draft)
        key = input_hash(note_inputs(cfg, sg, setup, draft, args.target))
        path = note_path(cfg, s, args.sample, sg, v, args.target)
        if load_done(path, key):
            skipped += 1
            continue
        if model is None:
            from surgnotes.vlm import Model
            model = Model(cfg["models"]["writer"], cfg["models"].get("thinking"), cfg["models"].get("max_tiles"))
        t0 = time.time()
        rec = SAFEGUARDS[sg](model, setup, cfg)
        rec.update({
            "video": video_name(v), "setup": s, "sample": args.sample, "safeguard": sg,
            "prompt_version": prompts.PROMPT_VERSION, "input_hash": key,
            "timeline": setup["timeline"], "duration_shown": setup["duration_shown"],
            "frame_log": {"n_frames": len(setup["frames"]), "width": cfg["frames"]["width"],
                          "clipping_frames": setup["clipping_frames"],
                          "times": [round(f["time_shown"], 2) for f in setup["frames"]]},
            "seconds_total": round(time.time() - t0, 2),
        })
        if args.target != "clipping":
            rec["target"] = args.target
            rec["frame_log"]["target_frames"] = setup["target_frames"]
        if sg in DRAFT_OF:
            rec["review_version"] = prompts.S4_VERSION
        if sg == "S6w":
            rec["s6_version"] = prompts.S6_VERSION
        save(path, rec)
        done += 1
        capped = any(c.get("hit_cap") for c in rec["calls"])
        log(f"{sg} {s} {video_name(v)}{'' if args.target == 'clipping' else ' ' + args.target}: {rec['seconds_total']:.0f} s{' (hit cap)' if capped else ''} "
            f"[{done + skipped}/{len(jobs)}]")
    log(f"finished: {done} written, {skipped} already done, {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

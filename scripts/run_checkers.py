"""S5 checkers (HHEM or the LLM judge) on the saved notes, each sentence checked against the timeline

python scripts/run_checkers.py --checker hhem --setups A,B,C,D,E --videos test
python scripts/run_checkers.py --checker judge --setups A,B,C,D,E --videos test
python scripts/run_checkers.py --checker hhem --source S6r   (S6)
python scripts/run_checkers.py --checker hhem --target packaging --setups B,C,D   (X7)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# checker files are cached (pinned revision), no network needed
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from surgnotes import prompts
from surgnotes.checkers import CHECKS_VERSION, HHEM_ID, HHEM_REVISION, HHEM_THRESHOLD, Hhem, judge, note_units
from surgnotes.config import load_config, target_outputs
from surgnotes.labels import TARGETS, video_name
from surgnotes.runs import Log, input_hash, load_done, preflight, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checker", default="hhem", choices=["hhem", "judge"])
    ap.add_argument("--setups", default="A,B,C,D,E")
    ap.add_argument("--videos", default="test")
    ap.add_argument("--source", default="S0", choices=["S0", "S6r"], help="the notes to check")
    ap.add_argument("--target", default="clipping", choices=list(TARGETS), help="the step setups B, C and D hide")
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    data = cfg["paths"]["data"]
    if args.target != "clipping" and set(args.setups.split(",")) & {"A", "E"}:
        raise SystemExit("A and E don't hide a step, so every target uses their clipping-run checks")
    out = target_outputs(cfg, args.target)
    split = json.loads((data / "splits.json").read_text())
    videos = split[args.videos] if args.videos in split else [int(x) for x in args.videos.split(",")]
    log = Log(cfg, f"run_checkers_{args.checker}")

    checker = None
    done = skipped = missing = 0
    t_start = time.time()
    for s in args.setups.split(","):
        for v in videos:
            src = out / "notes" / s / args.source / f"{video_name(v)}.json"
            if not src.exists():
                missing += 1
                continue
            rec = json.loads(src.read_text())
            premise = prompts.timeline_text(rec["timeline"])
            units = note_units(rec["note"])
            model_id = HHEM_ID if args.checker == "hhem" else cfg["models"]["extractor"]
            key = input_hash({"checker": args.checker, "version": CHECKS_VERSION, "model": model_id,
                              "revision": HHEM_REVISION if args.checker == "hhem" else None,
                              "premise": premise, "note": rec["note"]})
            path = out / "checkers" / args.checker / s / args.source / f"{video_name(v)}.json"
            if load_done(path, key):
                skipped += 1
                continue
            if checker is None:
                if args.checker == "hhem":
                    checker = Hhem()
                else:
                    from surgnotes.vlm import Model
                    checker = Model(model_id)
            t0 = time.time()
            rec_out = {"video": video_name(v), "setup": s, "checker": args.checker, "version": CHECKS_VERSION,
                       "model": model_id, "input_hash": key, "premise": premise}
            if args.checker == "hhem":
                scores = checker.scores(premise, [u["text"] for u in units])
                rec_out.update(revision=HHEM_REVISION, threshold=HHEM_THRESHOLD,
                               units=[dict(u, score=sc) for u, sc in zip(units, scores)])
                flagged = sum(sc < HHEM_THRESHOLD for sc in scores)
            else:
                picked, calls = judge(checker, premise, [u["text"] for u in units])
                rec_out.update(units=units, flagged=picked, ok=picked is not None, calls=calls)
                flagged = len(picked) if picked is not None else "FAILED"
            rec_out["seconds"] = round(time.time() - t0, 2)
            save(path, rec_out)
            done += 1
            log(f"{args.checker} {s} {args.source} {video_name(v)}: {flagged} of {len(units)} sentences flagged")
    log(f"finished: {done} checked, {skipped} up to date, {missing} without an {args.source} note, "
        f"{(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

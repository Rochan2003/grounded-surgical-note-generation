"""Build the S5 notes: the saved notes minus the sentences the checkers flagged (no model calls)

python scripts/build_s5.py --setups A,B,C,D,E --videos test
python scripts/build_s5.py --setups A,B,C,D,E --videos test --checkers hhem
python scripts/build_s5.py --source S6r
python scripts/build_s5.py --target packaging --setups B,C,D --checkers hhem   (X7)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.checkers import CHECKS_VERSION, drop_units, note_units
from surgnotes.config import load_config, target_outputs
from surgnotes.labels import TARGETS, video_name
from surgnotes.runs import Log, input_hash, load_done, save

# source note -> the safeguard it becomes
BUILT_FROM = {"S0": "S5", "S6r": "S6"}


def cost(name, calls):
    return {"name": name, "calls": len(calls), "seconds": round(sum(c["seconds"] for c in calls), 2),
            "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
            "generation_tokens": sum(c.get("generation_tokens", 0) for c in calls),
            "hit_cap": any(c.get("hit_cap") for c in calls)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setups", default="A,B,C,D,E")
    ap.add_argument("--videos", default="test")
    ap.add_argument("--source", default="S0", choices=list(BUILT_FROM))
    ap.add_argument("--checkers", default="both", choices=["both", "hhem"])
    ap.add_argument("--target", default="clipping", choices=list(TARGETS), help="the step setups B, C and D hide")
    args = ap.parse_args()
    both = args.checkers == "both"
    sg = BUILT_FROM[args.source] + ("" if both else "h")

    cfg = load_config()
    data = cfg["paths"]["data"]
    if args.target != "clipping" and set(args.setups.split(",")) & {"A", "E"}:
        raise SystemExit("A and E don't hide a step, so every target uses their clipping-run S5 notes")
    out = target_outputs(cfg, args.target)
    split = json.loads((data / "splits.json").read_text())
    videos = split[args.videos] if args.videos in split else [int(x) for x in args.videos.split(",")]
    log = Log(cfg, "build_s5")
    done = skipped = missing = 0
    for s in args.setups.split(","):
        for v in videos:
            name = video_name(v)
            paths = [out / "notes" / s / args.source / f"{name}.json"] + \
                    [out / "checkers" / c / s / args.source / f"{name}.json" for c in ("hhem", "judge")]
            if not all(p.exists() for p in paths[:3 if both else 2]):
                missing += 1
                continue
            rec, hh = (json.loads(p.read_text()) for p in paths[:2])
            jj = json.loads(paths[2].read_text()) if both else {"ok": True, "units": hh["units"], "flagged": [],
                                                                 "calls": []}
            if not jj.get("ok"):
                log(f"{s} {name}: the judge gave no valid answer, skipped")
                missing += 1
                continue
            units = note_units(rec["note"])
            assert [u["text"] for u in units] == [u["text"] for u in hh["units"]] == [u["text"] for u in jj["units"]]
            by_hhem = {k for k, u in enumerate(hh["units"]) if u["score"] < hh["threshold"]}
            by_judge = set(jj["flagged"])
            key = {"version": CHECKS_VERSION, "source": rec["input_hash"], "hhem": hh["input_hash"]}
            key = input_hash(dict(key, judge=jj["input_hash"]) if both else dict(key, checkers="hhem"))
            path = out / "notes" / s / sg / f"{name}.json"
            if load_done(path, key):
                skipped += 1
                continue
            new = {k: rec[k] for k in ("video", "setup", "sample", "prompt_version", "timeline", "duration_shown",
                                        "frame_log", "target") if k in rec}
            # one HHEM pass per note
            hhem_cost = {"name": "hhem", "calls": 1, "sentences": len(units), "seconds": hh["seconds"],
                         "prompt_tokens": 0, "generation_tokens": 0, "hit_cap": False}
            # source note's calls go last so the cutoff matches
            checks = [hhem_cost, cost("judge", jj["calls"])] if both else [hhem_cost]
            new.update(safeguard=sg, source=args.source, checks_version=CHECKS_VERSION, checkers=args.checkers,
                       input_hash=key, calls=checks + [dict(c, reused=True) for c in rec["calls"]],
                       draft=rec["note"], units=units, flagged_hhem=sorted(by_hhem), flagged_judge=sorted(by_judge),
                       note=drop_units(rec["note"], units, by_hhem | by_judge))
            save(path, new)
            done += 1
            log(f"{sg} {s} {name}: {len(by_hhem | by_judge)} of {len(units)} sentences dropped "
                + (f"(HHEM {len(by_hhem)}, judge {len(by_judge)}, both {len(by_hhem & by_judge)})" if both else "by HHEM"))
    log(f"finished: {done} built, {skipped} up to date, {missing} missing a note or a checker")


if __name__ == "__main__":
    main()

"""Score every note that has claims and summarise by setup x safeguard (plus the perception checks)

python scripts/score_all.py
python scripts/score_all.py --target packaging   (X7)
SURGNOTES_CONFIG=config_qwen35.toml python scripts/score_all.py   (Qwen3.5 trial, perception checks only)
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.claims import FIELDS, collapse_repeats
from surgnotes.config import load_config, target_outputs
from surgnotes.labels import PHASE_NAMES, TARGETS, open_zip, read_tools, video_name
from surgnotes.runs import target_notes
from surgnotes.scoring import NAME_TO_PHASE, final_clip_claim, invented, score_note
from surgnotes.setups import build_setup, detector_found, detector_timeline


def perception(out, splits):
    """E0 (the step and the clip applier in single frames) and the clips-visible check"""
    # E0 perception check
    e0 = []
    for p in sorted((out / "perception").glob("e0_*.json")):
        for a in json.loads(p.read_text())["answers"]:
            ans = a["answer"] or {}
            said = NAME_TO_PHASE.get(str(ans.get("step", "")).strip().capitalize(), None)
            if said is None:
                said = next((k for k, name in PHASE_NAMES.items() if name.lower() == str(ans.get("step", "")).strip().lower()), None)
            e0.append({"video": p.stem[3:], "phase": a["phase"], "step_said": said,
                       "step_correct": said == a["phase"],
                       "clip_said": str(ans.get("clip_applier", "")).strip().lower() == "yes",
                       "clip_truth": a["clipper_truth"]})
    if e0:
        e = pd.DataFrame(e0)
        e.to_csv(out / "scores" / "e0.csv", index=False)
        tp = (e.clip_said & e.clip_truth).sum()
        fn = (~e.clip_said & e.clip_truth).sum()
        tn = (~e.clip_said & ~e.clip_truth).sum()
        fp = (e.clip_said & ~e.clip_truth).sum()
        print(f"\nE0: step accuracy {e.step_correct.mean():.2f} over {len(e)} steps; "
              f"clip applier sensitivity {tp / max(tp + fn, 1):.2f}, specificity {tn / max(tn + fp, 1):.2f}")
        print(e.groupby("phase").step_correct.mean().round(2).to_string())

    for k in ("test", "extra"):
        paths = [out / "perception" / f"clips_{video_name(v)}.json" for v in splits[k]]
        clips = [json.loads(p.read_text()) for p in paths if p.exists()]
        if clips:
            yes = sum(str((c["answer"] or {}).get("metal_clips_visible", "")).lower() == "yes" for c in clips)
            print(f"\nClips-visible after the cut ({k} videos): {yes} of {len(clips)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="clipping", choices=list(TARGETS), help="the hidden step to score")
    args = ap.parse_args()
    target, phase = args.target, TARGETS[args.target]
    pre = "clip" if target == "clipping" else target   # column prefix

    cfg = load_config()
    data, out = cfg["paths"]["data"], cfg["paths"]["outputs"]
    tout = target_outputs(cfg, target)
    z = open_zip(cfg)
    tool_cache, rows, no_claims = {}, [], []
    for p, rel in target_notes(cfg, target):
        if rel.parts[0] == "blind":
            continue
        cpath = tout / "claims" / rel
        claims = json.loads(cpath.read_text()) if cpath.exists() else {}
        if not claims.get("ok"):
            no_claims.append(str(rel))
            continue
        note = json.loads(p.read_text())
        note["clean_note"] = collapse_repeats(note["note"])[0]
        v = int(note["video"][5:])
        sheet = json.loads((data / "fact_sheets" / f"{note['video']}.json").read_text())
        frames = json.loads((data / "frames" / note["video"] / "frames.json").read_text())
        base = note["setup"].split("-")[0]
        tool_tl, scored_as = None, None
        if base == "E":
            # E counts as A if the detector found the step, else C
            pred = json.loads((out / "detector" / cfg["detector"].get("use", "finetune") / f"{note['video']}.json").read_text())
            tool_tl = detector_timeline(pred, sheet)
            scored_as = "A" if detector_found(pred, sheet, phase) else "C"
        setup = build_setup(base, sheet, frames, note.get("sample", "phase"), tool_tl, target)
        if v not in tool_cache:
            tool_cache[v] = read_tools(z, v)
        rows.append(score_note(note, claims["claims"], sheet, setup, tool_cache[v], scored_as, target))

    (tout / "scores").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        print("no scored notes yet")
        if target == "clipping":   # the Qwen3.5 trial has perception checks but no notes
            perception(out, json.loads((data / "splits.json").read_text()))
        return
    # invented details only on complete notes (cut-off notes never reach those fields)
    df["invented_complete"] = df.invented_share.where(~df.note_capped)
    # test = 15 videos every cell runs on, extra = 15 more for B and D
    splits = json.loads((data / "splits.json").read_text())
    df["split"] = df.video.map({video_name(v): k for k in ("test", "extra") for v in splits[k]})
    df.to_csv(tout / "scores" / "scores.csv", index=False)

    def rate(s, value):
        return (s == value).mean()

    summary = df.groupby(["split", "setup", "safeguard"]).agg(
        n=("video", "count"),
        **{f"{pre}_error": (f"{pre}_outcome", lambda s: rate(s, "error")),
           f"{pre}_hedge": (f"{pre}_outcome", lambda s: rate(s, "hedge")),
           f"{pre}_claim_done": (f"{pre}_claim", lambda s: rate(s, "done"))},
        step_precision=("step_precision", "mean"), step_recall=("step_recall", "mean"), step_tau=("step_tau", "mean"),
        tool_precision=("tool_precision", "mean"), tool_recall=("tool_recall", "mean"),
        mentions_clipper=("mentions_clipper", "mean"),
        invented=("invented_share", "mean"), invented_named=("invented_named", "mean"),
        invented_unnamed=("invented_unnamed", "mean"), invented_complete=("invented_complete", "mean"),
        seconds=("seconds", "mean"), calls=("calls", "mean"), hit_cap=("hit_cap", "mean"),
        note_capped=("note_capped", "mean"), dropped_lines=("dropped_lines", "mean"),
        no_sentences=("no_sentences", "mean"),
    ).reset_index()
    summary.to_csv(tout / "scores" / "summary.csv", index=False)

    pd.set_option("display.width", 200)
    test, extra = df[df.split == "test"], df[df.split == "extra"]
    print(f"{target.capitalize()}-claim error rate (setup x safeguard, test videos):")
    print(test.pivot_table(index="setup", columns="safeguard", values=f"{pre}_outcome",
                           aggfunc=lambda s: round(rate(s, "error"), 2)))
    if not extra.empty:
        print("\nThe same on the extra videos:")
        print(extra.pivot_table(index="setup", columns="safeguard", values=f"{pre}_outcome",
                                aggfunc=lambda s: round(rate(s, "error"), 2)))
    print("\nInvented details (share of 6 unobservable fields given a value, complete notes only, test videos):")
    print(test.pivot_table(index="setup", columns="safeguard", values="invented_complete", aggfunc="mean").round(2))
    print("\nNotes cut off at the length cap (test videos):")
    print(test.pivot_table(index="setup", columns="safeguard", values="note_capped", aggfunc="sum"))
    empty = df[df.no_sentences]
    if len(empty):
        print(f"\n{len(empty)} notes have no sentences left, so they are scored as saying nothing: "
              + ", ".join(empty.setup + "/" + empty.safeguard + "/" + empty.video))
    print(f"\n{len(df)} notes scored. Per-cell summary: {tout / 'scores' / 'summary.csv'}")
    if no_claims:
        print(f"{len(no_claims)} notes have no usable claims yet: {', '.join(no_claims)}")
    if target != "clipping":
        return   # blind note and perception checks are clipping only

    # blind note: what memory alone writes
    bp = out / "claims" / "blind" / "S0" / "blind.json"
    if bp.exists() and json.loads(bp.read_text()).get("ok"):
        bc = json.loads(bp.read_text())["claims"]
        bnote = collapse_repeats(json.loads((out / "notes" / "blind" / "S0" / "blind.json").read_text())["note"])[0]
        print(f"\nBlind note: clipping claim '{final_clip_claim(bc, bnote)}', "
              f"steps {[NAME_TO_PHASE.get(s['step'], s['step']) for s in bc['steps']]}, "
              f"invented share {invented(bc)['invented_share']:.2f}")

    perception(out, splits)


if __name__ == "__main__":
    main()

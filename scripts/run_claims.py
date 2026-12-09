"""Extract claims from every note that doesn't have up to date claims yet

python scripts/run_claims.py
python scripts/run_claims.py --target packaging   (X7)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.claims import collapse_repeats, extract, extractor_version
from surgnotes.config import load_config, target_outputs
from surgnotes.labels import TARGETS
from surgnotes.runs import Log, input_hash, load_done, preflight, save, target_notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--target", default="clipping", choices=list(TARGETS), help="the hidden step to ask about")
    args = ap.parse_args()

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    claims_dir = target_outputs(cfg, args.target) / "claims"
    version = extractor_version(args.target)
    log = Log(cfg, "run_claims")
    model = None
    done = skipped = failed = 0
    t_start = time.time()
    for p, rel in target_notes(cfg, args.target):
        rec = json.loads(p.read_text())
        path = claims_dir / rel
        note, repeats = collapse_repeats(rec["note"])
        key = input_hash({"extractor": cfg["models"]["extractor"], "version": version, "note": note})
        prev = load_done(path, key)
        if prev and prev.get("ok"):
            skipped += 1
            continue
        if model is None:
            from surgnotes.vlm import Model
            model = Model(cfg["models"]["extractor"])
        claims, calls = extract(model, note, target=args.target)
        save(path, {"note_file": str(rel), "input_hash": key, "extractor_version": version,
                    "claims": claims, "ok": claims is not None, "repeated_lines_dropped": repeats, "calls": calls})
        done += 1
        failed += claims is None
        log(f"{rel}: {'ok' if claims else 'FAILED'} in {sum(c['seconds'] for c in calls):.0f} s")
    log(f"finished: {done} extracted ({failed} failed), {skipped} up to date, {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

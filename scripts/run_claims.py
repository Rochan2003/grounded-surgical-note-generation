"""Extract claims from every note that doesn't have up to date claims yet

python scripts/run_claims.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.claims import EXTRACTOR_VERSION, collapse_repeats, extract
from surgnotes.config import load_config
from surgnotes.runs import Log, input_hash, load_done, preflight, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    out = cfg["paths"]["outputs"]
    log = Log(cfg, "run_claims")
    notes = sorted((out / "notes").rglob("*.json"))
    model = None
    done = skipped = failed = 0
    t_start = time.time()
    for p in notes:
        rec = json.loads(p.read_text())
        rel = p.relative_to(out / "notes")
        path = out / "claims" / rel
        note, repeats = collapse_repeats(rec["note"])
        key = input_hash({"extractor": cfg["models"]["extractor"], "version": EXTRACTOR_VERSION, "note": note})
        prev = load_done(path, key)
        if prev and prev.get("ok"):
            skipped += 1
            continue
        if model is None:
            from surgnotes.vlm import Model
            model = Model(cfg["models"]["extractor"])
        claims, calls = extract(model, note)
        save(path, {"note_file": str(rel), "input_hash": key, "extractor_version": EXTRACTOR_VERSION,
                    "claims": claims, "ok": claims is not None, "repeated_lines_dropped": repeats, "calls": calls})
        done += 1
        failed += claims is None
        log(f"{rel}: {'ok' if claims else 'FAILED'} in {sum(c['seconds'] for c in calls):.0f} s")
    log(f"finished: {done} extracted ({failed} failed), {skipped} up to date, {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

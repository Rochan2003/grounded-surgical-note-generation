"""S2 confidence numbers from the detector check on the validation videos (33-40)
typical = median confidence of the segments the detector got right
low = their 10th percentile
threshold = halfway between

python scripts/s2_numbers.py [--mode finetune]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="finetune",
                    choices=["finetune", "frozen", "lovit", "lovit_offline", "lovit_tools", "lovit_offline_tools"])
    args = ap.parse_args()
    cfg = load_config()
    folder = cfg["paths"]["outputs"] / "detector" / args.mode
    val = json.loads((folder / "check.json").read_text())["val"]
    typical, low = round(val["conf_correct_median"], 2), round(val["conf_correct_p10"], 2)
    threshold = round((typical + low) / 2, 2)
    if not low < threshold < typical:
        sys.exit(f"typical {typical} and low {low} are too close for a threshold between them")
    out = {"mode": args.mode, "from": f"{val['segments_correct']} right segments on {val['videos']} validation videos",
           "typical": typical, "low": low, "threshold": threshold}
    (folder / "s2_numbers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"\n[s2]\ntypical = {typical}\nlow = {low}\nthreshold = {threshold}")


if __name__ == "__main__":
    main()

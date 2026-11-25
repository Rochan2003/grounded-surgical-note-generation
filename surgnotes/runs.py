"""Helpers for the run scripts: input hashes, atomic saves, power and disk checks, logs"""
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def input_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def load_done(path, key):
    """Saved output if it exists and was made from the same inputs"""
    path = Path(path)
    if path.exists():
        rec = json.loads(path.read_text())
        if rec.get("input_hash") == key:
            return rec
    return None


def save(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, path)


def on_ac_power():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in out or "AC attached" in out


def preflight(cfg, allow_battery=False, min_free_gb=5):
    if not on_ac_power():
        if not (allow_battery or cfg.get("runs", {}).get("battery_ok", False)):
            raise SystemExit("The Mac is on battery. Plug it in, or pass --allow-battery for a short run.")
        print("Note: running on battery.", flush=True)
    free = shutil.disk_usage(cfg["paths"]["outputs"].parent).free / 1e9
    if free < min_free_gb:
        raise SystemExit(f"Only {free:.1f} GB free; need at least {min_free_gb} GB.")


class Log:
    def __init__(self, cfg, name):
        d = cfg["paths"]["outputs"] / "logs"
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"

    def __call__(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")

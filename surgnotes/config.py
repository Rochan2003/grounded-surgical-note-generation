import os
import tomllib
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = path or os.environ.get("SURGNOTES_CONFIG")
    path = Path(path) if path else CODE_DIR / "config.toml"
    if not path.is_absolute() and not path.exists():
        path = CODE_DIR / path   # a bare file name means the one in code/
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    if "base" in cfg:
        # override file: load the base config and replace the keys it sets
        with open(path.parent / cfg.pop("base"), "rb") as f:
            merged = tomllib.load(f)
        for key, value in cfg.items():
            if isinstance(value, dict):
                merged.setdefault(key, {}).update(value)
            else:
                merged[key] = value
        cfg = merged
    # turn every path into an absolute Path
    for key, value in cfg["paths"].items():
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = (path.parent / p).resolve()
        cfg["paths"][key] = p
    return cfg


def target_outputs(cfg, target="clipping"):
    """Output folder for a hidden step: outputs/ for clipping, outputs/targets/<name>/ for X7"""
    out = cfg["paths"]["outputs"]
    return out if target == "clipping" else out / "targets" / target

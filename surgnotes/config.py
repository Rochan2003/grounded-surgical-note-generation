import tomllib
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else CODE_DIR / "config.toml"
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    # turn every path into an absolute Path
    for key, value in cfg["paths"].items():
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = (path.parent / p).resolve()
        cfg["paths"][key] = p
    return cfg

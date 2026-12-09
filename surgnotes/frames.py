import json
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .labels import TOOLS, video_name


def phase_aware_pick(segments, n=32, min_per=4):
    """At least min_per frames in every phase present, the rest split by phase length"""
    lengths = {s["phase"]: s["end_frame"] - s["start_frame"] + 1 for s in segments}
    phases = [s["phase"] for s in segments]
    counts = {p: min_per for p in phases}
    extra = n - min_per * len(phases)
    total = sum(lengths.values())
    shares = {p: extra * lengths[p] / total for p in phases}
    for p in phases:
        counts[p] += int(shares[p])
    left = n - sum(counts.values())
    by_remainder = sorted(phases, key=lambda p: shares[p] - int(shares[p]), reverse=True)
    for p in by_remainder[:left]:
        counts[p] += 1
    picked = []
    for s in segments:
        k = counts[s["phase"]]
        span = s["end_frame"] - s["start_frame"] + 1
        for i in range(k):
            picked.append((s["start_frame"] + int((i + 0.5) / k * span), s["phase"]))
    return sorted(picked)


def uniform_pick(segments, n=32):
    """n evenly spaced frames over the whole video"""
    n_frames = segments[-1]["end_frame"] + 1
    picked = []
    for i in range(n):
        f = int((i + 0.5) / n * n_frames)
        phase = next(s["phase"] for s in segments if s["start_frame"] <= f <= s["end_frame"])
        picked.append((f, phase))
    return picked


@contextmanager
def unpacked_video(z, v, temp_dir):
    """Copy one video out of the zip into a temp file that is removed afterwards"""
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    size = z.getinfo(f"videos/{video_name(v)}.mp4").file_size
    free = shutil.disk_usage(temp_dir).free
    if free < size + 3e9:
        raise RuntimeError(f"not enough space to unpack {video_name(v)}: "
                           f"{size / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
    with tempfile.NamedTemporaryFile(dir=temp_dir, suffix=".mp4") as tmp:
        with z.open(f"videos/{video_name(v)}.mp4") as src:
            shutil.copyfileobj(src, tmp, 16 * 1024 * 1024)
        tmp.flush()
        yield tmp.name


def grab_frames(video_path, picked, out_dir, width=448, fps=25):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for k, (f, phase) in enumerate(picked):
        path = out_dir / f"{k:02d}.jpg"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{f / fps:.3f}", "-i", str(video_path),
             "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "2", str(path)],
            check=True,
        )
        log.append({"k": k, "frame": f, "time": round(f / fps, 2), "phase": phase, "file": str(path)})
    return log


def extract_1fps(z, v, phases, tools, out_dir, temp_dir, size=224, step=25):
    """One frame per second with phase and tool labels, for the detector.
    index.csv is written last so an interrupted video gets redone"""
    out_dir = Path(out_dir)
    index = out_dir / "index.csv"
    if index.exists():
        return sum(1 for _ in open(index)) - 1
    out_dir.mkdir(parents=True, exist_ok=True)
    n_labelled = (len(phases) + step - 1) // step
    with unpacked_video(z, v, temp_dir) as video:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-hwaccel", "videotoolbox", "-i", video,
             "-vf", f"select=not(mod(n\\,{step})),scale={size}:{size}", "-fps_mode", "vfr",
             "-frames:v", str(n_labelled), "-q:v", "3", "-start_number", "0", str(out_dir / "%05d.jpg")],
            check=True,
        )
    n = min(len(list(out_dir.glob("*.jpg"))), n_labelled)
    tool_at = dict(tools)
    tmp = index.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write("file,frame,second,phase," + ",".join(TOOLS) + "\n")
        for k in range(n):
            frame = k * step
            on = tool_at.get(frame, {})
            f.write(f"{k:05d}.jpg,{frame},{k},{phases[frame]}," + ",".join(str(on.get(t, 0)) for t in TOOLS) + "\n")
    tmp.replace(index)
    return n


# X1 frame budgets (frames, width), n32w448 is the main sample
BUDGETS = [(8, 448), (16, 448), (64, 448), (8, 224), (16, 224), (32, 224), (64, 224)]


def budget_name(n, width):
    return f"n{n}w{width}"


def extract_budget_frames(z, v, sheet, cfg):
    """Add the X1 frame-budget samples to a video's frame log"""
    root = cfg["paths"]["data"] / "frames" / video_name(v)
    log_path = root / "frames.json"
    log = json.loads(log_path.read_text())
    todo = [(n, w) for n, w in BUDGETS if budget_name(n, w) not in log]
    if not todo:
        return log
    segs = sheet["segments"]
    n_phases = len({s["phase"] for s in segs})
    with unpacked_video(z, v, cfg["paths"]["temp"]) as video:
        for n, w in todo:
            picked = phase_aware_pick(segs, n, min(cfg["frames"]["min_per_phase"], n // n_phases))
            log[budget_name(n, w)] = grab_frames(video, picked, root / budget_name(n, w), w, cfg["frames"]["fps"])
    tmp = log_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(log, indent=1))
    tmp.replace(log_path)
    return log


def extract_video_frames(z, v, sheet, cfg):
    """Phase-aware and uniform samples for one video, plus their frame logs"""
    fc = cfg["frames"]
    root = cfg["paths"]["data"] / "frames" / video_name(v)
    settings = {"n": fc["n_frames"], "min_per_phase": fc["min_per_phase"], "width": fc["width"]}
    log_path = root / "frames.json"
    if log_path.exists() and json.loads(log_path.read_text()).get("settings") == settings:
        return json.loads(log_path.read_text())
    segs = sheet["segments"]
    with unpacked_video(z, v, cfg["paths"]["temp"]) as video:
        phase_log = grab_frames(video, phase_aware_pick(segs, fc["n_frames"], fc["min_per_phase"]),
                                root / "phase", fc["width"], fc["fps"])
        uniform_log = grab_frames(video, uniform_pick(segs, fc["n_frames"]),
                                  root / "uniform", fc["width"], fc["fps"])
    out = {"video": video_name(v), "settings": settings, "phase": phase_log, "uniform": uniform_log}
    log_path.write_text(json.dumps(out, indent=1))
    return out

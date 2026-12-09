import random
import zipfile

PHASES = [
    "Preparation",
    "CalotTriangleDissection",
    "ClippingCutting",
    "GallbladderDissection",
    "GallbladderPackaging",
    "CleaningCoagulation",
    "GallbladderRetraction",
]
PHASE_NAMES = {
    "Preparation": "Preparation",
    "CalotTriangleDissection": "Calot triangle dissection",
    "ClippingCutting": "Clipping and cutting",
    "GallbladderDissection": "Gallbladder dissection",
    "GallbladderPackaging": "Gallbladder packaging",
    "CleaningCoagulation": "Cleaning and coagulation",
    "GallbladderRetraction": "Gallbladder retraction",
}
TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]
CLIP = "ClippingCutting"
# steps that can be hidden (clipping in the main study, the other two for X7)
TARGETS = {"clipping": CLIP, "packaging": "GallbladderPackaging", "cleaning": "CleaningCoagulation"}


def video_name(v):
    return f"video{int(v):02d}"


def open_zip(cfg):
    return zipfile.ZipFile(cfg["paths"]["zip"])


def read_phases(z, v):
    """One phase label per frame (25 fps)"""
    text = z.read(f"phase_annotations/{video_name(v)}-phase.txt").decode()
    rows = text.strip().splitlines()[1:]
    return [r.split("\t")[1] for r in rows]


def read_tools(z, v):
    """Tool presence once per second: list of (frame, {tool: 0/1})"""
    text = z.read(f"tool_annotations/{video_name(v)}-tool.txt").decode()
    rows = text.strip().splitlines()[1:]
    out = []
    for r in rows:
        parts = r.split("\t")
        out.append((int(parts[0]), {t: int(x) for t, x in zip(TOOLS, parts[1:])}))
    return out


def make_segments(phases, fps=25):
    """Merge per-frame labels into contiguous segments"""
    segs = []
    for i, ph in enumerate(phases):
        if segs and segs[-1]["phase"] == ph:
            segs[-1]["end_frame"] = i
        else:
            segs.append({"phase": ph, "start_frame": i, "end_frame": i})
    for s in segs:
        s["start"] = s["start_frame"] / fps
        s["end"] = (s["end_frame"] + 1) / fps
    return segs


def tools_at(tools, frame):
    """Tool labels for the nearest labelled second at or before a frame"""
    best = tools[0][1]
    for f, t in tools:
        if f > frame:
            break
        best = t
    return best


def fact_sheet(z, v, fps=25):
    phases = read_phases(z, v)
    tools = read_tools(z, v)
    segs = make_segments(phases, fps)
    per_phase = {}
    for s in segs:
        used = set()
        for f, t in tools:
            if s["start_frame"] <= f <= s["end_frame"]:
                used |= {name for name, on in t.items() if on}
        per_phase[s["phase"]] = sorted(used, key=TOOLS.index)
    clip = [s for s in segs if s["phase"] == CLIP]
    return {
        "video": video_name(v),
        "n_frames": len(phases),
        "duration": len(phases) / fps,
        "segments": segs,
        "order": [s["phase"] for s in segs],
        "tools_per_phase": per_phase,
        "tools_used": sorted({t for ts in per_phase.values() for t in ts}, key=TOOLS.index),
        "clipping": {"start": clip[0]["start"], "end": clip[-1]["end"]} if clip else None,
    }


def step_span(sheet, phase):
    """Start and end of a step (None if the video doesn't have it)"""
    segs = [s for s in sheet["segments"] if s["phase"] == phase]
    if not segs:
        return None
    if len(segs) > 1:
        raise ValueError(f"{sheet['video']}: {phase} comes in {len(segs)} pieces")
    return {"start": segs[0]["start"], "end": segs[0]["end"]}


def pick_test_videos(cfg):
    """Seed 42 shuffle of the test pool: first n_test are the test set, next n_extra the extra videos"""
    lo, hi = cfg["split"]["test_pool"]
    pool = list(range(lo, hi + 1))
    order = random.Random(cfg["seed"]).sample(pool, len(pool))
    n, extra = cfg["split"]["n_test"], cfg["split"]["n_extra"]
    return sorted(order[:n]), sorted(order[n:n + extra])

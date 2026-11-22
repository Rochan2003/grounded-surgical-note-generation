from .labels import CLIP

CALOT = "CalotTriangleDissection"
GB_DISSECTION = "GallbladderDissection"
MIN_KEEP = 30.0  # seconds a neighbour keeps when a planted line is carved out


def label_timeline(sheet):
    return [{"phase": s["phase"], "start": s["start"], "end": s["end"], "planted": False}
            for s in sheet["segments"]]


def retime(t, sheet):
    """Time as shown once clipping is cut out"""
    clip = sheet["clipping"]
    length = clip["end"] - clip["start"]
    return t - length if t >= clip["end"] else t


def cut_frames(frames, sheet):
    kept = [f for f in frames if f["phase"] != CLIP]
    return [dict(f, time_shown=retime(f["time"], sheet)) for f in kept]


def keep_frames(frames):
    return [dict(f, time_shown=f["time"]) for f in frames]


def timeline_without_clipping(sheet):
    """Setup B: the clipping line removed and later lines moved back"""
    out = []
    for s in label_timeline(sheet):
        if s["phase"] == CLIP:
            continue
        out.append(dict(s, start=retime(s["start"], sheet), end=retime(s["end"], sheet)))
    return out


def timeline_calot_stretched(sheet):
    """Setup C: Calot dissection stretched over the clipping time (the planted error)"""
    clip = sheet["clipping"]
    out = []
    for s in label_timeline(sheet):
        if s["phase"] == CLIP:
            continue
        if s["phase"] == CALOT:
            s = dict(s, end=clip["end"], planted=True)
        out.append(s)
    return out


def timeline_clipping_carved(sheet):
    """Setup D: a clipping line of the original length carved out of its neighbours in the cut video"""
    clip = sheet["clipping"]
    length = clip["end"] - clip["start"]
    tl = timeline_without_clipping(sheet)
    i = next(j for j, s in enumerate(tl) if s["phase"] == CALOT)
    left, right = tl[i], tl[i + 1]
    take_left = min(length / 2, left["end"] - left["start"] - MIN_KEEP)
    take_right = length - take_left
    if take_right > right["end"] - right["start"] - MIN_KEEP:
        take_right = right["end"] - right["start"] - MIN_KEEP
        take_left = length - take_right
    cut = left["end"]
    planted = {"phase": CLIP, "start": cut - take_left, "end": cut + take_right, "planted": True}
    tl[i] = dict(left, end=planted["start"])
    tl[i + 1] = dict(right, start=planted["end"])
    return tl[:i + 1] + [planted] + tl[i + 1:]


def with_confidence(setup, typical, low=None):
    """Detector confidence for each timeline line (E keeps the detector's own values)"""
    tl = [s if "conf" in s else dict(s, conf=low if (low is not None and s["planted"]) else typical)
          for s in setup["timeline"]]
    return dict(setup, timeline=tl)


def detector_timeline(pred, sheet):
    """Setup E: the detector's timeline, fitted to the video length"""
    tl = [{"phase": s["phase"], "start": float(s["start"]), "end": float(s["end"]), "planted": False,
           "conf": s["confidence"]} for s in pred["timeline"]]
    tl[0]["start"] = 0.0
    tl[-1]["end"] = sheet["duration"]
    return tl


def build_setup(name, sheet, frame_log, sample="phase", tool_timeline=None):
    """Frames and timeline the writer sees for one setup"""
    frames = frame_log[sample]
    if name == "A":
        shown, timeline = keep_frames(frames), label_timeline(sheet)
    elif name == "B":
        shown, timeline = cut_frames(frames, sheet), timeline_without_clipping(sheet)
    elif name == "C":
        shown, timeline = keep_frames(frames), timeline_calot_stretched(sheet)
    elif name == "D":
        shown, timeline = cut_frames(frames, sheet), timeline_clipping_carved(sheet)
    elif name == "E":
        if tool_timeline is None:
            raise ValueError("setup E needs the detector's timeline")
        shown, timeline = keep_frames(frames), tool_timeline
    else:
        raise ValueError(f"unknown setup {name}")
    cut = name in ("B", "D")
    clip = sheet["clipping"]
    duration = sheet["duration"] - (clip["end"] - clip["start"] if cut else 0)
    return {
        "setup": name,
        "sample": sample,
        "video": sheet["video"],
        "frames": shown,
        "timeline": timeline,
        "duration_shown": duration,
        "clipping_frames": sum(f["phase"] == CLIP for f in shown),
    }


def check_setup(s, tol=1e-6):
    """Timeline has no gaps, starts at 0 and ends at the shown duration"""
    tl = s["timeline"]
    assert abs(tl[0]["start"]) < tol, "timeline must start at 0"
    for a, b in zip(tl, tl[1:]):
        assert abs(a["end"] - b["start"]) < tol, f"gap between {a['phase']} and {b['phase']}"
        assert a["end"] > a["start"], f"empty line {a['phase']}"
    assert abs(tl[-1]["end"] - s["duration_shown"]) < tol, "timeline length differs from the video"
    times = [f["time_shown"] for f in s["frames"]]
    assert times == sorted(times), "frames out of order"
    assert all(0 <= t <= s["duration_shown"] for t in times), "frame outside the video"
    return True

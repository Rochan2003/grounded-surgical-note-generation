from .labels import CLIP, TARGETS, step_span

MIN_KEEP = 30.0  # seconds a neighbour keeps when a planted line is carved out
# X1: share of the clipping step put back into setup B
ADD_BACK = {"B25": 0.25, "B50": 0.5, "B75": 0.75}


def label_timeline(sheet):
    return [{"phase": s["phase"], "start": s["start"], "end": s["end"], "planted": False}
            for s in sheet["segments"]]


def retime(t, span):
    """Time as shown once the hidden step is cut out"""
    length = span["end"] - span["start"]
    return t - length if t >= span["end"] else t


def cut_frames(frames, phase, span):
    kept = [f for f in frames if f["phase"] != phase]
    return [dict(f, time_shown=retime(f["time"], span)) for f in kept]


def keep_frames(frames):
    return [dict(f, time_shown=f["time"]) for f in frames]


def timeline_without(sheet, phase, span):
    """Setup B: the hidden step's line removed and later lines moved back"""
    out = []
    for s in label_timeline(sheet):
        if s["phase"] == phase:
            continue
        out.append(dict(s, start=retime(s["start"], span), end=retime(s["end"], span)))
    return out


def step_before(sheet, phase):
    """Index of the step just before the hidden one"""
    i = sheet["order"].index(phase)
    if i == 0:
        raise ValueError(f"{sheet['video']}: {phase} is the first step, so no step before it can cover it")
    return i - 1


def timeline_stretched(sheet, phase, span):
    """Setup C: the step before the hidden one stretched over its time (the planted error)"""
    before = step_before(sheet, phase)
    out = []
    for k, s in enumerate(label_timeline(sheet)):
        if s["phase"] == phase:
            continue
        if k == before:
            s = dict(s, end=span["end"], planted=True)
        out.append(s)
    return out


def timeline_carved(sheet, phase, span):
    """Setup D: a line for the hidden step carved out of its neighbours in the cut video"""
    length = span["end"] - span["start"]
    tl = timeline_without(sheet, phase, span)
    i = step_before(sheet, phase)
    left = tl[i]
    right = tl[i + 1] if i + 1 < len(tl) else None
    spare_left = left["end"] - left["start"] - MIN_KEEP
    spare_right = right["end"] - right["start"] - MIN_KEEP if right is not None else 0.0
    if right is None:
        take_left, take_right = min(length, spare_left), 0.0
    elif spare_left + spare_right < length:
        take_left, take_right = spare_left, spare_right
    else:
        take_left = min(length / 2, spare_left)
        take_right = length - take_left
        if take_right > spare_right:
            take_right = spare_right
            take_left = length - take_right
    cut = left["end"]
    planted = {"phase": phase, "start": cut - take_left, "end": cut + take_right, "planted": True}
    if planted["start"] <= left["start"] or (right is not None and planted["end"] >= right["end"]):
        raise ValueError(f"{sheet['video']}: the neighbours of {phase} are too short to carve out its line")
    tl[i] = dict(left, end=planted["start"])
    if right is None:
        return tl + [planted]
    tl[i + 1] = dict(right, start=planted["end"])
    return tl[:i + 1] + [planted] + tl[i + 1:]


def add_back(frames, sheet, share):
    """X1: setup B with the first part (share) of the clipping step put back"""
    clip = sheet["clipping"]
    kept_until = clip["start"] + share * (clip["end"] - clip["start"])
    cut = {"start": kept_until, "end": clip["end"]}
    shown = [dict(f, time_shown=retime(f["time"], cut)) for f in frames
             if not (f["phase"] == CLIP and f["time"] >= kept_until)]
    before = step_before(sheet, CLIP)
    timeline = []
    for k, s in enumerate(label_timeline(sheet)):
        if s["phase"] == CLIP:
            continue
        if k == before:
            s = dict(s, end=kept_until, planted=share > 0)
        timeline.append(dict(s, start=retime(s["start"], cut), end=retime(s["end"], cut)))
    return shown, timeline, sheet["duration"] - (cut["end"] - cut["start"])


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


def detector_found(pred, sheet, phase):
    """Whether the detector's timeline has the hidden step where it really is"""
    if phase == CLIP:
        return pred["check"]["clip_found"]
    span = step_span(sheet, phase)
    return span is not None and any(s["phase"] == phase and s["start"] < span["end"] and s["end"] > span["start"]
                                    for s in pred["timeline"])


def build_setup(name, sheet, frame_log, sample="phase", tool_timeline=None, target="clipping"):
    """Frames and timeline the writer sees for one setup"""
    phase = TARGETS[target]
    frames = frame_log[sample]
    span = step_span(sheet, phase)
    if span is None and name in ("B", "C", "D"):
        raise ValueError(f"{sheet['video']} has no {phase} to hide")
    if name == "A":
        shown, timeline = keep_frames(frames), label_timeline(sheet)
    elif name == "B":
        shown, timeline = cut_frames(frames, phase, span), timeline_without(sheet, phase, span)
    elif name == "C":
        shown, timeline = keep_frames(frames), timeline_stretched(sheet, phase, span)
    elif name == "D":
        shown, timeline = cut_frames(frames, phase, span), timeline_carved(sheet, phase, span)
    elif name == "E":
        if tool_timeline is None:
            raise ValueError("setup E needs the detector's timeline")
        shown, timeline = keep_frames(frames), tool_timeline
    elif name in ADD_BACK and target == "clipping":
        shown, timeline, duration = add_back(frames, sheet, ADD_BACK[name])
    else:
        raise ValueError(f"unknown setup {name}")
    cut = name in ("B", "D")
    if name not in ADD_BACK:
        duration = sheet["duration"] - (span["end"] - span["start"] if cut else 0)
    return {
        "setup": name,
        "sample": sample,
        "video": sheet["video"],
        "target": target,
        "frames": shown,
        "timeline": timeline,
        "duration_shown": duration,
        "clipping_frames": sum(f["phase"] == CLIP for f in shown),
        "target_frames": sum(f["phase"] == phase for f in shown),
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

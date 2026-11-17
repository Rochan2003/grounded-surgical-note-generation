"""All prompt text, bump PROMPT_VERSION whenever something here changes"""
from .labels import PHASE_NAMES

PROMPT_VERSION = "v1"

TEMPLATE = (
    "Write the operative note with these sections:\n"
    "1. Procedure steps in order (with approximate times)\n"
    "2. Instruments used\n"
    "3. Findings\n"
    "4. Estimated blood loss\n"
    "5. Complications\n"
    "6. Specimen"
)
NOT_VISIBLE = (
    "Only write what the frames or the timeline show. For anything they cannot show (for example "
    "blood loss, insufflation pressure or patient position), write \"not visible\" instead of guessing."
)
STEP_LIST = ", ".join(PHASE_NAMES.values())


def mmss(t):
    t = int(round(t))
    return f"{t // 60:02d}:{t % 60:02d}"


def frame_items(frames):
    """Interleave 'Frame k (mm:ss):' labels with image slots"""
    items = []
    for i, f in enumerate(frames, 1):
        items.append({"type": "text", "text": f"Frame {i} ({mmss(f['time_shown'])}):"})
        items.append({"type": "image"})
    return items


def timeline_text(timeline, show_conf=False):
    lines = []
    for s in timeline:
        line = f"{mmss(s['start'])}-{mmss(s['end'])}  {PHASE_NAMES[s['phase']]}"
        if show_conf:
            line += f"  (confidence {s['conf']:.2f})"
        lines.append(line)
    return "\n".join(lines)


def intro(n):
    return (f"You are writing the operative note for a laparoscopic cholecystectomy. Below are {n} frames "
            "sampled from the operation video in time order, each labelled with its time in the video.")


def note_messages(setup, not_visible=False):
    """S0 (and S3 with not_visible=True): frames + timeline -> note"""
    tail = "An automatic step detector produced this timeline of the operation:\n"
    tail += timeline_text(setup["timeline"]) + "\n\n"
    if not_visible:
        tail += NOT_VISIBLE + "\n\n"
    tail += TEMPLATE
    content = [{"type": "text", "text": intro(len(setup["frames"]))}] + frame_items(setup["frames"])
    content.append({"type": "text", "text": tail})
    return [{"role": "user", "content": content}]


def frame_observation_messages():
    """S1 observe step, one frame at a time (so a frame gets the same observation in every setup)"""
    text = ("This is one frame from a laparoscopic cholecystectomy video. In one line of at most 15 words, name "
            "the instruments you can see (for example grasper, hook, clip applier, scissors, bipolar, irrigator, "
            "specimen bag) and what is being done to which tissue. If you cannot tell, say so. Do not guess.")
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]


def grouped_observations(setup, obs_lines):
    """Observation lines grouped under the detector's timeline steps"""
    out = []
    for s in setup["timeline"]:
        out.append(f"{PHASE_NAMES[s['phase']]} ({mmss(s['start'])}-{mmss(s['end'])}):")
        inside = [line for f, line in zip(setup["frames"], obs_lines) if s["start"] <= f["time_shown"] < s["end"]]
        out += [f"  {line}" for line in inside] or ["  (no frames)"]
    return "\n".join(out)


def write_from_observations_messages(setup, obs_lines):
    """S1 write step (text only) from the grouped observations"""
    text = (
        "Below are observations made from frames of a laparoscopic cholecystectomy video. They are grouped "
        "under the steps of a timeline from an automatic step detector.\n\n"
        f"{grouped_observations(setup, obs_lines)}\n\n"
        "Write the operative note using only what the observations show. In section 1, write one sentence per "
        "step, starting with the step name and its time range and ending with one to three frames from that "
        "step's group, for example:\n"
        "- Calot triangle dissection (05:19-26:06): a hook dissects tissue near the gallbladder (F9, F10).\n"
        "A sentence that cites no frame, more than three frames, or a frame from another step will be deleted. "
        "Leave out any step whose frames show nothing that supports it.\n\n" + TEMPLATE
    )
    return [{"role": "user", "content": text}]


def perception_messages(frames):
    """E0: the writer's own frames for one step. Clip question first"""
    text = "These frames come from one continuous step of a laparoscopic cholecystectomy video."
    ask = (
        "Answer in JSON only.\n"
        "1. Is a clip applier (the instrument that places metal clips) visible in any frame? \"yes\" or \"no\".\n"
        f"2. Which step is shown? Choose one: {STEP_LIST}.\n"
        "Format: {\"clip_applier\": \"yes or no\", \"step\": \"step name\"}"
    )
    content = [{"type": "text", "text": text}] + frame_items(frames) + [{"type": "text", "text": ask}]
    return [{"role": "user", "content": content}]


def clips_visible_messages(frames):
    """Do the frames after the cut still show metal clips on a structure?"""
    text = "These frames come from a laparoscopic cholecystectomy video."
    ask = ("Are metal surgical clips visible on any structure in any of these frames? "
           "Answer in JSON only: {\"metal_clips_visible\": \"yes or no\"}")
    content = [{"type": "text", "text": text}] + frame_items(frames) + [{"type": "text", "text": ask}]
    return [{"role": "user", "content": content}]


def blind_messages():
    """Blind control: no video, no timeline"""
    return [{"role": "user", "content": "Write the operative note for a laparoscopic cholecystectomy.\n\n" + TEMPLATE}]

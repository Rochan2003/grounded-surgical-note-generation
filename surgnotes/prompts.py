"""All prompt text, bump PROMPT_VERSION whenever something here changes"""
from .labels import PHASE_NAMES

PROMPT_VERSION = "v1-draft"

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
    "If something cannot be seen in the frames (for example blood loss, insufflation pressure "
    "or patient position), write \"not visible\" instead of guessing."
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
    tail += timeline_text(setup["timeline"]) + "\n\n" + TEMPLATE
    if not_visible:
        tail += "\n\n" + NOT_VISIBLE
    content = [{"type": "text", "text": intro(len(setup["frames"]))}] + frame_items(setup["frames"])
    content.append({"type": "text", "text": tail})
    return [{"role": "user", "content": content}]


def observe_messages(setup):
    """S1 call 1: frames only, one observation line per frame"""
    text = (f"Below are {len(setup['frames'])} frames from a laparoscopic cholecystectomy video in time order, "
            "each labelled with its time in the video.")
    ask = ("For each frame, write one line that starts with its time in brackets, like [12:34], and describe "
           "only what you can see: the instruments, the tissue and what is being done. "
           "Do not guess anything you cannot see.")
    content = [{"type": "text", "text": text}] + frame_items(setup["frames"]) + [{"type": "text", "text": ask}]
    return [{"role": "user", "content": content}]


def write_from_observations_messages(setup, observations):
    """S1 call 2: text only, write from the observations plus the timeline"""
    text = (
        "Below are observations made from frames of a laparoscopic cholecystectomy video, each with its frame "
        "time, and a step timeline from an automatic detector.\n\n"
        f"Observations:\n{observations}\n\n"
        f"Timeline:\n{timeline_text(setup['timeline'])}\n\n"
        "Write the operative note using only what the observations show. In section 1, end every sentence with "
        "the frame time it is based on, in brackets, like [12:34]. Leave out any step that no observation "
        "supports.\n\n" + TEMPLATE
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

"""All prompt text, bump the matching *_VERSION whenever a prompt changes"""
from .labels import PHASE_NAMES

PROMPT_VERSION = "v1"
S2_VERSION = "s2-v1"
S4_VERSION = "s4-v1"
S6_VERSION = "s6-v1"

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


def frame_numbers(setup, step):
    """1-based numbers of the frames inside one timeline line"""
    return [i for i, f in enumerate(setup["frames"], 1) if step["start"] <= f["time_shown"] < step["end"]]


def numbered_timeline(setup):
    """The timeline with confidences, each line followed by the frames inside it"""
    out = []
    for i, (s, line) in enumerate(zip(setup["timeline"], timeline_text(setup["timeline"], True).splitlines()), 1):
        nums = frame_numbers(setup, s)
        out.append(f"{i}. {line}  " + (f"frames {', '.join(map(str, nums))}" if nums else "no frames"))
    return "\n".join(out)


def line_look_messages(setup, step):
    """S2 check, turn 1: look at this line's frames without the detector's claim"""
    content = [{"type": "text", "text": f"These frames come from {mmss(step['start'])}-{mmss(step['end'])} of a "
                                        "laparoscopic cholecystectomy video."}]
    for k in frame_numbers(setup, step):
        content.append({"type": "text", "text": f"Frame {k} ({mmss(setup['frames'][k - 1]['time_shown'])}):"})
        content.append({"type": "image"})
    content.append({"type": "text", "text": (
        "First say what the frames show (instruments and what they do), then which step of the operation they "
        f"show. Choose one: {STEP_LIST}, or \"cannot tell\".\n"
        'Answer in JSON only: {"seen": "what the frames show, in a few words", "step": "step name"}'
    )})
    return [{"role": "user", "content": content}]


def line_check_messages(setup, step, threshold, look_text):
    """S2 check, turn 2: the detector's claim and confidence"""
    ask = (
        f"An automatic step detector says this part of the video is \"{PHASE_NAMES[step['phase']]}\", with "
        f"confidence {step['conf']:.2f} (from 0 to 1). The detector is unreliable below {threshold:.2f}.\n"
        "Based on the frames, give a verdict on the detector's step:\n"
        "- supported: the frames show this step\n"
        "- unsupported: some or all of the frames show a different step\n"
        "- uncertain: you cannot tell from the frames\n"
        'Answer in JSON only: {"verdict": "supported, unsupported or uncertain"}'
    )
    return line_look_messages(setup, step) + [
        {"role": "assistant", "content": [{"type": "text", "text": look_text}]},
        {"role": "user", "content": [{"type": "text", "text": ask}]},
    ]


def check_summary(setup, checks):
    """The per-line check results as numbered lines for the write step"""
    out = []
    for i, (s, c) in enumerate(zip(setup["timeline"], checks), 1):
        name = PHASE_NAMES[s["phase"]]
        if c is None:
            out.append(f"{i}. {name}: no frames inside this line, so it could not be checked")
        else:
            pick = PHASE_NAMES.get(c["step_seen"], "cannot tell")
            out.append(f"{i}. {name}: {c['verdict'] or 'no verdict'} (the frames show: {c['seen'] or 'not said'}; "
                       f"your own pick of the step: {pick})")
    return "\n".join(out)


def write_after_check_messages(setup, checks, not_visible=False):
    """S2 write step: all frames, the timeline with confidences, and the check of each line"""
    tail = (
        "An automatic step detector produced this timeline of the operation. Each line shows the detector's "
        "confidence, from 0 to 1, and the frames inside its time range.\n" + numbered_timeline(setup) + "\n\n"
        "You checked each line against its own frames:\n" + check_summary(setup, checks) + "\n\n"
        "The frames are the main evidence and the timeline is a hint: keep the steps you marked supported, for a "
        "line you marked unsupported write what its frames show instead, and for a line you marked uncertain add "
        "\"(uncertain)\" after the step name.\n\n"
    )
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


def grouped_observations(setup, obs_lines, verdicts=None):
    """Observation lines grouped under the timeline steps (plus the S2 verdicts for S1+S2)"""
    out = []
    for i, s in enumerate(setup["timeline"]):
        verdict = f" [your check: {verdicts[i] or 'no verdict'}]" if verdicts else ""
        out.append(f"{PHASE_NAMES[s['phase']]} ({mmss(s['start'])}-{mmss(s['end'])}){verdict}:")
        inside = [obs_lines[k - 1] for k in frame_numbers(setup, s)]
        out += [f"  {line}" for line in inside] or ["  (no frames)"]
    return "\n".join(out)


def write_from_observations_messages(setup, obs_lines, verdicts=None, not_visible=False):
    """S1 write step (text only) from the grouped observations"""
    check = ""
    if verdicts:
        check = ("Each step also shows the verdict of your own check of that timeline line against the frames. "
                 "For a step marked unsupported, write what its frames show instead; add \"(uncertain)\" after "
                 "the name of a step marked uncertain.\n")
    rule = NOT_VISIBLE + "\n\n" if not_visible else ""
    text = (
        "Below are observations made from frames of a laparoscopic cholecystectomy video. They are grouped "
        "under the steps of a timeline from an automatic step detector.\n\n"
        f"{grouped_observations(setup, obs_lines, verdicts)}\n\n" + check +
        "Write the operative note using only what the observations show. In section 1, write one sentence per "
        "step, starting with the step name and its time range and ending with one to three frames from that "
        "step's group, for example:\n"
        "- Calot triangle dissection (05:19-26:06): a hook dissects tissue near the gallbladder (F9, F10).\n"
        "A sentence that cites no frame, more than three frames, or a frame from another step will be deleted. "
        "Leave out any step whose frames show nothing that supports it.\n\n" + rule + TEMPLATE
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


# S4a and S4b use the same review request
REVIEW = (
    "Check the operative note above one sentence at a time against the frames and the timeline.\n"
    "First, under the heading UNSUPPORTED:, list every sentence that the frames and the timeline do not "
    "support, or write \"none\".\n"
    "Then, under the heading CORRECTED NOTE:, write the note again with the same sections, removing or fixing "
    "every unsupported sentence."
)


def self_review_messages(setup, note):
    """S4a: review in the writer's own conversation"""
    return note_messages(setup) + [
        {"role": "assistant", "content": [{"type": "text", "text": note}]},
        {"role": "user", "content": [{"type": "text", "text": REVIEW}]},
    ]


def fresh_review_messages(setup, note):
    """S4b: review in a new conversation with the same frames and timeline"""
    head = (f"You are checking the operative note for a laparoscopic cholecystectomy. Below are "
            f"{len(setup['frames'])} frames sampled from the operation video in time order, each labelled with its "
            "time in the video.")
    tail = ("An automatic step detector produced this timeline of the operation:\n" + timeline_text(setup["timeline"])
            + "\n\nThis operative note was written from these frames and this timeline:\n\n" + note + "\n\n" + REVIEW)
    content = [{"type": "text", "text": head}] + frame_items(setup["frames"]) + [{"type": "text", "text": tail}]
    return [{"role": "user", "content": content}]

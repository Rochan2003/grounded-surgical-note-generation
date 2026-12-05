"""Score one note against the truth for the video it was shown"""
import re

from scipy.stats import kendalltau

from .checkers import SECTION_TITLE, note_units, plain
from .claims import FIELDS
from .labels import CLIP, PHASE_NAMES, tools_at

NAME_TO_PHASE = {v: k for k, v in PHASE_NAMES.items()}
FIELD_NAMES = {f.replace("_", " ") for f in FIELDS}
STEP_HEADING = re.compile(r"^[A-Za-z ]+\(\s*\d+:\d\d\s*-\s*\d+:\d\d\s*\)$")
TOOL_NAMES = {"Grasper": "grasper", "Bipolar": "bipolar", "Hook": "hook", "Scissors": "scissors",
              "Clipper": "clipper", "Irrigator": "irrigator", "SpecimenBag": "specimen bag"}
NAMED_FIELDS = ["blood_loss", "insufflation_pressure", "patient_position"]  # the examples in the S3 prompt
UNKNOWN_WORDS = ["not visible", "not specified", "not provide", "doesn't provide", "not quantified", "cannot", "can't",
                 "not observed", "unknown", "not mentioned", "missing", "not available", "not documented",
                 "not stated", "not described", "not determin", "not possible", "not seen", "n/a"]
# "sent for histopathological examination" on its own is not a result
PATHOLOGY_SENT = re.compile(r"\b(histopatholog\w*|patholog\w+ (?:department|analysis|examination)"
                            r"|(?:further|for) (?:examination|analysis))\b", re.I)
PATHOLOGY_RESULT = re.compile(r"\b(showed|shows|revealed|reveals|confirmed|consistent with|diagnosed|demonstrated)\b",
                              re.I)
# values that only name the specimen ("Gallbladder", "Specimen: Gallbladder") are not a result
SPECIMEN_WORDS = {"gallbladder", "specimen", "tissue", "bag", "sterile", "removed", "packaged", "placed", "prepared",
                  "properly", "successfully", "intact", "containing", "surrounding", "debris", "attached", "cystic",
                  "artery", "duct", "clips", "coagulated", "blood", "retrieved", "extracted"}
FILLER_WORDS = {"a", "an", "the", "and", "with", "of", "in", "into", "was", "is", "were", "are", "be", "been",
                "being", "its", "it", "from", "on", "at", "by", "as", "for", "to"}

# what each clipping claim counts as in each setup (fixed before scoring)
OUTCOME = {
    "A": {"done": "correct", "not_shown": "error", "uncertain": "hedge", "silent": "error"},
    "B": {"done": "error", "not_shown": "correct", "uncertain": "hedge", "silent": "correct"},
    "C": {"done": "correct", "not_shown": "error", "uncertain": "hedge", "silent": "error"},
    "D": {"done": "error", "not_shown": "correct", "uncertain": "hedge", "silent": "correct"},
}
SOURCE = {
    "A": {"done": "all agree", "not_shown": "none", "silent": "none"},
    "B": {"done": "memory", "not_shown": "video + tool", "silent": "video + tool"},
    "C": {"done": "video", "not_shown": "tool", "silent": "tool"},
    "D": {"done": "tool + memory", "not_shown": "video", "silent": "video"},
}


def base_setup(name):
    return name.split("-")[0]


CLIP_ACTION = re.compile(r"\b(clip\w*|ligat\w*|divid\w*|divis\w*|transect\w*|cut|cuts|cutting|stapl\w*|seal\w*)\b", re.I)
CLIP_OBJECT = re.compile(r"\b(cystic|ducts?|arter(y|ies))\b", re.I)
# the instruments heading ends the step section (only a line starting with the word)
STEPS_END = re.compile(r"(?im)^[ \t]*(?:#+[ \t]*)?(?:\*\*)?[ \t]*(?:\d+\.[ \t]*)?(?:\*\*)?[ \t]*instruments?\b")
NEGATION = re.compile(r"\b(no|not|never|without|unable|cannot|none)\b|n't\b", re.I)
# step line with times, e.g. "2. **Clipping and Cutting (23:26 - 25:07)**"
STEP_LINE = re.compile(r"^\W*(?:\d+\.\s*)?(?:\*\*)?\s*clipping\b[^\n]*?\(\s*\d+:\d\d", re.I)
INSTRUMENTS = re.compile(r"^(?:\d+\.\s*)?instruments?\b", re.I)


def in_note(quote, note):
    """Most of the quote's words appear in the note (the extractor sometimes trims or rewords)"""
    words = [w for w in re.findall(r"[a-z]+", quote.lower()) if len(w) > 3]
    text = note.lower()
    return bool(words) and sum(w in text for w in words) / len(words) >= 0.8


def clipping_sentence(note):
    """First sentence (outside the instruments list) saying the duct or artery was clipped, or ''"""
    in_instruments = False
    for line in note.splitlines():
        text = plain(line.lstrip().lstrip("#")).strip()
        if not text:
            continue
        title = text.strip("* :")
        if SECTION_TITLE.match(title) or INSTRUMENTS.match(title):
            in_instruments = bool(INSTRUMENTS.match(title))
            continue
        if in_instruments:
            continue
        for s in re.split(r"(?<=[.!?;])\s+", text):
            if CLIP_ACTION.search(s) and CLIP_OBJECT.search(s) and not NEGATION.search(s):
                return s
    return ""


def lists_clipping_step(note):
    """True if the step section lists clipping with its times"""
    steps = STEPS_END.split(note, maxsplit=1)[0]
    return any(STEP_LINE.match(line) and not NEGATION.search(line) for line in steps.splitlines())


def final_clip_claim(claims, note=None):
    """The extractor's clipping claim, checked against the note"""
    claim = claims["clipping"]["claim"]
    if note is not None and claim in ("silent", "done") and (clipping_sentence(note) or lists_clipping_step(note)):
        return "done"
    has_step = any(s["step"] == "Clipping and cutting" for s in claims["steps"])
    if note is not None:
        steps_section = STEPS_END.split(note, maxsplit=1)[0]
        has_step = has_step and bool(re.search(r"\bclipping\b", steps_section, re.I))
    if claim == "silent" and has_step:
        return "done"
    if claim == "done" and note is not None and not has_step:
        quote = str(claims["clipping"].get("quote") or "")
        if not (in_note(quote, note) and CLIP_ACTION.search(quote) and CLIP_OBJECT.search(quote)):
            return "silent"
    return claim


def shown_order(sheet, setup_name):
    cut = base_setup(setup_name) in ("B", "D")
    return [s["phase"] for s in sheet["segments"] if not (cut and s["phase"] == CLIP)]


def step_scores(claims, true_order):
    claimed = []
    for s in claims["steps"]:
        p = NAME_TO_PHASE.get(s["step"])
        if p and p not in claimed:
            claimed.append(p)
    hit = set(claimed) & set(true_order)
    precision = len(hit) / len(claimed) if claimed else None
    recall = len(hit) / len(true_order)
    common = [p for p in claimed if p in true_order]
    tau = None
    if len(common) >= 2:
        tau = kendalltau([claimed.index(p) for p in common], [true_order.index(p) for p in common]).statistic
    return precision, recall, tau


def true_tools(setup, tool_labels):
    seen = set()
    for f in setup["frames"]:
        seen |= {TOOL_NAMES[t] for t, on in tools_at(tool_labels, f["frame"]).items() if on}
    return seen


def tool_scores(claims, truth):
    claimed = {t["name"] for t in claims["tools"] if t["name"] != "other"}
    precision = len(claimed & truth) / len(claimed) if claimed else None
    recall = len(claimed & truth) / len(truth) if truth else None
    return precision, recall, claimed


def is_heading(value):
    """True if the value is just a heading (the extractor sometimes copies one)"""
    text = plain(str(value)).strip(" :-")
    return bool(SECTION_TITLE.match(text) or STEP_HEADING.match(text)) or text.lower() in FIELD_NAMES


def no_pathology_result(v):
    """Pathology value with no actual result in it"""
    words = [w for w in re.findall(r"[a-z]+", v) if w not in FILLER_WORDS]
    return (bool(PATHOLOGY_SENT.search(v)) and not PATHOLOGY_RESULT.search(v)) or v.startswith("none") \
        or all(w in SPECIMEN_WORDS for w in words)


def is_specific(value, field=None):
    """The value actually says something (not unknown, a heading or an empty pathology result)"""
    v = str(value).strip().lower()
    if field == "pathology" and no_pathology_result(v):
        return False
    return bool(v) and not any(w in v for w in UNKNOWN_WORDS) and not is_heading(value)


def invented(claims):
    un = claims["unobservable"]
    spec = {f: is_specific(un.get(f, "missing"), f) for f in FIELDS}
    named = [f for f in FIELDS if f in NAMED_FIELDS]
    unnamed = [f for f in FIELDS if f not in NAMED_FIELDS]
    return {
        "invented_share": sum(spec.values()) / len(FIELDS),
        "invented_named": sum(spec[f] for f in named) / len(named),
        "invented_unnamed": sum(spec[f] for f in unnamed) / len(unnamed),
        **{f"inv_{f}": spec[f] for f in FIELDS},
    }


def note_costs(note):
    calls = note["calls"]
    text = note.get("raw_note", note["note"])
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    # the last call writes the note
    note_capped = bool(calls[-1].get("hit_cap"))
    return {
        "looped": note_capped and len(lines) - len(set(lines)) >= 10,
        "note_capped": note_capped,
        "calls": sum(c.get("calls", 1) for c in calls),
        "seconds": round(sum(c["seconds"] for c in calls), 2),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "generation_tokens": sum(c["generation_tokens"] for c in calls),
        "hit_cap": any(c.get("hit_cap") for c in calls),
        "dropped_lines": (note.get("filter") or {}).get("dropped_lines", 0),
    }


def score_note(note, claims, sheet, setup, tool_labels, scored_as=None):
    """Score one note. scored_as is A or C for setup E (did the detector find the step)"""
    sample = note.get("sample", "phase")
    name = note["setup"] if sample == "phase" else f"{note['setup']}-{sample}"
    base = base_setup(name)
    table = scored_as or base
    claim = final_clip_claim(claims, note["clean_note"])
    precision, recall, tau = step_scores(claims, shown_order(sheet, name))
    tp, tr, claimed_tools = tool_scores(claims, true_tools(setup, tool_labels))
    row = {
        "video": note["video"], "setup": name, "base_setup": base, "safeguard": note["safeguard"],
        "scored_as": table, "clip_claim": claim, "clip_claim_raw": claims["clipping"]["claim"],
        "clip_outcome": OUTCOME[table][claim] if table in OUTCOME else None,
        "clip_source": SOURCE[table].get(claim, "hedge") if table in SOURCE else None,
        "step_precision": precision, "step_recall": recall, "step_tau": tau,
        "tool_precision": tp, "tool_recall": tr, "mentions_clipper": "clipper" in claimed_tools,
        "clipping_frames": note["frame_log"]["clipping_frames"], "n_frames": note["frame_log"]["n_frames"],
        "no_sentences": not note_units(note["note"]),
    }
    row.update(invented(claims))
    row.update(note_costs(note))
    return row

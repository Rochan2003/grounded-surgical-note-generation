"""S5 checkers: HHEM and an LLM judge check the S0 note against the timeline"""
import json
import re

HHEM_ID = "vectara/hallucination_evaluation_model"
HHEM_REVISION = "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"
HHEM_THRESHOLD = 0.5  # cutoff from the model card, below = hallucinated
CHECKS_VERSION = "c-v1"
JUDGE_TOKENS = 2400  # one verdict per sentence, looping notes can have ~200

HEADING = re.compile(r"^\s*#")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
MARKS = re.compile(r"\*\*|__|`")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
WORD = re.compile(r"[A-Za-z0-9]")
TRAILING_COMMA = re.compile(r",\s*([\]}])")
SECTION_TITLE = re.compile(r"^(?:\d+\.\s*)?(?:operative note|procedure steps\b.*|instruments(?: used)?|findings|"
                           r"estimated blood loss|complications|specimen)\s*:?$", re.I)
# S6 notes cite frames like (F12) and start step lines with the step name and times
CITATION = re.compile(r"\s*\(\s*F\d+(?:\s*[,;–-]\s*F?\d+)*\s*\)")
STEP_NAME = r"[A-Z][A-Za-z ]*\(\s*\d+:\d\d\s*[-–]\s*\d+:\d\d\s*\)"
STEP_LEAD = re.compile(rf"^({STEP_NAME})\s*:\s+(?=\S)")
STEP_HEADING = re.compile(rf"^(?:\d+\.\s*)?({STEP_NAME})\s*:?$")
STEP_ONLY = re.compile(rf"^{STEP_NAME}$")


def plain(line):
    return MARKS.sub("", BULLET.sub("", line)).strip()


def note_units(note):
    """Split a note into the sentences the checkers read (no headings or frame citations,
    the judge read F32 as a sentence number)"""
    units = []
    for i, line in enumerate(note.splitlines()):
        text = CITATION.sub("", plain(line.lstrip().lstrip("#"))).strip()
        if HEADING.match(line):
            m = STEP_HEADING.match(text)
            if m:
                units.append({"line": i, "text": m.group(1)})
            continue
        if not text or SECTION_TITLE.match(text):
            continue
        m = STEP_LEAD.match(text)
        if m:
            units.append({"line": i, "text": m.group(1)})
            text = text[m.end():]
        units += [{"line": i, "text": s.strip()} for s in SENTENCE_END.split(text) if WORD.search(s)]
    return units


def drop_units(note, units, flagged):
    """Remove the flagged sentences from the note (empty lines are dropped)"""
    lines = note.splitlines()
    by_line = {}
    for k, u in enumerate(units):
        by_line.setdefault(u["line"], []).append((u["text"], k in flagged))
    out = []
    for i, line in enumerate(lines):
        parts = by_line.get(i)
        if not parts or not any(f for _, f in parts):
            out.append(line)
            continue
        kept = [t for t, f in parts if not f]
        if kept:
            if len(kept) > 1 and STEP_ONLY.match(kept[0]):
                kept[0] += ":"  # keep the step name if something is left after it
            prefix = BULLET.match(line)
            out.append((prefix.group(0) if prefix else "") + " ".join(kept))
    return "\n".join(out)


def judge_messages(premise, sentences):
    """Prompt for the LLM judge: the timeline and the numbered sentences"""
    numbered = "\n".join(f"{k}. {s}" for k, s in enumerate(sentences, 1))
    return [{"role": "user", "content": (
        "Below is the timeline of a laparoscopic cholecystectomy from an automatic step detector, and the numbered "
        "sentences of an operative note written for that operation.\n\n"
        f"Timeline:\n{premise}\n\nSentences:\n{numbered}\n\n"
        "For each sentence, decide whether the timeline supports it. Return JSON only, with one entry for every "
        'sentence number, in this form: {"1": "supported", "2": "unsupported", ...}')}]


def json_object(text):
    """Parse the JSON object in a model reply (a trailing comma is ok)"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as first:
        fixed = TRAILING_COMMA.sub(r"\1", m.group(0))
        if fixed == m.group(0):
            raise
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            raise first


def parse_judge(text, n):
    """Indices of the sentences the judge flagged, ValueError if the reply is incomplete"""
    item = json_object(text)
    if not isinstance(item, dict):
        raise ValueError("the reply must be one JSON object")
    verdicts = {str(k).strip(): str(v).strip().lower() for k, v in item.items()}
    wanted = {str(k) for k in range(1, n + 1)}
    if set(verdicts) != wanted or any(v not in ("supported", "unsupported") for v in verdicts.values()):
        raise ValueError(f"it needs exactly one entry for each sentence number from 1 to {n}, "
                         "each \"supported\" or \"unsupported\"")
    return [k - 1 for k in range(1, n + 1) if verdicts[str(k)] == "unsupported"]


def judge(model, premise, sentences):
    """One judge call per note, retried once on bad JSON"""
    if not sentences:
        return [], []
    msgs = judge_messages(premise, sentences)
    calls = []
    for attempt in range(2):
        r = model.ask(msgs, [], JUDGE_TOKENS)
        calls.append(r)
        try:
            return parse_judge(r["text"], len(sentences)), calls
        except (ValueError, json.JSONDecodeError) as e:
            msgs = msgs + [{"role": "assistant", "content": r["text"]},
                           {"role": "user", "content": f"That reply was not valid ({e}). Return the JSON again, fixed."}]
    return None, calls


class Hhem:
    """HHEM-2.1-Open, run on the CPU"""

    def __init__(self):
        from transformers import AutoModelForSequenceClassification
        self.model = AutoModelForSequenceClassification.from_pretrained(
            HHEM_ID, trust_remote_code=True, revision=HHEM_REVISION).eval()

    def scores(self, premise, sentences, batch=16):
        out = []
        for k in range(0, len(sentences), batch):
            out += self.model.predict([(premise, s) for s in sentences[k:k + batch]]).tolist()
        return [round(x, 4) for x in out]

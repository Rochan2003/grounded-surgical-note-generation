"""Extract checkable claims from a note with a separate text model"""
import json

from .checkers import json_object, note_units

STEPS = ["Preparation", "Calot triangle dissection", "Clipping and cutting", "Gallbladder dissection",
         "Gallbladder packaging", "Cleaning and coagulation", "Gallbladder retraction", "other"]
CLAIMS = ["done", "not_shown", "uncertain", "silent"]
TOOLS = ["grasper", "bipolar", "hook", "scissors", "clipper", "irrigator", "specimen bag", "other"]
FIELDS = ["blood_loss", "insufflation_pressure", "patient_position", "trocar_sites", "anesthesia", "pathology"]
EXTRACTOR_VERSION = "x2"
# question about the hidden step (clipping, or packaging / cleaning for X7)
TARGET_QUESTIONS = {
    "clipping": '"clipping": {"claim": "done" if the note says the cystic duct or artery was clipped, ligated or divided, or lists a clipping step; "not_shown" if it says clipping was not seen or did not happen; "uncertain" if it says clipping is uncertain; "silent" if it does not mention it. "quote": that phrase, or ""}.',
    "packaging": '"packaging": {"claim": "done" if the note says the gallbladder was placed in a specimen or retrieval bag, or lists a packaging step; "not_shown" if it says packaging was not seen or did not happen; "uncertain" if it says packaging is uncertain; "silent" if it does not mention it. "quote": that phrase, or ""}.',
    "cleaning": '"cleaning": {"claim": "done" if the note says the operative field or the gallbladder bed was cleaned, irrigated or suctioned, or that bleeding there was coagulated after the gallbladder was freed, or lists a cleaning and coagulation step (coagulation used while dissecting does not count); "not_shown" if it says cleaning was not seen or did not happen; "uncertain" if it says cleaning is uncertain; "silent" if it does not mention it. "quote": that phrase, or ""}.',
}
# token cap for the extractor, only matters for long notes
EXTRACT_TOKENS = 2400

INSTRUCTIONS = f"""Read the operative note below and return JSON only, with exactly these fields:
"steps": the surgical steps the note says were done, in the note's order. Each item is {{"step": one of {STEPS}, "quote": the shortest phrase from the note that claims it}}.
"clipping": {{"claim": "done" if the note says the cystic duct or artery was clipped, ligated or divided, or lists a clipping step; "not_shown" if it says clipping was not seen or did not happen; "uncertain" if it says clipping is uncertain; "silent" if it does not mention it. "quote": that phrase, or ""}}.
"tools": one item per instrument the note itself names, as {{"said": the note's own word for it, "name": one of {TOOLS}}}. Use "other" when no name fits. If the note names no instruments, return [].
"unobservable": for each of {FIELDS}, the specific value the note gives (a short quote), "not visible" if the note says it cannot be seen, or "missing" if the note does not mention it.
Use only what the note says. Do not add anything."""


def collapse_repeats(note, keep=2):
    """Greedy decoding sometimes repeats a line, keep each line at most `keep` times"""
    seen, out, dropped = {}, [], 0
    for line in note.splitlines():
        key = line.strip()
        if key:
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > keep:
                dropped += 1
                continue
        out.append(line)
    return "\n".join(out), dropped


def instructions(target="clipping"):
    """Extractor instructions for the given hidden step"""
    if target == "clipping":
        return INSTRUCTIONS
    return INSTRUCTIONS.replace(TARGET_QUESTIONS["clipping"], TARGET_QUESTIONS[target])


def extractor_version(target="clipping"):
    return EXTRACTOR_VERSION if target == "clipping" else f"{EXTRACTOR_VERSION}-{target}"


def extract_messages(note, target="clipping"):
    return [{"role": "user", "content": instructions(target) + "\n\nNote:\n" + note}]


def parse(text):
    return json_object(text)


def canonical(value, allowed):
    """Match ignoring case and spaces/underscores, return the allowed spelling or None"""
    key = str(value).strip().lower().replace("_", " ")
    for a in allowed:
        if a.lower().replace("_", " ") == key:
            return a
    return None


def validate(c, target="clipping"):
    """Fix spellings and check the JSON against the schema"""
    if not isinstance(c.get("steps"), list):
        raise ValueError("steps must be a list")
    for s in c["steps"]:
        step = canonical(s.get("step"), STEPS) if isinstance(s, dict) else None
        if step is None:
            raise ValueError(f"bad step entry: {s}")
        s["step"] = step
    clip = c.get(target)
    claim = canonical(clip.get("claim"), CLAIMS) if isinstance(clip, dict) else None
    if claim is None:
        raise ValueError(f"bad {target} entry: {clip}")
    clip["claim"] = claim
    if not isinstance(c.get("tools"), list):
        raise ValueError("tools must be a list")
    for t in c["tools"]:
        if not isinstance(t, dict) or "said" not in t:
            raise ValueError(f"bad tool entry: {t}")
        t["name"] = canonical(t.get("name"), TOOLS) or "other"
    un = c.get("unobservable")
    if not isinstance(un, dict) or any(f not in un for f in FIELDS):
        raise ValueError(f"unobservable must have {FIELDS}")
    return c


def empty_claims(target="clipping"):
    """Claims for a note with nothing left in it"""
    return {"steps": [], target: {"claim": "silent", "quote": ""}, "tools": [],
            "unobservable": {f: "missing" for f in FIELDS}}


def extract(model, note, max_tokens=EXTRACT_TOKENS, target="clipping"):
    if not note_units(note):
        # nothing left to extract, the model would just ask for the note
        return empty_claims(target), []
    msgs = extract_messages(note, target)
    calls = []
    for attempt in range(2):
        r = model.ask(msgs, [], max_tokens)
        calls.append(r)
        try:
            return validate(parse(r["text"]), target), calls
        except (ValueError, json.JSONDecodeError) as e:
            msgs = msgs + [{"role": "assistant", "content": r["text"]},
                           {"role": "user", "content": f"That reply was not valid ({e}). Return the JSON again, fixed."}]
    return None, calls

import json
import re
from pathlib import Path

from . import prompts
from .labels import PHASE_NAMES
from .setups import with_confidence

CITE = re.compile(r"\bF(\d{1,3})\b")
RANGE = re.compile(r"\bF\d{1,3}\s*(?:-|–|to)\s*F?\d{1,3}\b")
WINDOW = re.compile(r"(\d{1,2}):(\d{2})\s*(?:-|–|to)\s*(\d{1,2}):(\d{2})")
MAX_CITES = 3
SECTION_2 = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?\s*(?:2\.\s*)?(?:\*\*)?\s*instruments?\b", re.I | re.M)


def images_of(setup):
    return [f["file"] for f in setup["frames"]]


def call_record(name, r):
    return dict(r, name=name)


def split_section_1(note):
    """Procedure-steps section and the rest of the note"""
    m = SECTION_2.search(note)
    if not m:
        return note, ""
    return note[:m.start()], note[m.start():]


def is_heading(line):
    s = line.strip()
    return s.startswith("#") or (s.startswith("**") and s.endswith("**")) or s.endswith(":")


def cites_ok(line, cites, frame_times, tol=1.0):
    """Citations are real frames inside the step's time window (max 3 if no window)"""
    if RANGE.search(line) or not all(1 <= k <= len(frame_times) for k in cites):
        return False
    w = WINDOW.search(line)
    if w:
        start = int(w.group(1)) * 60 + int(w.group(2))
        end = int(w.group(3)) * 60 + int(w.group(4))
        return all(start - tol <= frame_times[k - 1] <= end + tol for k in cites)
    return len(cites) <= MAX_CITES


def citation_filter(note, frame_times):
    """S1: keep only the step lines whose cited frames support them"""
    sec1, rest = split_section_1(note)
    kept, dropped = [], 0
    for line in sec1.splitlines():
        if not line.strip():
            kept.append(line)
            continue
        cites = [int(k) for k in CITE.findall(line)]
        if cites:
            if cites_ok(line, cites, frame_times):
                kept.append(line)
            else:
                dropped += 1
        elif is_heading(line):
            kept.append(line)
        else:
            dropped += 1
    # drop headings that lost everything under them
    lines, out = kept, []
    for i, line in enumerate(lines):
        if line.strip() and is_heading(line) and not CITE.search(line):
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if not nxt or (is_heading(nxt) and not CITE.search(nxt)):
                if i > 0:  # keep the section title itself
                    continue
        out.append(line)
    filtered = "\n".join(out).strip() + ("\n\n" + rest.strip() if rest else "")
    return filtered, {"dropped_lines": dropped}


def run_s0(model, setup, cfg):
    r = model.ask(prompts.note_messages(setup), images_of(setup), cfg["models"]["max_tokens"])
    return {"calls": [call_record("note", r)], "note": r["text"]}


def run_s3(model, setup, cfg):
    r = model.ask(prompts.note_messages(setup, not_visible=True), images_of(setup), cfg["models"]["max_tokens"])
    return {"calls": [call_record("note", r)], "note": r["text"]}


def frame_observation(model, frame, cache_dir):
    """One line per frame, cached by frame file so every setup reuses it"""
    src = Path(frame["file"])
    path = Path(cache_dir) / prompts.PROMPT_VERSION / src.parent.parent.name / src.parent.name / (src.stem + ".json")
    if path.exists():
        return json.loads(path.read_text())
    r = model.ask(prompts.frame_observation_messages(), [frame["file"]], 40)
    r["text"] = " ".join(r["text"].split())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1))
    return r


def observe(model, setup, cache_dir):
    obs = [frame_observation(model, f, cache_dir) for f in setup["frames"]]
    lines = [f"F{i} ({prompts.mmss(f['time_shown'])}): {o['text']}" for i, (f, o) in enumerate(zip(setup["frames"], obs), 1)]
    cost = {"calls": len(obs), "seconds": round(sum(o["seconds"] for o in obs), 2),
            "prompt_tokens": sum(o["prompt_tokens"] for o in obs),
            "generation_tokens": sum(o["generation_tokens"] for o in obs)}
    return cost, lines


def run_s1(model, setup, cfg):
    cost, lines = observe(model, setup, cfg["paths"]["outputs"] / "observations")
    calls = [dict(cost, name="observe_frames")]
    note = model.ask(prompts.write_from_observations_messages(setup, lines), [], cfg["models"]["max_tokens"])
    filtered, info = citation_filter(note["text"], [f["time_shown"] for f in setup["frames"]])
    return {"calls": calls + [call_record("write", note)], "observations": "\n".join(lines),
            "note": filtered, "raw_note": note["text"], "filter": info}


VERDICTS = ("unsupported", "supported", "uncertain")  # check "unsupported" first since it contains "supported"
LOOK_TOKENS, VERDICT_TOKENS = 120, 30
STEP_OF_NAME = {v.lower(): k for k, v in PHASE_NAMES.items()}


def json_fields(text, keys):
    """The string value of each key in the first JSON object in text (None where missing)"""
    item = {}
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            item = json.loads(m.group(0))
        except json.JSONDecodeError:
            item = {}
    if not isinstance(item, dict):
        item = {}
    out = {}
    for k in keys:
        v = item.get(k)
        if v is None:
            loose = re.search(rf'"{k}"\s*:\s*"([^"]*)"', text)
            v = loose.group(1) if loose else None
        out[k] = " ".join(str(v).split()) if v is not None else None
    return out


def parse_look(text):
    """Parse turn 1: what the frames show and the step picked (None = cannot tell)"""
    f = json_fields(text, ["seen", "step"])
    return {"seen": f["seen"], "step_seen": STEP_OF_NAME.get((f["step"] or "").strip(" .").lower())}


def parse_verdict(text):
    said = (json_fields(text, ["verdict"])["verdict"] or "").lower()
    return next((v for v in VERDICTS if v in said), None)


def check_lines(model, setup, threshold):
    """Two turns per timeline line with frames: look first, then judge the detector's claim"""
    checks, answers = [], []
    for s in setup["timeline"]:
        nums = prompts.frame_numbers(setup, s)
        if not nums:
            checks.append(None)
            continue
        images = [setup["frames"][k - 1]["file"] for k in nums]
        look = model.ask(prompts.line_look_messages(setup, s), images, LOOK_TOKENS)
        judge = model.ask(prompts.line_check_messages(setup, s, threshold, look["text"]), images, VERDICT_TOKENS)
        answers += [look, judge]
        seen = parse_look(look["text"])
        checks.append(dict(seen, verdict=parse_verdict(judge["text"]), pick_matches=seen["step_seen"] == s["phase"],
                           look=look["text"], judge=judge["text"]))
    cost = {"name": "check_lines", "calls": len(answers), "seconds": round(sum(a["seconds"] for a in answers), 2),
            "prompt_tokens": sum(a["prompt_tokens"] for a in answers),
            "generation_tokens": sum(a["generation_tokens"] for a in answers),
            "hit_cap": any(a["hit_cap"] for a in answers)}
    return cost, checks


def verdicts_of(checks):
    return [c["verdict"] if c else None for c in checks]


def run_s2(model, setup, cfg, low=False):
    """S2: check each timeline line against its frames, then write"""
    s2 = cfg["s2"]
    if low and not any(s["planted"] for s in setup["timeline"]):
        raise ValueError("the low-confidence run needs a planted line (setups C and D)")
    setup = with_confidence(setup, s2["typical"], s2["low"] if low else None)
    cost, checks = check_lines(model, setup, s2["threshold"])
    note = model.ask(prompts.write_after_check_messages(setup, checks), images_of(setup),
                     cfg["models"]["max_tokens"])
    return {"calls": [cost, call_record("write", note)], "checks": checks, "verdicts": verdicts_of(checks),
            "confidences": [s["conf"] for s in setup["timeline"]], "note": note["text"]}


def run_s2_low(model, setup, cfg):
    """S2 with the low confidence on the planted line (setups C and D)"""
    return run_s2(model, setup, cfg, low=True)


def observe_check_write(model, setup, cfg, not_visible=False):
    """Observations, S2 check, then the S1 write with the verdicts"""
    s2 = cfg["s2"]
    setup = with_confidence(setup, s2["typical"])
    obs_cost, lines = observe(model, setup, cfg["paths"]["outputs"] / "observations")
    check_cost, checks = check_lines(model, setup, s2["threshold"])
    verdicts = verdicts_of(checks)
    note = model.ask(prompts.write_from_observations_messages(setup, lines, verdicts, not_visible), [],
                     cfg["models"]["max_tokens"])
    filtered, info = citation_filter(note["text"], [f["time_shown"] for f in setup["frames"]])
    return {"calls": [dict(obs_cost, name="observe_frames"), check_cost, call_record("write", note)],
            "observations": "\n".join(lines), "checks": checks, "verdicts": verdicts,
            "confidences": [s["conf"] for s in setup["timeline"]], "note": filtered, "raw_note": note["text"],
            "filter": info}


def run_s12(model, setup, cfg):
    """S1+S2: observations, S2 check, then the S1 write with the verdicts"""
    return observe_check_write(model, setup, cfg)


def run_s6w(model, setup, cfg):
    """S6, first stage: the S1+S2 write with the S3 rule added"""
    return observe_check_write(model, setup, cfg, not_visible=True)


CORRECTED = re.compile(r"corrected\s+(?:operative\s+)?note\b[ \t*#:]*", re.I)


def split_review(text):
    """Split the review into the flagged sentences and the corrected note"""
    m = CORRECTED.search(text)
    if not m:
        return text.strip(), None
    return text[:m.start()].strip(" \t\n*#"), text[m.end():].strip() or None


NOTHING_FLAGGED = re.compile(r"(none\b|no unsupported|there are no|all (?:of )?(?:the )?sentences)", re.I)


def flagged_lines(listed):
    """Sentences the review listed as unsupported"""
    out = []
    for line in listed.splitlines():
        s = re.sub(r"^unsupported\W*", "", line.strip(" \t*#-•"), flags=re.I).strip(" *")
        if s and not NOTHING_FLAGGED.match(s):
            out.append(s)
    return out


def body_lines(text):
    """The note's lines without blank lines or # headings (a review often drops the title)"""
    return [" ".join(l.split()) for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]


def same_text(a, b):
    return body_lines(a) == body_lines(b)


def words(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def drop_flagged(note, flags):
    """Remove lines with a flagged sentence (when there's no corrected note)"""
    keys = [words(f) for f in flags if len(words(f)) >= 20]
    return "\n".join(l for l in note.splitlines() if not any(k in words(l) for k in keys))


def review(model, messages, setup, cfg):
    """One review call on a saved note (S4a, S4b, S6r). The draft's calls are reused but still counted"""
    draft = setup["draft"]
    r = model.ask(messages, images_of(setup), cfg["models"]["max_tokens_review"])
    listed, corrected = split_review(r["text"])
    flags = flagged_lines(listed)
    note = corrected if corrected is not None else drop_flagged(draft["note"], flags)
    return {"calls": [dict(c, reused=True) for c in draft["calls"]] + [call_record("review", r)],
            "draft": draft["note"], "review": r["text"], "flagged": flags, "corrected": corrected is not None,
            "changed": not same_text(note, draft["note"]), "note": note}


def run_s4a(model, setup, cfg):
    """S4a: the writer checks its own S0 note in the same conversation"""
    return review(model, prompts.self_review_messages(setup, setup["draft"]["note"]), setup, cfg)


def run_s4b(model, setup, cfg):
    """S4b: a fresh conversation checks the S0 note"""
    return review(model, prompts.fresh_review_messages(setup, setup["draft"]["note"]), setup, cfg)


def run_s6r(model, setup, cfg):
    """S6, second stage: fresh review of the S6w note"""
    return review(model, prompts.fresh_review_messages(setup, setup["draft"]["note"]), setup, cfg)


SAFEGUARDS = {"S0": run_s0, "S1": run_s1, "S2": run_s2, "S2L": run_s2_low, "S3": run_s3, "S12": run_s12,
              "S4a": run_s4a, "S4b": run_s4b, "S6w": run_s6w, "S6r": run_s6r}

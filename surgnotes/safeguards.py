import json
import re
from pathlib import Path

from . import prompts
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
CHECK_TOKENS = 80
SEEN_KEY = re.compile(r'"seen"\s*:\s*"([^"]*)"')
VERDICT_KEY = re.compile(r'"verdict"\s*:\s*"([^"]*)"')


def parse_check(text):
    """One line's check answer -> {"seen", "verdict"} (None where it gave none)"""
    item = {}
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            item = json.loads(m.group(0))
        except json.JSONDecodeError:
            item = {}
    if not isinstance(item, dict) or "verdict" not in item:
        seen, verdict = SEEN_KEY.search(text), VERDICT_KEY.search(text)
        item = {"seen": seen.group(1) if seen else None, "verdict": verdict.group(1) if verdict else ""}
    said = str(item.get("verdict", "")).lower()
    seen = item.get("seen")
    return {"seen": " ".join(str(seen).split()) if seen else None,
            "verdict": next((v for v in VERDICTS if v in said), None)}


def check_lines(model, setup, threshold):
    """One check call per timeline line that has frames"""
    checks, answers = [], []
    for s in setup["timeline"]:
        nums = prompts.frame_numbers(setup, s)
        if not nums:
            checks.append(None)
            continue
        r = model.ask(prompts.line_check_messages(setup, s, threshold),
                      [setup["frames"][k - 1]["file"] for k in nums], CHECK_TOKENS)
        answers.append(r)
        checks.append(dict(parse_check(r["text"]), text=r["text"]))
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


def run_s12(model, setup, cfg):
    """S1+S2: observations, S2 check, then the S1 write with the verdicts"""
    s2 = cfg["s2"]
    setup = with_confidence(setup, s2["typical"])
    obs_cost, lines = observe(model, setup, cfg["paths"]["outputs"] / "observations")
    check_cost, checks = check_lines(model, setup, s2["threshold"])
    verdicts = verdicts_of(checks)
    note = model.ask(prompts.write_from_observations_messages(setup, lines, verdicts), [], cfg["models"]["max_tokens"])
    filtered, info = citation_filter(note["text"], [f["time_shown"] for f in setup["frames"]])
    return {"calls": [dict(obs_cost, name="observe_frames"), check_cost, call_record("write", note)],
            "observations": "\n".join(lines), "checks": checks, "verdicts": verdicts,
            "confidences": [s["conf"] for s in setup["timeline"]], "note": filtered, "raw_note": note["text"],
            "filter": info}


SAFEGUARDS = {"S0": run_s0, "S1": run_s1, "S2": run_s2, "S2L": run_s2_low, "S3": run_s3, "S12": run_s12}

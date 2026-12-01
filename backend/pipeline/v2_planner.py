import sys

from .stage4b_stutter import NUMBERS
from .utils import (
    REPO_ROOT, canonical_tokens, fmt_clock, norm_chars, norm_words,
    read_json, write_json, write_text,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import llm  # noqa: E402

FILLERS = {"um", "uh", "er", "erm", "hmm", "hm", "like", "you", "know", "i", "mean"}


def align_script(lines, words):
    plan, plan_lines = [], []
    for line_index, line in enumerate(lines):
        for token in norm_words(line):
            plan.append(token)
            plan_lines.append(line_index)
    spoken, groups = canonical_tokens([norm_chars(word["word"]) for word in words])
    from difflib import SequenceMatcher
    matcher = SequenceMatcher(None, plan, spoken, autojunk=False)
    line_of_word, matched_ids, inserts, replaces = {}, set(), [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                if j1 + offset < j2:
                    line = plan_lines[i1 + offset]
                    for word_index in groups[j1 + offset]:
                        line_of_word[word_index] = line
                        matched_ids.add(word_index)
        elif tag == "insert":
            ids = [index for j in range(j1, j2) for index in groups[j]]
            inserts.append(ids)
        elif tag == "replace":
            ids = [index for j in range(j1, j2) for index in groups[j]]
            replaces.append({"ids": ids, "line": plan_lines[i1] if i1 < len(plan_lines) else 0})
    return line_of_word, matched_ids, inserts, replaces


def build_payload(lines, verbatim, line_of_word, matched_ids):
    repeat_ids = set(verbatim.get("repeat_ids", []))
    words = [{
        "id": word["id"], "text": word["word"],
        "start": round(word["start"], 3), "end": round(word["end"], 3),
        "script_line": line_of_word.get(index),
        "script_match": index in matched_ids,
        "repeat_candidate": index in repeat_ids,
    } for index, word in enumerate(verbatim["words"])]
    return {
        "script": [{"index": index, "text": line} for index, line in enumerate(lines)],
        "words": words,
    }


def ask_llm(payload, cfg):
    provider = cfg["llm"].get("provider", "gemini")
    if provider in ("none", "off"):
        return {"available": False, "error": "no API key provided", "cuts": [], "flags": []}
    system = (
        "You edit voiceovers by cutting source audio. Return ONLY a JSON object with keys "
        "'cuts' and 'flags'. 'cuts' is a list of objects {ids:[int,...], reason:string, line:int}. "
        "'flags' is a list of objects {line:int, reason:string}. "
        "Use only word ids from the provided word list. Keep words that match the script. "
        "Cut fillers, stutters, false starts and abandoned attempts. "
        "When a phrase is spoken twice, keep the later attempt only if the earlier one is "
        "clearly abandoned; otherwise keep the first correct attempt. "
        "Never cut words needed to preserve the script and never invent words. "
        "Flag words that are genuinely unclear or mispronounced for re-recording."
    )
    response = llm.chat(
        query="Script and verbatim word timings:\n" + __import__("json").dumps(
            payload, ensure_ascii=False),
        system_prompt=system,
        provider=provider,
        model=cfg["llm"].get("model"),
        temperature=cfg["llm"].get("temperature", 0.1),
        max_tokens=4096,
    )
    if response.get("status") != "success":
        return {"available": False, "error": response.get("error"), "cuts": [], "flags": []}
    parsed = llm.extract_json(response.get("content"))
    if not isinstance(parsed, dict):
        return {"available": False, "error": "LLM did not return a JSON object", "cuts": [], "flags": []}
    cuts = [item for item in parsed.get("cuts", []) if isinstance(item, dict)]
    flags = [item for item in parsed.get("flags", []) if isinstance(item, dict)]
    return {"available": True, "provider": response.get("provider"), "cuts": cuts,
            "flags": flags, "error": None}


STUTTER_GAP = {"the", "a", "an", "what", "how", "but", "and", "uh", "um",
               "like", "i", "mean", "it", "was", "in"}


def duplicate_cuts(words, max_gram=6):
    tokens, groups = canonical_tokens([norm_chars(word["word"]) for word in words])
    cut_ids, used = set(), set()
    for start in range(len(tokens) - 1):
        if start in used or tokens[start] in NUMBERS:
            continue
        for restart in range(start + 1, min(len(tokens), start + 5)):
            if tokens[restart] != tokens[start]:
                continue
            if all(token in STUTTER_GAP for token in tokens[start + 1:restart]):
                used.update(range(start, restart))
                for group in groups[start:restart]:
                    cut_ids.update(group)
                break
    for size in range(min(max_gram, len(tokens) // 2), 1, -1):
        for start in range(len(tokens) - size + 1):
            if start in used:
                continue
            gram = tokens[start:start + size]
            if any(token in NUMBERS for token in gram):
                continue
            for restart in range(start + size + 1, min(len(tokens), start + size + 9)):
                if tokens[restart:restart + size] != gram:
                    continue
                positions = list(range(start, restart))
                if any(position in used for position in positions):
                    break
                used.update(positions)
                for group in groups[start:restart]:
                    cut_ids.update(group)
                break
    return cut_ids


def deterministic_cuts(inserts, repeat_ids, words):
    cut_ids = set(repeat_ids)
    for ids in inserts:
        text = " ".join(norm_chars(words[index]["word"]) for index in ids)
        tokens = set(text.split())
        if len(ids) <= 8 and (tokens & FILLERS or len(ids) == 1):
            cut_ids.update(ids)
    return cut_ids


def build_report(lines, cuts, flags, words, cut_ids, meta):
    report = ["# Verbatim edit plan", ""]
    report.append(f"- Source words: {len(words)}")
    report.append(f"- Cut words: {len(cut_ids)}")
    report.append(f"- LLM: {meta.get('provider') or meta.get('error') or 'fallback'}")
    report.append("")
    report.append("## Cuts")
    report.append("")
    report.append("| Time | Words | Reason | Line |")
    report.append("|---|---|---|---|")
    for cut in cuts:
        ids = cut["ids"]
        if not ids:
            continue
        report.append(
            f"| {fmt_clock(words[ids[0]]['start'])}–{fmt_clock(words[ids[-1]]['end'])} | "
            f"{' '.join(words[i]['word'] for i in ids)[:120]} | {str(cut.get('reason', ''))[:100]} | "
            f"{cut.get('line', '')} |")
    report.append("")
    report.append("## Re-record")
    report.append("")
    for flag in flags:
        report.append(f"- Line {flag.get('line')}: {flag.get('reason')}")
    return "\n".join(report) + "\n"


def run(lines, work_dir, output_dir, cfg):
    from .utils import ensure_dir
    work, output = ensure_dir(work_dir), ensure_dir(output_dir)
    verbatim = read_json(work / "v2_verbatim.json")
    words = verbatim["words"]
    line_of_word, matched_ids, inserts, _ = align_script(lines, words)
    payload = build_payload(lines, verbatim, line_of_word, matched_ids)
    llm_result = ask_llm(payload, cfg)
    llm_cut_ids = set()
    for cut in llm_result["cuts"]:
        for value in cut.get("ids", []):
            if isinstance(value, int) and 0 <= value < len(words):
                llm_cut_ids.add(value)
    source_duplicates = duplicate_cuts(words, cfg["v2"]["planner"].get("max_gram", 6))
    raw_repeat_ids = set(verbatim.get("repeat_ids", []))
    safe_repeat_ids = {
        index for index in raw_repeat_ids
        if not any(j in source_duplicates for j in range(max(0, index - 4), index + 5))
    }
    fallback_cuts = deterministic_cuts(inserts, safe_repeat_ids, words)
    protected_llm_cuts = {
        index for index in llm_cut_ids
        if not any(j in source_duplicates for j in range(max(0, index - 4), index + 5))
    }
    if llm_result["available"]:
        cut_ids = protected_llm_cuts | fallback_cuts | source_duplicates
    else:
        cut_ids = fallback_cuts | source_duplicates
    max_ratio = cfg["v2"]["planner"].get("max_cut_ratio", 0.45)
    if len(cut_ids) > max_ratio * max(1, len(words)):
        cut_ids = protected_llm_cuts | safe_repeat_ids | source_duplicates
    for line_index in range(len(lines)):
        line_ids = [index for index, owner in line_of_word.items() if owner == line_index]
        if line_ids and line_ids[0] in cut_ids:
            survivors = [index for index in line_ids if index not in cut_ids]
            if not survivors:
                cut_ids.remove(line_ids[0])
    cut_details = []
    for cut in llm_result["cuts"]:
        valid = [value for value in cut.get("ids", []) if isinstance(value, int) and value in cut_ids]
        if valid:
            cut_details.append({
                "ids": valid, "reason": cut.get("reason", ""), "line": cut.get("line"),
                "start": words[valid[0]]["start"], "end": words[valid[-1]]["end"],
            })
    covered_ids = {value for cut in cut_details for value in cut["ids"]}
    extra_ids = sorted(source_duplicates - covered_ids)
    if extra_ids:
        cut_details.append({
            "ids": extra_ids, "reason": "repeated phrase detected in source",
            "line": None, "start": words[extra_ids[0]]["start"],
            "end": words[extra_ids[-1]]["end"],
        })
    if not cut_details:
        cut_details = [{
            "ids": sorted(cut_ids), "reason": "deterministic repeat/filler cut",
            "line": None, "start": words[min(cut_ids)]["start"] if cut_ids else 0.0,
            "end": words[max(cut_ids)]["end"] if cut_ids else 0.0,
        }]
    plan = {
        "cut_ids": sorted(cut_ids), "cuts": cut_details, "flags": llm_result["flags"],
        "llm": {key: value for key, value in llm_result.items() if key != "cuts"},
        "word_count": len(words), "cut_count": len(cut_ids),
    }
    write_json(work / "v2_plan.json", plan)
    write_text(output / "v2_qa_report.md",
               build_report(lines, cut_details, llm_result["flags"], words, cut_ids, plan["llm"]))
    write_text(output / "v2_re_record.txt", "\n".join(
        f"Line {flag.get('line')}: {flag.get('reason')}" for flag in llm_result["flags"]) + "\n")
    return plan

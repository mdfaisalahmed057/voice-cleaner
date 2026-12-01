from difflib import SequenceMatcher

from . import v2_asr
from .stage4b_stutter import NUMBERS
from .utils import canonical_tokens, fmt_clock, norm_chars, read_json, write_json, write_text


def map_source_ids(edl, rendered, source_words, positions):
    mapping = {}
    for piece in edl["pieces"]:
        local = [position for position in positions
                 if piece["new_a"] <= rendered[position]["start"] < piece["new_b"]]
        if not local:
            continue
        local_text = [norm_chars(rendered[position]["word"]) for position in local]
        source_ids = piece["ids"]
        source_text = [norm_chars(source_words[index]["word"]) for index in source_ids]
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, local_text, source_text,
                                                  autojunk=False).get_opcodes():
            if tag in ("equal", "replace"):
                for offset in range(i2 - i1):
                    if j1 + offset < j2:
                        mapping[local[i1 + offset]] = source_ids[j1 + offset]
    return [mapping[position] for position in positions if position in mapping]


def detect(words, edl, source_words, max_gram=6):
    tokens, groups = canonical_tokens([norm_chars(word["word"]) for word in words])
    events, used, extra_ids = [], set(), set()
    for size in range(min(max_gram, len(tokens) // 2), 2, -1):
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
                source_ids = map_source_ids(edl, words, source_words, positions)
                extra_ids.update(source_ids)
                events.append({
                    "text": " ".join(words[i]["word"] for i in
                                     [j for group in groups[start:restart] for j in group])[:160],
                    "start": words[groups[start][0]]["start"],
                    "end": words[groups[restart - 1][-1]]["end"],
                    "source_ids": source_ids,
                })
                break
    return events, sorted(extra_ids)


def run(work_dir, output_dir, cfg, apply=False):
    from .utils import ensure_dir
    work, output = ensure_dir(work_dir), ensure_dir(output_dir)
    verify_cfg = cfg["v2"]["verify"]
    rendered = work / "v2_edited.wav"
    words, _, meta = v2_asr.transcribe(rendered, cfg, mark_repeats=False)
    edl = read_json(work / "v2_edl.json")
    source_words = read_json(work / "v2_verbatim.json")["words"]
    events, extra_ids = detect(words, edl, source_words, verify_cfg.get("max_gram", 6))
    if apply and extra_ids:
        plan = read_json(work / "v2_plan.json")
        plan["cut_ids"] = sorted(set(plan["cut_ids"]) | set(extra_ids))
        plan["cut_count"] = len(plan["cut_ids"])
        write_json(work / "v2_plan.json", plan)
    report = ["# Verbatim verification", ""]
    report.append(f"- Engine: {meta['engine']}")
    report.append(f"- Remaining repeats: {len(events)}")
    report.append(f"- Additional source ids: {len(extra_ids) if not apply else 'applied'}")
    for event in events:
        report.append(
            f"- {fmt_clock(event['start'])}–{fmt_clock(event['end'])}: {event['text']}"
            f" (source ids {event['source_ids']})")
    write_json(work / "v2_verify.json", {
        "events": events, "extra_cut_ids": extra_ids, "engine": meta["engine"],
    })
    write_text(output / "v2_verify_report.md", "\n".join(report) + "\n")
    return {"events": events, "extra_cut_ids": extra_ids, "count": len(events)}

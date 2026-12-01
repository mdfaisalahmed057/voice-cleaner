from .utils import difflib_sequence_matcher, norm_chars

MARKERS = {"let's", "lets", "but", "and", "so", "now", "or", "approach", "well"}
FILLERS = {"what", "how", "but", "and", "uh", "um", "like", "i", "mean", "it", "was", "in"}
NUMBERS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
           "ten", "eleven", "twelve", "years", "year", "million", "billion", "hundred",
           "percent", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"}


def false_start(tokens, start, size, restart, max_gap):
    gap = restart - start - size
    if gap < 0 or gap > max_gap:
        return False
    gram = tokens[start:start + size]
    if any(norm_chars(t) in NUMBERS for t in gram):
        return False
    if gram[0] in MARKERS:
        return True
    if gap and all(t in FILLERS for t in tokens[start + size:restart]):
        return True
    earlier = " ".join(tokens[start + size:restart + 3])
    later = " ".join(tokens[restart + size:restart + size + 3 + gap])
    if earlier and later:
        return difflib_sequence_matcher(earlier, later).ratio() < 0.7
    return False


def remove_stutters(keep_ranges, words, cfg):
    keep = set()
    for span in keep_ranges:
        keep.update(span["words"])
    removed = set()
    events = []
    stutter_cfg = cfg.get("stutter", {})
    max_gram = stutter_cfg.get("max_gram", 8)
    max_gap = stutter_cfg.get("max_gap", 6)
    max_drop = stutter_cfg.get("max_drop_ratio", 0.35)

    for span in keep_ranges:
        indices = span["words"]
        tokens = [norm_chars(words[i]["word"]) for i in indices]
        span_removed = set()
        for size in range(min(max_gram, len(tokens) // 2), 1, -1):
            for start in range(len(tokens) - size + 1):
                if any(k in span_removed for k in range(start, start + size)):
                    continue
                gram = tokens[start:start + size]
                for restart in range(start + size + 1, len(tokens) - size + 1):
                    if tokens[restart:restart + size] != gram:
                        continue
                    if not false_start(tokens, start, size, restart, max_gap):
                        continue
                    for k in range(start, restart):
                        span_removed.add(k)
                    events.append({
                        "type": "false_start", "size": size,
                        "start": round(words[indices[start]]["start"], 3),
                        "end": round(words[indices[restart - 1]]["end"], 3),
                        "text": " ".join(tokens[start:restart])[:160],
                    })
                    break
        for k in range(len(tokens) - 1):
            if tokens[k] == tokens[k + 1] and k not in span_removed and k + 1 not in span_removed:
                span_removed.add(k)
                events.append({
                    "type": "duplicate_word",
                    "start": round(words[indices[k]]["start"], 3),
                    "end": round(words[indices[k]]["end"], 3),
                    "text": tokens[k],
                })
        if len(span_removed) > max_drop * len(tokens):
            continue
        keep.difference_update(indices[k] for k in span_removed)

    ordered = sorted(keep)
    ranges = []
    for index in ordered:
        word = words[index]
        if ranges and word["start"] - ranges[-1]["end"] <= cfg["qa"]["max_gap_s"]:
            ranges[-1]["end"] = word["end"]
            ranges[-1]["words"].append(index)
        else:
            ranges.append({"start": word["start"], "end": word["end"], "words": [index]})
    result = [{
        "start": round(r["start"], 3), "end": round(r["end"], 3),
        "words": r["words"], "text": " ".join(words[i]["word"] for i in r["words"]),
    } for r in ranges]
    events.sort(key=lambda e: e["start"])
    return result, events

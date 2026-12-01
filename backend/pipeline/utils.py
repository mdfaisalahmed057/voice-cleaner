import bisect
import json
import os
import re
import subprocess
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = APP_ROOT / "models"
WORK_DIR = APP_ROOT / "jobs"
OUTPUT_DIR = APP_ROOT / "jobs"


def ensure_dir(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, obj):
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path, text):
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(text, encoding="utf-8")


def run(cmd, capture=True):
    if isinstance(cmd, str):
        proc = subprocess.run(cmd, shell=True, capture_output=capture, text=True)
    else:
        proc = subprocess.run([str(c) for c in cmd], capture_output=capture, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    return proc.stdout or ""


def probe(path):
    out = run([
        "ffprobe", "-v", "error", "-show_format", "-show_streams",
        "-of", "json", str(path),
    ])
    return json.loads(out)


def duration(path):
    info = probe(path)
    if info.get("format", {}).get("duration"):
        return float(info["format"]["duration"])
    for s in info.get("streams", []):
        if s.get("duration"):
            return float(s["duration"])
    raise RuntimeError(f"no duration for {path}")


def parse_offset(value):
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return 0.0
    number = float(match.group())
    if "ms" in text:
        return number / 1000.0
    if ":" in text:
        parts = text.split(":")
        try:
            return sum(float(p) * (60 ** (len(parts) - i - 1)) for i, p in enumerate(parts))
        except ValueError:
            return number
    return number


def norm_chars(text):
    t = str(text).lower()
    t = re.sub(r"[^\w]+", " ", t, flags=re.UNICODE).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


_NUM_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_NUM_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}


def _parse_int(tokens):
    if not tokens:
        return None
    if all(t.isdigit() for t in tokens):
        return int("".join(tokens))
    total, current = 0, 0
    for token in tokens:
        if token in _NUM_ONES:
            current += _NUM_ONES[token]
        elif token in _NUM_TENS:
            current += _NUM_TENS[token]
        elif token == "hundred":
            current = max(1, current) * 100
        elif token == "thousand":
            total += max(1, current) * 1000
            current = 0
        else:
            return None
    return total + current


def _canonical_number(tokens):
    if "point" in tokens:
        index = tokens.index("point")
        whole = _parse_int(tokens[:index])
        if whole is None or index == len(tokens) - 1:
            return None
        fraction = "".join(str(_NUM_ONES.get(t, t)) for t in tokens[index + 1:])
        return f"{whole}.{fraction}"
    value = _parse_int(tokens)
    return str(value) if value is not None else None


NUMBER_WORDS = set(_NUM_ONES) | set(_NUM_TENS) | {"hundred", "thousand", "point"}


def canonical_tokens(tokens):
    result, groups, group, group_indices = [], [], [], []
    for position, token in enumerate(list(tokens) + [None]):
        if token is not None and (token.isdigit() or token in NUMBER_WORDS):
            group.append(token)
            group_indices.append(position)
            continue
        if group:
            canonical = _canonical_number(group)
            if canonical is not None:
                result.append(canonical)
                groups.append(group_indices)
            else:
                result.extend(group)
                groups.extend([[i] for i in group_indices])
            group, group_indices = [], []
        if token is not None:
            result.append(token)
            groups.append([position])
    return result, groups


def norm_words(text):
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", str(text))
    cleaned = re.sub(r"(?<=\d)\.(?=\d)", " point ", cleaned)
    return canonical_tokens(norm_chars(cleaned).split())[0]


def build_transcript(words):
    chars, times = [], []
    for word, start, end in words:
        n = norm_chars(word)
        if not n:
            continue
        for k, ch in enumerate(n):
            chars.append(ch)
            times.append(start + (end - start) * (k + 0.5) / len(n))
        chars.append(" ")
        times.append(end)
    return "".join(chars), times


def char_map(plan, trans):
    sm = difflib_sequence_matcher(plan, trans)
    xs, ys = [], []
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            xs.append(a + k)
            ys.append(b + k)
    matched = sum(block.size for block in sm.get_matching_blocks())

    def mapping(i):
        if not xs:
            return 0
        j = bisect.bisect_left(xs, i)
        if j < len(xs) and xs[j] == i:
            return ys[j]
        if j == 0:
            return ys[0]
        if j >= len(xs):
            return ys[-1]
        x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
        return round(y0 + (y1 - y0) * (i - x0) / max(1, x1 - x0))

    return mapping, matched / max(1, len(plan))


def difflib_sequence_matcher(a, b):
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b, autojunk=False)


def fmt_srt(seconds):
    ms = int(round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def fmt_clock(seconds):
    ms = int(round(seconds * 1000))
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def parse_script(path):
    raw = Path(path).read_text(encoding="utf-8")
    lines = [line.strip() for line in raw.splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def parse_timecode(value):
    return parse_offset(value)


def first_existing(*paths):
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None


def hf_models_env():
    ensure_dir(MODELS_DIR)
    os.environ.setdefault("HF_HOME", str(MODELS_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(MODELS_DIR / "hub"))

import numpy as np
import soundfile as sf

from .stage4_edit import room_tone
from .utils import ensure_dir, read_json, write_json


def rms_curve(audio, sr, hop_ms):
    hop = max(1, int(hop_ms / 1000 * sr))
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    frames = mono[:len(mono) // hop * hop].reshape(-1, hop)
    values = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return values, hop / sr


def detect_silences(audio, sr, threshold_db=-38.0, min_duration=0.2):
    values, step = rms_curve(audio, sr, 10)
    threshold = 10 ** (threshold_db / 20)
    silences, start = [], None
    for index, value in enumerate(values):
        if value < threshold and start is None:
            start = index
        elif value >= threshold and start is not None:
            if (index - start) * step >= min_duration:
                silences.append({"start": round(start * step, 3), "end": round(index * step, 3)})
            start = None
    if start is not None and (len(values) - start) * step >= min_duration:
        silences.append({"start": round(start * step, 3), "end": round(len(values) * step, 3)})
    return silences


def snap(time, values, step, max_shift, prefer):
    center = int(round(time / step))
    radius = max(1, int(round(max_shift / step)))
    low, high = max(0, center - radius), min(len(values), center + radius + 1)
    if high <= low:
        return max(0.0, time)
    window = values[low:high]
    if prefer == "earlier":
        offset = int(np.argmin(window[:max(1, len(window) // 2 + 1)]))
    elif prefer == "later":
        half = max(1, len(window) // 2)
        offset = half + int(np.argmin(window[half:]))
    else:
        offset = int(np.argmin(window))
    return round((low + offset) * step, 3)


def run(voice_path, work_dir, cfg):
    work = ensure_dir(work_dir)
    render_cfg = cfg["v2"]["render"]
    verbatim = read_json(work / "v2_verbatim.json")
    plan = read_json(work / "v2_plan.json")
    words = verbatim["words"]
    cut_ids = set(plan["cut_ids"])
    audio, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    values, step = rms_curve(audio, sr, render_cfg.get("snap_ms", 5))
    silences = detect_silences(audio, sr)
    pad = render_cfg.get("pad_s", 0.05)
    max_shift = render_cfg.get("max_snap_s", 0.12)
    fade = max(1, int(render_cfg.get("fade_ms", 12) / 1000 * sr))
    gap_samples = int(render_cfg.get("gap_s", 0.12) * sr)
    tone = room_tone(
        audio, sr, silences, render_cfg.get("gap_s", 0.12) + 0.05,
        render_cfg.get("room_tone_db", -34.0))

    spans = []
    for index, word in enumerate(words):
        if index in cut_ids:
            continue
        if spans and index == spans[-1]["last"] + 1:
            spans[-1]["last"] = index
        else:
            spans.append({"first": index, "last": index})
    output, pieces, cursor = [], [], 0.0
    for piece_index, span in enumerate(spans):
        start = snap(max(0.0, words[span["first"]]["start"] - pad),
                     values, step, max_shift, "earlier")
        end = snap(min(len(audio) / sr, words[span["last"]]["end"] + pad),
                   values, step, max_shift, "later")
        end = max(start + 0.02, end)
        segment = audio[int(start * sr):int(end * sr)].copy()
        if len(segment) < fade * 4:
            continue
        f = min(fade, len(segment) // 4)
        ramp = np.linspace(0, 1, f, dtype="float32")[:, None]
        segment[:f] *= ramp
        segment[-f:] *= ramp[::-1]
        ids = list(range(span["first"], span["last"] + 1))
        pieces.append({
            "index": piece_index, "ids": ids,
            "orig_a": round(start, 3), "orig_b": round(end, 3),
            "new_a": round(cursor, 3), "new_b": round(cursor + len(segment) / sr, 3),
            "text": " ".join(words[i]["word"] for i in ids)[:160],
        })
        output.append(segment)
        cursor += len(segment) / sr
        if piece_index < len(spans) - 1 and gap_samples > 0:
            gap = tone[:gap_samples] if len(tone) >= gap_samples else \
                np.resize(tone, (gap_samples, audio.shape[1]))
            output.append(gap)
            cursor += len(gap) / sr
    if not output:
        raise RuntimeError("v2 renderer produced no audio")
    edited = np.concatenate(output, axis=0)
    edited_path = work / "v2_edited.wav"
    sf.write(str(edited_path), edited, sr)
    write_json(work / "v2_edl.json", {
        "source": str(voice_path), "sample_rate": sr, "pieces": pieces,
        "duration_s": round(len(edited) / sr, 3),
    })
    return {"wav": edited_path, "pieces": len(pieces), "duration_s": round(len(edited) / sr, 3)}

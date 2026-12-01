import numpy as np
import soundfile as sf

from .utils import ensure_dir, read_json, write_json


def load_rms(audio, sr, hop_ms):
    hop = max(1, int(hop_ms / 1000 * sr))
    if len(audio) < hop * 2:
        return np.array([1e-8]), hop / sr
    frames = audio[:len(audio) // hop * hop].reshape(-1, hop)
    values = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return values, hop / sr


def snap_time(time, lo, hi, step, rms):
    a = max(0, int((time + lo) / step))
    b = min(len(rms), int((time + hi) / step))
    if b <= a:
        return max(0.0, time)
    smoothed = np.convolve(rms[a:b], np.ones(3) / 3, mode="same")
    return (a + int(np.argmin(smoothed))) * step


def room_tone(audio, sr, silences, duration, level_db):
    channels = audio.shape[1] if audio.ndim > 1 else 1
    for silence in silences:
        length = silence["end"] - silence["start"]
        if length < 0.2:
            continue
        start = int(silence["start"] * sr)
        count = min(int(duration * sr), int(length * sr) - 1, len(audio) - start)
        if count > 0:
            segment = audio[start:start + count].copy()
            if segment.ndim == 1:
                segment = segment[:, None]
            return segment * 10 ** (level_db / 20)
    count = int(duration * sr)
    rng = np.random.default_rng(0)
    return np.repeat(rng.normal(0, 10 ** (level_db / 20), count)[:, None], channels, axis=1)


def run(voice_path, work_dir, cfg):
    work = ensure_dir(work_dir)
    qa = read_json(work / "qa.json")
    silences = read_json(work / "silences.json")
    local = read_json(work / "asr_local.json")
    edit_cfg = cfg["edit"]
    keep_ranges = qa["keep_ranges"]
    if cfg.get("stutter", {}).get("enabled", True):
        from . import stage4b_stutter
        keep_ranges, stutter_events = stage4b_stutter.remove_stutters(
            keep_ranges, local["words"], cfg)
        write_json(work / "stutter_events.json", {
            "count": len(stutter_events), "events": stutter_events,
        })
    audio, sr = sf.read(str(voice_path), dtype="float32", always_2d=True)
    rms, step = load_rms(audio[:, 0], sr, edit_cfg["snap_ms"])
    fade = max(1, int(edit_cfg["fade_ms"] / 1000 * sr))
    gap_samples = int(edit_cfg["gap_s"] * sr)
    tone = room_tone(audio, sr, silences, edit_cfg["gap_s"] + 0.05, edit_cfg["room_tone_db"])

    output, pieces, cursor = [], [], 0.0
    for index, span in enumerate(keep_ranges):
        start = snap_time(span["start"] - 0.06, -0.08, 0.08, step, rms)
        end = snap_time(span["end"] + 0.08, -0.08, 0.08, step, rms)
        start = max(0.0, min(start, len(audio) / sr))
        end = max(start + 0.02, min(end, len(audio) / sr))
        segment = audio[int(start * sr):int(end * sr)].copy()
        if len(segment) < fade * 4:
            continue
        f = min(fade, len(segment) // 4)
        ramp = np.linspace(0, 1, f, dtype="float32")[:, None]
        segment[:f] *= ramp
        segment[-f:] *= ramp[::-1]
        pieces.append({
            "index": index, "orig_a": round(start, 3), "orig_b": round(end, 3),
            "new_a": round(cursor, 3), "words": span["words"], "text": span["text"][:160],
        })
        output.append(segment)
        cursor += len(segment) / sr
        if index < len(keep_ranges) - 1 and gap_samples > 0:
            gap = tone[:gap_samples] if len(tone) >= gap_samples else np.resize(tone, (gap_samples, audio.shape[1]))
            output.append(gap)
            cursor += len(gap) / sr

    if not output:
        raise RuntimeError("no audio pieces survived the edit")
    edited = np.concatenate(output, axis=0)
    edited_path = work / "voice_edited.wav"
    sf.write(str(edited_path), edited, sr)
    write_json(work / "edl.json", {
        "source": str(voice_path), "sample_rate": sr, "pieces": pieces,
        "duration_s": round(len(edited) / sr, 3),
    })

    edited_words = []
    for piece in pieces:
        for word_index in piece["words"]:
            word = local["words"][word_index]
            offset = word["start"] - piece["orig_a"]
            clipped = min(word["end"] - word["start"], piece["orig_b"] - piece["orig_a"] - max(0.0, offset))
            edited_words.append({
                "word": word["word"],
                "start": round(piece["new_a"] + max(0.0, offset), 3),
                "end": round(piece["new_a"] + max(0.0, offset) + max(0.0, clipped), 3),
            })
    edited_words.sort(key=lambda w: w["start"])
    write_json(work / "edited_words.json", edited_words)
    return {"edl": work / "edl.json", "wav": edited_path, "duration_s": round(len(edited) / sr, 3), "pieces": len(pieces)}

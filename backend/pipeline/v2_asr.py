from .utils import (
    canonical_tokens, difflib_sequence_matcher, ensure_dir, hf_models_env,
    norm_chars, write_json,
)

PROMPT = (
    "Um, uh, er, hmm, you know, like. The speaker sometimes repeats words, stutters, "
    "and restarts sentences. Transcribe exactly what is said, including fillers, "
    "stutters, false starts and repeated words."
)


def _faster_words(path, cfg):
    hf_models_env()
    from faster_whisper import WhisperModel
    asr_cfg = cfg["v2"]["asr"]
    model = WhisperModel(
        asr_cfg.get("model", "small.en"),
        device="auto",
        compute_type=asr_cfg.get("compute_type", "int8"),
    )
    segments, _ = model.transcribe(
        str(path),
        language=cfg.get("language", "en"),
        initial_prompt=asr_cfg.get("initial_prompt", PROMPT),
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    words = []
    for segment in segments:
        for word in segment.words or []:
            words.append({
                "word": word.word,
                "start": round(float(word.start), 3),
                "end": round(float(word.end), 3),
                "probability": round(float(word.probability), 3) if word.probability else None,
            })
    return words


def _crisper_words(path, cfg):
    from crisperwhisper import CrisperWhisperModel
    asr_cfg = cfg["v2"]["asr"]
    model = CrisperWhisperModel(asr_cfg.get("crisper_model", "small"))
    result = model.transcribe(
        str(path),
        language=cfg.get("language", "en"),
        mode="verbatim",
        word_timestamps=True,
        word_confidence=True,
    )
    words = []
    for word in result.words:
        words.append({
            "word": word.word,
            "start": round(float(word.start), 3),
            "end": round(float(word.end), 3),
            "probability": round(float(word.probability), 3) if word.probability else None,
        })
    return words


def _stable_repeat_ids(words, max_words):
    try:
        from stable_whisper.result import WhisperResult
    except Exception:
        from .stage4b_stutter import NUMBERS
        return {
            word["id"] for index, word in enumerate(words[:-1])
            if norm_chars(word["word"]) == norm_chars(words[index + 1]["word"])
            and norm_chars(word["word"]) not in NUMBERS
        }, "fallback"

    segment = {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": " ".join(word["word"] for word in words),
        "words": [{
            "word": word["word"], "start": word["start"], "end": word["end"],
            "probability": word.get("probability"),
        } for word in words],
    }
    result = WhisperResult([segment])
    result.remove_repetition(max_words, verbose=False)
    remaining = result.to_dict()["segments"][0]["words"]
    original = [norm_chars(word["word"]) for word in words]
    kept_text = [norm_chars(word["word"]) for word in remaining]
    keep_positions = set()
    for tag, i1, i2, _, _ in difflib_sequence_matcher(original, kept_text).get_opcodes():
        if tag in ("equal", "replace"):
            keep_positions.update(range(i1, i2))
    repeat_ids = {
        word["id"] for position, word in enumerate(words) if position not in keep_positions
    }
    return repeat_ids, "stable-ts"


def transcribe(path, cfg, mark_repeats=True):
    engine = cfg["v2"]["asr"].get("engine", "faster")
    if engine == "crisper":
        words = _crisper_words(path, cfg)
    else:
        words = _faster_words(path, cfg)
    for index, word in enumerate(words):
        word["id"] = index
    repeat_ids, detector = (set(), None)
    if mark_repeats:
        repeat_ids, detector = _stable_repeat_ids(
            words, cfg["v2"]["asr"].get("stable_repetition_max_words", 4))
    return words, repeat_ids, {"engine": engine, "repeat_detector": detector}


def run(voice_path, work_dir, cfg):
    work = ensure_dir(work_dir)
    words, repeat_ids, meta = transcribe(voice_path, cfg, mark_repeats=True)
    payload = {
        "source": str(voice_path), "engine": meta["engine"],
        "repeat_detector": meta["repeat_detector"],
        "prompt": cfg["v2"]["asr"].get("initial_prompt", PROMPT),
        "words": words, "repeat_ids": sorted(repeat_ids),
        "text": " ".join(word["word"] for word in words),
    }
    write_json(work / "v2_verbatim.json", payload)
    return payload

from pathlib import Path

import yaml

from .utils import ensure_dir

DEFAULT_CONFIG = {
    "language": "en",
    "asr": {
        "local_model": "small.en",
        "compute_type": "int8",
        "gemini_model": "gemini-3.5-transcribe",
        "gemini_enabled": True,
    },
    "qa": {
        "min_coverage": 0.82,
        "max_pace_wps": 3.3,
        "min_pace_wps": 1.8,
        "max_silence_s": 0.8,
        "max_gap_s": 0.45,
        "match_threshold": 0.75,
        "time_tolerance_s": 0.5,
    },
    "edit": {
        "fade_ms": 8,
        "gap_s": 0.12,
        "snap_ms": 2.5,
        "room_tone_db": -34.0,
    },
    "audio": {
        "target_lufs": -14,
        "true_peak_db": -1.5,
        "lra": 8,
        "highpass_hz": 75,
        "denoise": "deepfilternet3",
    },
    "llm": {
        "provider": "gemini",
        "model": None,
        "temperature": 0.1,
    },
    "video": {
        "black_on_mismatch": True,
        "crf": 18,
    },
    "v2": {
        "asr": {
            "engine": "faster",
            "model": "small.en",
            "compute_type": "int8",
            "crisper_model": "small",
            "stable_repetition_max_words": 4,
            "initial_prompt": (
                "Um, uh, er, hmm, you know, like. The speaker sometimes repeats words, "
                "stutters, and restarts sentences. Transcribe exactly what is said, "
                "including fillers, stutters, false starts and repeated words."
            ),
        },
        "planner": {"max_cut_ratio": 0.45},
        "render": {
            "pad_s": 0.05, "snap_ms": 5, "max_snap_s": 0.12,
            "fade_ms": 12, "gap_s": 0.12, "room_tone_db": -34.0,
        },
        "verify": {"enabled": True, "retry_once": False, "max_gram": 6},
    },
}


def deep_merge(base, override):
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path=None):
    cfg = deep_merge(DEFAULT_CONFIG, {})
    if path and Path(path).exists():
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return cfg

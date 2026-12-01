import shutil

from .utils import MODELS_DIR, ensure_dir, run as shell


def try_deepfilter(source, target):
    binary = MODELS_DIR / "bin" / "deep-filter"
    if binary.exists():
        try:
            outdir = target.parent / "df_binary_out"
            shutil.rmtree(outdir, ignore_errors=True)
            ensure_dir(outdir)
            shell([binary, "-o", outdir, source])
            produced = outdir / source.name
            if not produced.exists():
                candidates = sorted(outdir.glob("*.wav"))
                produced = candidates[0] if candidates else None
            if produced and produced.exists():
                shutil.move(str(produced), str(target))
                shutil.rmtree(outdir, ignore_errors=True)
                return True, None
        except Exception as exc:
            error = str(exc)[:300]
    else:
        error = "deep-filter binary not found"
    try:
        import numpy as np
        import soundfile as sf
        from df import enhance, init_df
        model, df_state, *_ = init_df()
        audio, sr = sf.read(str(source), dtype="float32", always_2d=True)
        if sr != 48000:
            return False, f"unexpected sample rate {sr}"
        enhanced = enhance(model, df_state, audio.T)
        if hasattr(enhanced, "detach"):
            enhanced = enhanced.detach().cpu().numpy()
        enhanced = np.asarray(enhanced, dtype="float32")
        if enhanced.ndim == 1:
            enhanced = enhanced[None, :]
        sf.write(str(target), enhanced.T, 48000)
        return True, None
    except Exception as exc:
        return False, f"{error} | python: {str(exc)[:200]}"


def run(work_dir, output_dir, cfg, source_name="voice_edited.wav",
        clean_name="voice_clean.wav", report_name="enhance_report.json"):
    work = ensure_dir(work_dir)
    output = ensure_dir(output_dir)
    source = work / source_name
    df_in = work / f"df_in_{source_name}"
    df_out = work / f"df_out_{source_name}"
    clean = output / clean_name
    c16 = work / f"c16_{clean_name}"
    shell([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
        "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(df_in),
    ])
    ok, error = try_deepfilter(df_in, df_out)
    if not ok:
        df_out = df_in
    audio_cfg = cfg["audio"]
    filters = [f"highpass=f={audio_cfg.get('highpass_hz', 75)}"]
    if not ok:
        filters.append("afftdn=nr=10:nf=-46")
    filters.extend([
        "acompressor=threshold=-26dB:ratio=2.5:attack=10:release=150:makeup=2",
        f"loudnorm=I={audio_cfg.get('target_lufs', -14)}:TP={audio_cfg.get('true_peak_db', -1.5)}:LRA={audio_cfg.get('lra', 8)}",
        "alimiter=limit=0.95",
    ])
    shell([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(df_out),
        "-af", ",".join(filters), "-ar", "44100", "-ac", "2", str(clean),
    ])
    shell([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(clean),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(c16),
    ])
    report = {
        "denoiser": "deepfilternet3" if ok else "ffmpeg:afftdn",
        "denoise_error": error,
        "clean_wav": str(clean),
        "c16_wav": str(c16),
        "filters": filters,
    }
    from .utils import write_json
    write_json(work / report_name, report)
    return report

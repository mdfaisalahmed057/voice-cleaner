import argparse
import json
import os
import sys
import time
import traceback
import zipfile
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.pipeline import config as config_module
from backend.pipeline import stage5_enhance, v2_asr, v2_planner, v2_render, v2_verify
from backend.pipeline.utils import parse_script


def save_status(job_dir, status):
    target = job_dir / "status.json"
    temp = job_dir / "status.json.tmp"
    status["updated"] = round(time.time(), 3)
    temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    os.replace(temp, target)


def make_report_zip(job_dir):
    work = job_dir / "work"
    output = job_dir / "output"
    archive = output / "reports.zip"
    sources = [
        (output / "v2_qa_report.md", "v2_qa_report.md"),
        (output / "v2_verify_report.md", "v2_verify_report.md"),
        (output / "v2_re_record.txt", "v2_re_record.txt"),
        (output / "v2_enhance_report.json", "v2_enhance_report.json"),
        (work / "v2_edl.json", "v2_edl.json"),
        (work / "v2_plan.json", "v2_plan.json"),
    ]
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for source, name in sources:
            if source.exists():
                bundle.write(source, name)
    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    job_dir = Path(args.job_dir).resolve()
    work = job_dir / "work"
    output = job_dir / "output"
    voice = work / "voice.wav"
    status = {"state": "running", "progress": 0, "stage": "starting", "logs": [], "error": None}

    def log(message, progress=None):
        status["logs"].append(f"{time.strftime('%H:%M:%S')} {message}")
        if len(status["logs"]) > 200:
            status["logs"] = status["logs"][-200:]
        if progress is not None:
            status["progress"] = progress
        save_status(job_dir, status)

    save_status(job_dir, status)
    try:
        cfg = config_module.load_config(args.config)
        cfg["llm"]["provider"] = args.provider
        if args.model:
            cfg["llm"]["model"] = args.model
        lines = parse_script(job_dir / "input" / "script.txt")
        if not lines:
            raise RuntimeError("script is empty")

        status["stage"] = "transcribing"
        log("Transcribing audio locally with Whisper...", 10)
        verbatim = v2_asr.run(voice, work, cfg)
        log(f"Transcribed {len(verbatim['words'])} words "
            f"({len(verbatim['repeat_ids'])} repeat candidates)", 30)

        status["stage"] = "planning"
        log("Planning cuts (LLM judging enabled)" if args.provider != "none"
            else "Planning cuts with local rules only", 40)
        plan = v2_planner.run(lines, work, output, cfg)
        llm_state = plan.get("llm", {})
        if llm_state.get("available"):
            log(f"LLM verdict received from {llm_state.get('provider')}", 55)
        else:
            log(f"LLM unavailable ({llm_state.get('error')}); using local rules", 55)
        log(f"Plan: {plan['cut_count']} words to cut", 60)

        status["stage"] = "rendering"
        log("Rendering edited audio...", 70)
        rendered = v2_render.run(voice, work, cfg)
        log(f"Rendered {rendered['pieces']} pieces ({rendered['duration_s']}s)", 78)

        status["stage"] = "verifying"
        log("Re-transcribing result to check for repeats...", 85)
        verified = v2_verify.run(work, output, cfg, apply=False)
        log(f"Verification: {verified['count']} repeats remaining", 90)

        status["stage"] = "enhancing"
        log("Denoising and normalising audio...", 94)
        enhanced = stage5_enhance.run(
            work, output, cfg, source_name="v2_edited.wav",
            clean_name="voice_clean_v2.wav", report_name="v2_enhance_report.json")
        log(f"Enhanced with {enhanced['denoiser']}", 98)

        make_report_zip(job_dir)
        status.update({
            "state": "done",
            "progress": 100,
            "stage": "finished",
            "summary": {
                "words": len(verbatim["words"]),
                "cuts": plan["cut_count"],
                "remaining_repeats": verified["count"],
                "duration_s": rendered["duration_s"],
                "denoiser": enhanced["denoiser"],
            },
        })
        log("Done. Your cleaned audio is ready.", 100)
    except Exception as exc:
        status.update({
            "state": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "stage": "failed",
            "traceback": traceback.format_exc()[-2000:],
        })
        log(f"Failed: {exc}")
    finally:
        save_status(job_dir, status)


if __name__ == "__main__":
    main()

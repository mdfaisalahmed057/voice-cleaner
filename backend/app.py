import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

APP_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = APP_ROOT / "backend"
FRONTEND_ROOT = APP_ROOT / "frontend"
JOBS_ROOT = APP_ROOT / "jobs"
CONFIG_PATH = BACKEND_ROOT / "config.yaml"
MAX_AUDIO_BYTES = 300 * 1024 * 1024
MAX_SCRIPT_CHARS = 50000
PROVIDERS = {"gemini", "groq", "openrouter", "none"}
KEY_NAMES = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
DOWNLOADS = {
    "audio": "voice_clean_v2.wav",
    "reports": "reports.zip",
}

app = FastAPI(title="Voice Cleaner", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=FRONTEND_ROOT), name="static")


def job_path(job_id):
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        raise HTTPException(status_code=400, detail="invalid job id")
    path = JOBS_ROOT / job_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="job not found")
    return path


def read_status(job_dir):
    path = job_dir / "status.json"
    if not path.exists():
        return {"state": "queued", "progress": 0, "stage": "queued", "logs": [], "error": None}
    return json.loads(path.read_text(encoding="utf-8"))


def convert_audio(raw, wav):
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vn",
         "-ac", "1", "-c:a", "pcm_s16le", str(wav)],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read the audio file: {result.stderr[:300]}")


@app.get("/")
def index():
    return FileResponse(FRONTEND_ROOT / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "ffmpeg": shutil.which("ffmpeg") is not None}


@app.post("/api/jobs")
async def create_job(
    voice: UploadFile = File(...),
    script: str = Form(...),
    provider: str = Form("gemini"),
    api_key: str = Form(""),
    model: str = Form(""),
):
    provider = provider.strip().lower()
    if provider not in PROVIDERS:
        raise HTTPException(status_code=400, detail="unsupported provider")
    api_key = api_key.strip()
    model = model.strip()[:120]
    if provider != "none" and not api_key:
        raise HTTPException(status_code=400, detail="API key is required for this provider")
    if len(script.strip()) > MAX_SCRIPT_CHARS:
        raise HTTPException(status_code=400, detail="script is too long")
    if not [line for line in script.splitlines() if line.strip() and not line.startswith("#")]:
        raise HTTPException(status_code=400, detail="script is empty")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    (job_dir / "input").mkdir(parents=True)
    (job_dir / "work").mkdir()
    (job_dir / "output").mkdir()

    suffix = Path(voice.filename or "voice.wav").suffix.lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".webm"}:
        suffix = ".wav"
    raw = job_dir / "input" / ("upload" + suffix)
    size = 0
    with raw.open("wb") as handle:
        while True:
            chunk = await voice.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_AUDIO_BYTES:
                handle.close()
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(status_code=413, detail="audio file is too large")
            handle.write(chunk)
    if size == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="audio file is empty")

    try:
        await run_in_threadpool(convert_audio, raw, job_dir / "work" / "voice.wav")
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc))
    (job_dir / "input" / "script.txt").write_text(script, encoding="utf-8")

    env = os.environ.copy()
    for name in KEY_NAMES.values():
        env.pop(name, None)
    if provider != "none":
        env[KEY_NAMES[provider]] = api_key

    log_path = job_dir / "server.log"
    with log_path.open("w") as log_file:
        subprocess.Popen(
            [sys.executable, "-m", "backend.worker", "--job-dir", str(job_dir),
             "--config", str(CONFIG_PATH), "--provider", provider, "--model", model],
            cwd=APP_ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return read_status(job_path(job_id))


@app.get("/api/jobs/{job_id}/files/{kind}")
def get_file(job_id: str, kind: str):
    name = DOWNLOADS.get(kind)
    if not name:
        raise HTTPException(status_code=404, detail="file not found")
    path = job_path(job_id) / "output" / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="file is not ready")
    return FileResponse(path, filename=name)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job_dir = job_path(job_id)
    shutil.rmtree(job_dir, ignore_errors=True)
    return {"deleted": True}

# Voice Cleaner

A local, browser-based tool for cleaning voice recordings. Upload audio, paste the
intended script, and the app removes stutters, false starts and repeated takes, then
denoises and normalises the audio. All processing runs on your machine; the browser is
only the UI.

## Features

- Local verbatim transcription with [`faster-whisper`](https://github.com/guillaumekln/faster-whisper) (`small.en`, word-level timings).
- Optional LLM-assisted cut decisions via **Gemini**, **Groq** or **OpenRouter**. Without a key, local repeat/filler rules are used.
- Low-energy cut points with short fades and room-tone gaps for natural-sounding edits.
- Verification pass that re-transcribes the result and reports remaining repeats.
- DeepFilterNet3 denoising on Linux x86_64, with an automatic ffmpeg `afftdn` fallback on Windows/macOS.
- Downloadable cleaned WAV plus a ZIP containing the QA report, re-record list and edit list.

## How it works

1. The upload is converted to mono 16-bit WAV with `ffmpeg`.
2. `faster-whisper` transcribes it verbatim and marks repeats, fillers and false starts.
3. If an API key was supplied, the script and word timings are sent to the selected LLM provider for a cut decision; otherwise local rules are applied.
4. The original audio is cut at low-energy points with fades and room tone.
5. The result is re-transcribed to verify that repeats are gone.
6. DeepFilterNet3 (or ffmpeg `afftdn`) denoises the audio, then compression/loudness normalisation is applied.
7. The UI offers `voice_clean_v2.wav` and `reports.zip` for download.

## Requirements

- Python **3.10–3.12** (3.11 recommended)
- `ffmpeg` and `ffprobe` on `PATH`
- About 1 GB free disk for the first run (Whisper model is downloaded into `models/hub/`, which is gitignored)
- Optional API key from Gemini, Groq or OpenRouter

Install ffmpeg if needed:

```bash
# Windows
winget install Gyan.FFmpeg

# macOS
brew install ffmpeg

# Debian / Ubuntu
sudo apt install ffmpeg
```

## Quick start

Clone the repository:

```bash
git clone https://github.com/mdfaisalahmed057/voice-cleaner.git
cd voice-cleaner
```

### Windows

```bat
start.bat
```

### Linux / macOS

```bash
chmod +x start.sh
./start.sh
```

Then open <http://127.0.0.1:8000> in your browser.

The first launch creates a virtual environment and installs dependencies from
`requirements.txt`. The first job downloads the Whisper `small.en` model into `models/`.
Internet access is needed only for dependency/model downloads and for the optional LLM call.

Environment overrides:

```bash
VENV=/path/to/venv ./start.sh   # Linux/macOS
PORT=9000 ./start.sh            # Linux/macOS
```

```bat
set VENV=C:\path\to\venv && start.bat
set PORT=9000 && start.bat
```

## Using the app

1. A popup asks for an API key. Choose a provider, paste a key, and optionally set a model. Choose **Skip** to use local rules only.
2. Upload an audio file: WAV, MP3, M4A, FLAC, OGG, AAC, WMA or WEBM (max 300 MB).
3. Paste the intended script, one sentence per line, or load a `.txt` file (max 50,000 characters).
4. Click **Clean voice** and follow the live progress log.
5. Download the cleaned WAV and the reports ZIP.

## Privacy

- Audio never leaves your machine; it is only sent to the local FastAPI server.
- The API key entered in the popup is attached to **that job only**, lives in the job's child-process environment, and is never written to disk or browser storage. It is cleared from the page when the job starts.
- If you supply a key, the script and word timings are sent to that LLM provider for the cut decision. Review the provider's data policy before using it.
- Job folders are temporary. Remove them with `DELETE /api/jobs/{id}` or by clearing `jobs/`.

## Project structure

```
voice-cleaner/
├── backend/
│   ├── app.py                  FastAPI server: upload / status / download API
│   ├── worker.py               isolated process per job, writes status.json
│   ├── llm.py                  Gemini / Groq / OpenRouter provider helper
│   ├── config.yaml             pipeline settings (thresholds, models, fades)
│   └── pipeline/               v2 pipeline modules (ASR, planner, render, verify)
├── frontend/
│   ├── index.html              UI, including the API-key popup
│   ├── app.js                  upload, polling and downloads
│   └── styles.css
├── models/bin/deep-filter      bundled DeepFilterNet3 binary (Linux x86_64)
├── jobs/                       per-job input / work / output (gitignored)
├── requirements.txt
├── start.sh                    launcher for Linux / macOS
├── start.bat                   launcher for Windows
├── LICENSE
└── README.md
```

## Configuration

Edit `backend/config.yaml` to change the Whisper model, cut ratio, fade/gap lengths,
loudness target, denoiser or verification settings. These options are not exposed in the UI.

## HTTP API

The UI uses these endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Server status and ffmpeg availability |
| `POST` | `/api/jobs` | Create a job (`voice`, `script`, `provider`, `api_key`, `model`) |
| `GET` | `/api/jobs/{id}` | Poll job status, progress, logs and summary |
| `GET` | `/api/jobs/{id}/files/audio` | Download the cleaned WAV |
| `GET` | `/api/jobs/{id}/files/reports` | Download the reports ZIP |
| `DELETE` | `/api/jobs/{id}` | Delete a job folder |

## Development

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app:app --reload --app-dir . --host 127.0.0.1 --port 8000
```

Frontend files are served directly by FastAPI from `frontend/`; there is no separate
Node.js build step.

## Troubleshooting

- **`ffmpeg could not read the audio file`** — ffmpeg is missing or the file is corrupt.
- **Slow LLM verdict** — choose a smaller/faster model in the popup, or choose Skip.
- **`LLM unavailable` in the log** — the key/model was rejected; local rules were used and audio is still produced.
- **DeepFilterNet not available** — the app falls back to ffmpeg `afftdn`. Check that `models/bin/deep-filter` is executable. The bundled binary is Linux x86_64 only; Windows/macOS always use `afftdn` unless you install DeepFilterNet yourself.
- **Unsupported Python version during install** — use Python 3.10–3.12. On Windows, the launcher tries `py -3.10`, `py -3.11`, `py -3.12`, then `python`.

## Credits

The audio pipeline comes from the local `video_pipeline` project. It uses
`faster-whisper`, `stable-ts`, `soundfile`, DeepFilterNet and ffmpeg. The bundled
`deep-filter` binary is distributed upstream by the Rikorose/DeepFilterNet project;
Whisper models are downloaded from Hugging Face at runtime. Check each project's license
before redistributing model files.

## License

MIT — see [LICENSE](LICENSE).

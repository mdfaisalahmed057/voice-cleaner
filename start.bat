@echo off
setlocal
cd /d "%~dp0"

if "%VENV%"=="" set "VENV=%~dp0venv"
if "%PORT%"=="" set "PORT=8000"

if not exist "%VENV%\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.10 -m venv "%VENV%" 2>nul
    if not exist "%VENV%\Scripts\python.exe" py -3.11 -m venv "%VENV%"
    if not exist "%VENV%\Scripts\python.exe" py -3.12 -m venv "%VENV%"
    if not exist "%VENV%\Scripts\python.exe" python -m venv "%VENV%"
)

set "PY=%VENV%\Scripts\python.exe"
if not exist "%PY%" (
    echo Could not create a Python virtual environment.
    echo Install Python 3.10-3.12 from https://www.python.org/downloads/ and try again.
    exit /b 1
)

echo Installing dependencies...
"%PY%" -m pip install -q --upgrade pip
"%PY%" -m pip install -q -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Dependency installation failed.
    exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [warning] ffmpeg is not on PATH.
    echo           Install it with: winget install Gyan.FFmpeg
)

set "PYTHONPATH=%~dp0"
echo Voice Cleaner running at http://127.0.0.1:%PORT%
"%PY%" -m uvicorn backend.app:app --app-dir "%~dp0" --host 127.0.0.1 --port %PORT%

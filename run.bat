@echo off
rem One-command start for Windows: creates a private Python environment on first run, then starts DuckTalk.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First run: creating a Python environment ...
    py -3 -m venv .venv || python -m venv .venv || (echo Python 3.10+ is required. Install it from python.org & pause & exit /b 1)
    ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt || (echo Installing packages failed & pause & exit /b 1)
)
".venv\Scripts\python.exe" run.py
pause

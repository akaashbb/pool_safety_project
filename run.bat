@echo off
echo ============================================================
echo Starting Pool Safety Monitoring System...
echo ============================================================
if exist .venv\Scripts\python.exe (
    echo Using virtual environment ^(.venv^)
    .venv\Scripts\python.exe main.py
) else (
    echo Using system Python
    python main.py
)
pause

@echo off
title ReviewLens Pro - Team Molotov
cd /d "%~dp0"

echo ========================================
echo     ReviewLens Pro - Team Molotov
echo ========================================

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo Please install Python 3.12 first.
    start "" "https://www.python.org/downloads/"
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)

if not exist ".venv\reviewlens_ready" (
    echo Installing required libraries...
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    echo ready > ".venv\reviewlens_ready"
)

echo Starting ReviewLens Pro...
.venv\Scripts\python.exe -m streamlit run app.py --server.headless=false
if errorlevel 1 goto failed
exit /b 0

:failed
echo Setup or startup failed. Check the errors above.
pause
exit /b 1

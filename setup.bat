@echo off
setlocal
cd /d "%~dp0"

set "PY310=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not exist "%PY310%" (
    where py >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Python 3.10 not found at "%PY310%".
        echo Install Python 3.10 from https://www.python.org/downloads/ and re-run setup.bat.
        pause
        exit /b 1
    )
    set "PY_CMD=py -3.10"
) else (
    set "PY_CMD=%PY310%"
)

echo Creating Python 3.10 virtual environment in .venv ...
if not exist ".venv\Scripts\python.exe" (
    if exist "%PY310%" (
        "%PY310%" -m venv .venv
    ) else (
        py -3.10 -m venv .venv
    )
    if errorlevel 1 (
        echo ERROR: Could not create virtual environment.
        pause
        exit /b 1
    )
)

echo Upgrading pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo Installing desktop dependencies ...
".venv\Scripts\python.exe" -m pip install --default-timeout=120 --resume-retries 15 -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: Installation failed (possibly a network timeout). Re-run setup.bat to resume from cache.
    pause
    exit /b 1
)

echo.
echo Setup complete! Run "run.bat" to start AI Hand Gestures.
pause

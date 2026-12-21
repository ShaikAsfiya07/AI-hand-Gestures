@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Running setup.bat first...
    call setup.bat
    if errorlevel 1 exit /b 1
)

:menu
cls
echo ==========================================
echo     AI Hand Gestures (A-Z)
echo ==========================================
echo  1. Run Live Webcam Recognition (TF 300x300 + spelling bar)
echo  2. Collect 300x300 Hand Images (A-Z)
echo  3. Train TensorFlow CNN Model (A-Z)
echo  4. Launch Web App (Streamlit)
echo  5. Exit
echo ==========================================
set /p "choice=Enter choice (1-5): "

if "%choice%"=="1" (
    ".venv\Scripts\python.exe" run_webcam.py
    pause
    goto menu
)
if "%choice%"=="2" (
    ".venv\Scripts\python.exe" collect_data.py
    pause
    goto menu
)
if "%choice%"=="3" (
    ".venv\Scripts\python.exe" train_model.py
    pause
    goto menu
)
if "%choice%"=="4" (
    ".venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1
    if errorlevel 1 (
        echo Installing Streamlit web app dependencies...
        ".venv\Scripts\python.exe" -m pip install --default-timeout=120 --resume-retries 15 -r requirements-web.txt
    )
    ".venv\Scripts\python.exe" -m streamlit run app.py
    pause
    goto menu
)
if "%choice%"=="5" exit /b 0
goto menu

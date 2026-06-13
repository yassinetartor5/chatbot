@echo off
echo --- 🏥 Starting MediConnect Web Interface ---
cd /d "%USERPROFILE%\Desktop\projet"

:: Check if the virtual environment exists
if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found!
    pause
    exit
)

echo 1. Activating Virtual Environment...
call venv\Scripts\activate

echo 2. Launching Web Server...
:: IMPORTANT: Replace 'main_app.py' with the EXACT name of your Flask script
python ppp_serveur.py

echo.
echo [INFO] Server stopped.
pause
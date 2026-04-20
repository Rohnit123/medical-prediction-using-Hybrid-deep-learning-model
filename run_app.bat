@echo off
echo ==================================================
echo      AI Disease Prediction System Launcher
echo ==================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not added to PATH.
    echo Please install Python (3.8 or newer) from python.org and check "Add Python to PATH" during installation.
    pause
    exit /b
)

:: Create virtual environment if it doesn't exist
IF NOT EXIST ".venv\Scripts\activate.bat" (
    echo [INFO] First time setup: Creating a virtual environment...
    python -m venv .venv
)

:: Activate the virtual environment
echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat

:: Install dependencies
echo [INFO] Checking dependencies (this might take a minute on the first run)...
python -m pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt >nul 2>&1

:: Run the Streamlit app
echo [INFO] Starting the application...
streamlit run app.py

pause

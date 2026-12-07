@echo off
rem One-time set-up on Windows: virtual environment, packages, full pipeline and tests.
rem Double-click this file, or run it from a terminal in the ColdChainSim folder.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo.
        echo Python was not found. Install Python 3.12 or 3.13 from python.org and tick "Add python.exe to PATH".
        pause
        exit /b 1
    )
)
echo Installing the packages - this takes a few minutes the first time ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Package installation failed - read the messages above.
    pause
    exit /b 1
)
echo Running the simulation on all 1,000 test instances ...
".venv\Scripts\python.exe" run_all.py
".venv\Scripts\python.exe" -m pytest -q
echo.
echo Set-up finished. Double-click start_dashboard.bat to open the dashboard.
pause

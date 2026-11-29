@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    set "PYTHON_CMD="
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>nul
        if not errorlevel 1 set "PYTHON_CMD=py -3"
    )
    if not defined PYTHON_CMD (
        where python >nul 2>nul
        if not errorlevel 1 (
            python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>nul
            if not errorlevel 1 set "PYTHON_CMD=python"
        )
    )
    if not defined PYTHON_CMD goto no_python

    echo Creating a local Python environment...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 goto setup_failed
)

if not exist ".venv\.moba_requirements_ready" (
    echo Installing runtime packages. Internet access is required on first launch.
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade pip
    if errorlevel 1 goto setup_failed
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 goto setup_failed
    type nul > ".venv\.moba_requirements_ready"
)

if exist "models\moba_minimap.pt" (
    ".venv\Scripts\python.exe" -c "import ultralytics" >nul 2>nul
    if errorlevel 1 (
        echo Installing optional YOLO and OC-SORT packages for the custom minimap model.
        ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-training.txt
        if errorlevel 1 goto setup_failed
    )
)

".venv\Scripts\python.exe" app.py
if errorlevel 1 goto app_failed
exit /b 0

:no_python
echo Python 3.11 or newer, 64-bit, was not found.
echo Install Python from https://www.python.org/downloads/windows/ and run this file again.
pause
exit /b 1

:setup_failed
echo Setup failed. Check the Python installation and internet connection, then run again.
pause
exit /b 1

:app_failed
echo The application exited with an error.
pause
exit /b 1

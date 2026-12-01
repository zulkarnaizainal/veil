@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>&1
if errorlevel 1 (
    set "PYTHON=python"
) else (
    set "PYTHON=py -3"
)

%PYTHON% -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>&1
if errorlevel 1 (
    echo Python 3.11 or newer, before 3.15, is required.
    echo Install 64-bit Python from https://www.python.org/downloads/ and try again.
    goto failed
)

%PYTHON% -c "import tkinter" >nul 2>&1
if errorlevel 1 (
    echo Tkinter is missing. Re-run the Python installer and enable Tcl/Tk support.
    goto failed
)

if not exist ".venv\Scripts\python.exe" (
    %PYTHON% -m venv .venv
    if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip install --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements.txt
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip install -r requirements-detector.txt
if errorlevel 1 goto failed

echo.
echo Installation complete. Start Veil with run_windows.bat.
pause
exit /b 0

:failed
echo.
echo Installation failed. Read the error above, then see the Windows setup notes in README.md.
pause
exit /b 1

@echo off
setlocal

set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found: venv\Scripts\python.exe
    exit /b 1
)

echo Stopping SmokeVision AI processes ^(backend ports 8000-8020, frontend port 5173^)...
venv\Scripts\python.exe scripts\stop_smokevision_procs.py
exit /b 0

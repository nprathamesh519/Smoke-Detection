@echo off
setlocal enabledelayedexpansion

set "PROJECT_DIR=%~dp0"
if not exist "%PROJECT_DIR%" (
    echo [ERROR] Project directory not found: %PROJECT_DIR%
    exit /b 1
)
cd /d "%PROJECT_DIR%"

set "APP_MODE=production"
set "FORCE_BUILD=0"
for %%A in (%*) do (
    if /I "%%A"=="--dev" set "APP_MODE=development"
    if /I "%%A"=="--build" set "FORCE_BUILD=1"
)

if "%SMOKE_STARTUP_TIMEOUT%"=="" set "SMOKE_STARTUP_TIMEOUT=180"

if not exist "logs" mkdir "logs"
set "LAUNCHER_LOG=logs\launcher.log"

echo ==================================================
echo   SmokeVision AI Launcher ^(Mode: %APP_MODE%^)
echo ==================================================

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found: venv\Scripts\python.exe
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
python scripts\launcher_helper.py rotate-logs
echo [%DATE% %TIME%] Launcher started mode=%APP_MODE% >> "%LAUNCHER_LOG%"

python scripts\launcher_helper.py lock
if errorlevel 1 (
    echo [WARNING] Another SmokeVision launcher instance is already starting. Waiting 3s...
    ping -n 4 127.0.0.1 >nul
    python scripts\launcher_helper.py lock
    if errorlevel 1 (
        echo [ERROR] Another launcher is still running. Exiting to avoid duplicate startup.
        exit /b 3
    )
)

for /f "tokens=*" %%v in ('python --version 2^>^&1') do set "PY_VER=%%v"
echo [INFO] Python: %PY_VER%

if not exist "main.py" (
    echo [ERROR] Backend entry point main.py not found.
    python scripts\launcher_helper.py unlock
    pause
    exit /b 1
)

if not exist "checkpoints\best_model.pth" (
    echo [WARNING] checkpoints\best_model.pth not found. Backend will start in NOT_TRAINED state.
)

:: Production mode: build React dist only when missing or --build requested
if "%APP_MODE%"=="production" (
    if not exist "frontend\dist\index.html" set "FORCE_BUILD=1"
    if "!FORCE_BUILD!"=="1" (
        if not exist "frontend\node_modules" (
            echo [INFO] Installing frontend packages...
            pushd frontend
            call npm install
            if errorlevel 1 (
                popd
                python scripts\launcher_helper.py unlock
                echo [ERROR] npm install failed.
                pause
                exit /b 1
            )
            popd
        )
        echo [1/4] Building React production bundle ^(frontend\dist^)...
        pushd frontend
        call npm run build
        if errorlevel 1 (
            popd
            python scripts\launcher_helper.py unlock
            echo [ERROR] Frontend production build failed.
            pause
            exit /b 1
        )
        popd
    ) else (
        echo [1/4] Using existing React production bundle ^(frontend\dist^).
    )
) else (
    if not exist "frontend\node_modules" (
        echo [INFO] Installing frontend packages for dev mode...
        pushd frontend
        call npm install
        if errorlevel 1 (
            popd
            python scripts\launcher_helper.py unlock
            echo [ERROR] npm install failed.
            pause
            exit /b 1
        )
        popd
    )
)

:: 2. Select healthy existing SmokeVision backend port or first free port (8000..8020)
set "SELECTED_PORT="
set "REUSE_FLAG=0"
for /f "tokens=1,2 delims=:" %%A in ('python scripts\launcher_helper.py select-port --mode %APP_MODE%') do (
    set "SELECTED_PORT=%%A"
    set "REUSE_FLAG=%%B"
)

if "%SELECTED_PORT%"=="NONE" set "SELECTED_PORT="
if "%SELECTED_PORT%"=="" (
    echo [ERROR] No free backend port found in range 8000-8020.
    python scripts\launcher_helper.py unlock
    pause
    exit /b 2
)

set "SMOKE_BACKEND_PORT=%SELECTED_PORT%"
set "VITE_BACKEND_PROXY_TARGET=http://127.0.0.1:%SMOKE_BACKEND_PORT%"

if "%REUSE_FLAG%"=="1" (
    echo [OK] Reusing healthy SmokeVision backend on port %SMOKE_BACKEND_PORT%.
) else (
    if not "%SMOKE_BACKEND_PORT%"=="8000" (
        echo [INFO] Port 8000 is occupied by another service; selected free port %SMOKE_BACKEND_PORT%.
    )
    echo [2/4] Starting FastAPI server on port %SMOKE_BACKEND_PORT% ^(logs\backend_startup.log^)...
    set "SMOKE_ASYNC_MODEL_LOAD=1"
    start "SmokeVision-Backend" /min cmd /c call venv\Scripts\activate.bat ^& set SMOKE_BACKEND_PORT=%SMOKE_BACKEND_PORT% ^& python -u main.py --mode backend ^> logs\backend_startup.log 2^>^&1
)

:: 3. Wait for real /health readiness
echo [3/4] Waiting for SmokeVision /health on port %SMOKE_BACKEND_PORT% ^(timeout %SMOKE_STARTUP_TIMEOUT%s^)...
set "BE_OK=0"
set /a MAX_POLLS=%SMOKE_STARTUP_TIMEOUT% / 2
for /L %%i in (1,1,%MAX_POLLS%) do (
    set /a ELAPSED=%%i * 2
    python scripts\launcher_helper.py wait-health --port %SMOKE_BACKEND_PORT% >nul 2>&1
    if not errorlevel 1 (
        set "BE_OK=1"
        goto :backend_ready
    )
    if %%i EQU 1 echo        Waiting for Python + PyTorch startup...
    if %%i EQU 10 echo        Still starting ^(cold PyTorch CUDA load can take 20-135s on 8 GB RAM^)... !ELAPSED!s
    if %%i EQU 30 echo        Still waiting for /health... !ELAPSED!s
    if %%i EQU 60 echo        Still waiting for /health... !ELAPSED!s
    ping -n 3 127.0.0.1 >nul
)

:backend_ready
if "%BE_OK%"=="0" (
    echo [ERROR] FastAPI backend did not respond on /health within %SMOKE_STARTUP_TIMEOUT%s.
    if exist "logs\backend_startup.log" powershell -NoProfile -Command "Get-Content 'logs\backend_startup.log' -Tail 15" 2>nul
    python scripts\launcher_helper.py unlock
    pause
    exit /b 1
)

:: Wait briefly for AI_MODELS_READY
set "MSTATE=BACKEND_READY"
for /L %%m in (1,1,15) do (
    for /f "tokens=*" %%s in ('python scripts\launcher_helper.py wait-health --port %SMOKE_BACKEND_PORT% 2^>nul') do set "MSTATE=%%s"
    if "!MSTATE!"=="AI_MODELS_READY" goto :models_done
    if "!MSTATE!"=="AI_MODEL_ERROR" goto :models_done
    if "!MSTATE!"=="BACKEND_ERROR" goto :models_done
    ping -n 2 127.0.0.1 >nul
)
:models_done
echo [OK] FastAPI backend ready ^(state=!MSTATE!^).

if "%APP_MODE%"=="production" (
    python scripts\launcher_helper.py write-runtime --backend-port %SMOKE_BACKEND_PORT% --frontend-port %SMOKE_BACKEND_PORT% --mode production --ready
    set "APP_URL=http://127.0.0.1:%SMOKE_BACKEND_PORT%"
    if /I "%SMOKE_USE_HTTPS%"=="1" if exist "frontend\certs\cert.pem" if exist "frontend\certs\key.pem" set "APP_URL=https://127.0.0.1:%SMOKE_BACKEND_PORT%"

    echo [4/4] Verifying same-origin React app at !APP_URL!...
    python -c "import ssl, sys, urllib.request; ctx=ssl._create_unverified_context(); r=urllib.request.urlopen('!APP_URL!/', timeout=5, context=ctx); sys.exit(0 if (r.status==200 and 'SmokeVision AI' in r.read().decode('utf-8','ignore')) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] FastAPI did not serve React index.html at !APP_URL!/.
        python scripts\launcher_helper.py unlock
        pause
        exit /b 1
    )
) else (
    python scripts\launcher_helper.py write-runtime --backend-port %SMOKE_BACKEND_PORT% --frontend-port 5173 --mode development --ready
    set "APP_URL=http://127.0.0.1:5173"
    if exist "frontend\certs\cert.pem" if exist "frontend\certs\key.pem" set "APP_URL=https://127.0.0.1:5173"

    set "FE_PID="
    for /f "tokens=*" %%p in ('python -c "import psutil; p=next((pr.info['pid'] for pr in psutil.process_iter(['pid','name','cmdline','cwd']) if 'node' in (pr.info.get('name') or '').lower() and 'vite' in ' '.join(pr.info.get('cmdline') or []).lower() and 'smoke' in (pr.info.get('cwd') or '').lower()), ''); print(p)"') do set "FE_PID=%%p"

    if not "!FE_PID!"=="" (
        python -c "import ssl, sys, urllib.request; ctx=ssl._create_unverified_context(); r=urllib.request.urlopen('!APP_URL!/health', timeout=3, context=ctx); sys.exit(0 if r.status==200 else 1)" >nul 2>&1
        if errorlevel 1 (
            echo [INFO] Restarting existing Vite dev server so proxy matches port %SMOKE_BACKEND_PORT%...
            taskkill /PID !FE_PID! /T /F >nul 2>&1
            ping -n 2 127.0.0.1 >nul
            set "FE_PID="
        )
    )

    if "!FE_PID!"=="" (
        echo [4/4] Starting Vite dev server ^(proxying to port %SMOKE_BACKEND_PORT%^)...
        start "SmokeVision-Frontend" /min cmd /c pushd frontend ^& set VITE_BACKEND_PROXY_TARGET=%VITE_BACKEND_PROXY_TARGET% ^& npm run dev ^> ..\logs\frontend_startup.log 2^>^&1
    )

    set "FE_OK=0"
    for /L %%i in (1,1,30) do (
        python -c "import ssl, sys, urllib.request; ctx=ssl._create_unverified_context(); r=urllib.request.urlopen('!APP_URL!/', timeout=2, context=ctx); sys.exit(0 if r.status==200 else 1)" >nul 2>&1
        if not errorlevel 1 (
            set "FE_OK=1"
            goto :dev_ready
        )
        ping -n 2 127.0.0.1 >nul
    )
    :dev_ready
    if "!FE_OK!"=="0" (
        echo [ERROR] Vite dev server did not respond within 30s. Check logs\frontend_startup.log.
        python scripts\launcher_helper.py unlock
        pause
        exit /b 1
    )
)

python scripts\launcher_helper.py unlock
echo.
echo [SUCCESS] SmokeVision AI is running!
echo   Mode     : %APP_MODE%
echo   App URL  : !APP_URL!
echo   Backend  : http://127.0.0.1:%SMOKE_BACKEND_PORT%
echo   Runtime  : runtime\smokevision_runtime.json
echo   Stop     : stop_smokevision.bat
echo [%DATE% %TIME%] Launch succeeded mode=%APP_MODE% url=!APP_URL! backend_port=%SMOKE_BACKEND_PORT% >> "%LAUNCHER_LOG%"

start "" "!APP_URL!"
exit /b 0

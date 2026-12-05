@echo off
set "PYTHONIOENCODING=utf-8"
set "XFORMERS_DISABLE_TRITON=1"

cd /d "S:\test"

echo.
echo ========================================
echo   FLUX 2 + KREA2 TURBO
echo   2x GPU 16GB FP8
echo ========================================
echo.

if exist ".venv\Scripts\python.exe" (
    echo [OK] Virtual environment found
) else (
    echo [INFO] Virtual environment not found. Creating...
    echo.

    where uv >nul 2>nul
    if errorlevel 1 (
        echo [INFO] Installing uv...
        powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
        echo.
    )

    uv venv .venv
    if errorlevel 1 (
        echo [FATAL] Не удалось создать .venv.
        pause
        exit /b 1
    )

    echo.
    echo [OK] Virtual environment created.
    echo [INFO] Run main_menu.py to install dependencies and start.
    echo.
)

.venv\Scripts\python.exe main_menu.py
pause

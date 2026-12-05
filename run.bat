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
    echo [INFO] Launching main_menu.py...
    echo.
    .venv\Scripts\python.exe main_menu.py
) else (
    echo [ERROR] Virtual environment .venv not found
    echo.
    echo Please create it first:
    echo   createvenv.bat
    echo.
    pause
    exit /b 1
)

start py main_menu.py
cmd /k
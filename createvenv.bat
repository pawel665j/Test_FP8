@echo off
chcp 65001 >nul
:: ============================================
::  НАСТРОЙКИ
:: ============================================
set "PROJECT_DIR=S:\test"
set "VENV_NAME=Stvenv"
:: ============================================
::  1. Переход в папку проекта
:: ============================================
cd /d "%PROJECT_DIR%"
if errorlevel 1 (
    echo [ERROR] Папка %PROJECT_DIR% не найдена!
    pause
    exit /b 1
)
:: ============================================
::  2. Удаление СТАРОЙ среды (ИСПРАВЛЕНО: нативная команда CMD)
:: ============================================
if exist "%VENV_NAME%" (
    echo [INFO] Удаление старой среды...
    rmdir /s /q "%VENV_NAME%"
)
:: ============================================
::  3. Создание через UV на глобальном Python 3.12
:: ============================================
where uv >nul 2>nul
if errorlevel 1 (
    echo [INFO] Устанавливаем UV...
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
)
echo [INFO] Используем глобальный Python 3.12...
python --version
echo [INFO] Создаем виртуальное окружение на Python 3.12...
uv venv "%VENV_NAME%" --python 3.12
if errorlevel 1 (
    echo [FATAL] Не удалось создать venv. Проверьте установку Python 3.12.
    pause
    exit /b 1
)
:: ============================================
::  4. Активация и установка (читает настройки из pyproject.toml)
:: ============================================
call "%PROJECT_DIR%\%VENV_NAME%\Scripts\activate.bat"
echo [INFO] Установка зависимостей (стабильный стек CUDA 13.2)...
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
uv pip install -e .
:: ============================================
::  5. Запуск
:: ============================================
echo [INFO] Старт main_menu.py...
python main_menu.py
pause
@echo off
setlocal
cd /d "%~dp0"
title Cricket Face ID - Setup
echo ============================================
echo   Cricket Face ID - one-time setup
echo ============================================
set PYCMD=
py -3 --version >nul 2>&1 && set PYCMD=py -3
if "%PYCMD%"=="" (python --version >nul 2>&1 && set PYCMD=python)
if "%PYCMD%"=="" (
  echo.
  echo [ERROR] Python was not found.
  echo Install Python 3.10 - 3.12 from https://www.python.org/downloads/
  echo IMPORTANT: tick "Add python.exe to PATH" in the installer, then run this file again.
  pause & exit /b 1
)
if not exist venv (
  echo Creating virtual environment...
  %PYCMD% -m venv venv || (echo [ERROR] Could not create virtual environment. & pause & exit /b 1)
)
call venv\Scripts\activate.bat
echo Installing libraries (this can take a few minutes)...
python -m pip install --upgrade pip >nul 2>&1
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo [ERROR] Library installation failed. Check your internet connection and run setup.bat again.
  pause & exit /b 1
)
echo Downloading pretrained face models...
python -m utils.face_engine --download
if errorlevel 1 (
  echo [WARNING] Model download failed. You can retry later from the Admin page.
)
python -c "import config;from utils import training;training.ensure_dirs()"
echo.
echo Setup finished. Now double-click run.bat
pause

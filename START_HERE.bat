@echo off
setlocal
cd /d "%~dp0"
title Cricket Face ID - Server
if not exist venv\Scripts\activate.bat (
  echo First run detected - running setup...
  call setup.bat
  if errorlevel 1 exit /b 1
)
call venv\Scripts\activate.bat
python -c "import flask,cv2,sklearn,numpy,PIL,joblib" >nul 2>&1
if errorlevel 1 (
  echo Missing libraries - reinstalling...
  python -m pip install -r requirements.txt || (echo [ERROR] Install failed. & pause & exit /b 1)
)
if not exist models\classifier.joblib (
  echo No trained model yet. The website will open; go to Admin to add photos and train.
)
python app.py
echo.
echo Server stopped.
pause

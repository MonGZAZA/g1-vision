@echo off
cd /d "%~dp0"
set "VISION_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "VISION_PYTHON=.venv\Scripts\python.exe"
if exist ".venv-rfdetr\Scripts\python.exe" set "VISION_PYTHON=.venv-rfdetr\Scripts\python.exe"
echo Starting local RF-DETR vision at http://127.0.0.1:8107/
"%VISION_PYTHON%" -m vision.service --camera webcam:0 --camera-mount laptop --joints-url none --pose-backend rfdetr --max-fps 30 %*

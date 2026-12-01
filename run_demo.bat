@echo off
REM SkinSense one-click demo (Windows)
cd /d "%~dp0"
python -m pip install -q -r requirements.txt
python run.py demo
pause

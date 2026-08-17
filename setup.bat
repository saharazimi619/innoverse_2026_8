@echo off
REM Stage 1 - installs libraries and downloads models (needs internet)
cd /d "%~dp0"
python setup.py
pause

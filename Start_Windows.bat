@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python -B -I serve.py
) else (
  py -3 -B -I serve.py
)
if errorlevel 1 pause

@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv\Scripts\pythonw.exe" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\install.ps1"
  if errorlevel 1 exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m app.main --demo --data-dir data/demo

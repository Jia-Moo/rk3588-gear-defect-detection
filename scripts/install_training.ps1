param([switch]$CPU)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$env:PYTHONUTF8 = '1'
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) { & "$PSScriptRoot/install.ps1" }
$taskIndex = if ($CPU) { 'https://download.pytorch.org/whl/cpu' } else { 'https://download.pytorch.org/whl/cu128' }
& '.venv/Scripts/python.exe' -m pip install torch==2.7.1 torchvision==0.22.1 --index-url $taskIndex --timeout 30
if ($LASTEXITCODE -ne 0) { throw 'PyTorch download failed. Base GUI remains usable. See README.' }
& '.venv/Scripts/python.exe' -m pip install -r requirements/training.txt
if ($LASTEXITCODE -ne 0) { throw 'Training dependency installation failed.' }
& '.venv/Scripts/python.exe' scripts/diagnose.py
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed.' }

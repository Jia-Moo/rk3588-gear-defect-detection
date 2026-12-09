$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$env:PYTHONUTF8 = '1'
& '.venv/Scripts/python.exe' -m pytest -q --junitxml=runs/verification/tests.xml
exit $LASTEXITCODE

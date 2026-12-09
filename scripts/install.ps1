$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$env:PYTHONUTF8 = '1'
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    $taskVersions = (& py -0p 2>&1) -join "`n"
    if ($taskVersions -match '3\.11') {
        & py -3.11 -m venv .venv
    } elseif ($taskVersions -match '3\.12') {
        & py -3.12 -m venv .venv
    } else {
        throw 'Please install Python 3.11 or 3.12 (64-bit).'
    }
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create virtual environment.' }
}
& '.venv/Scripts/python.exe' -m pip install -r requirements/dev.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
Write-Host 'Ready. Double-click start.bat.'

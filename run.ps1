# hand-portal one-command runner for Windows PowerShell.
# Usage:  .\run.ps1            (webcam)
#         .\run.ps1 video.mp4  (process a video file)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "First run: creating virtual environment..."
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}

$env:PYTHONPATH = "src"
if ($args.Count -ge 1) {
    .\.venv\Scripts\python.exe -m hand_portal --source $args[0]
} else {
    .\.venv\Scripts\python.exe -m hand_portal --source 0
}

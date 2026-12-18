$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

foreach ($tool in @("ffmpeg", "ffprobe")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "$tool must be available on PATH."
    }
}

if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
    & py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11 environment setup failed." }
}

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath ".venv\cleanframe-requirements.txt") -or
    (Get-FileHash requirements.txt).Hash -ne (Get-FileHash ".venv\cleanframe-requirements.txt").Hash) {
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Python dependency installation failed." }
    Copy-Item -LiteralPath requirements.txt -Destination ".venv\cleanframe-requirements.txt"
}

if (-not (Test-Path -LiteralPath "web\out\index.html")) {
    Push-Location -LiteralPath web
    try {
        & npm.cmd ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw "Frontend dependency installation failed." }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    } finally {
        Pop-Location
    }
}

Write-Host "Open http://127.0.0.1:8765 in Edge or Chrome. Press Ctrl+C here to stop."
& $python -m uvicorn cleanframe.app:app --host 127.0.0.1 --port 8765

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
    & py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11 environment setup failed." }
}
& ".venv\Scripts\python.exe" -m pip install onnxruntime==1.23.2
if ($LASTEXITCODE -ne 0) { throw "ONNX Runtime installation failed." }

$modelFolder = Join-Path $PSScriptRoot ".cleanframe\models"
$model = Join-Path $modelFolder "lama.onnx"
$partial = Join-Path $modelFolder "lama.part"
$expectedHash = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
New-Item -ItemType Directory -Path $modelFolder -Force | Out-Null
if (-not (Test-Path -LiteralPath $model) -or (Get-FileHash -LiteralPath $model).Hash -ne $expectedHash) {
    & curl.exe -fL --retry 2 --show-error "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e/lama_fp32.onnx" -o $partial
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $partial).Hash -ne $expectedHash) {
        throw "Model download or checksum verification failed."
    }
    Move-Item -LiteralPath $partial -Destination $model -Force
}
Write-Host "Reconstruction is installed. Refresh the CleanFrame editor."

<# Backend setup for Windows 11 / PowerShell / Python 3.12 (CPU only).
   .\setup.ps1               create .venv, install requirements, create .env, train the baseline synthetic models if missing
   .\setup.ps1 -PrepareData  additionally download LogHub-2k and build data\labels\template_mapping.csv (needs internet)
   Internet is needed once for PyPI and, on first use, for the all-MiniLM-L6-v2 download from Hugging Face. #>
param([switch]$PrepareData)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) { python -m venv .venv }
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Dependency installation failed." -ForegroundColor Red; exit 1 }
if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host "Created .env (demo mode)." }
if (-not (Test-Path "models\synthetic\training_report.json")) { & $py -m training.train --dataset data/processed/synthetic_logs.csv --run-name synthetic }
if ($PrepareData) {
    & $py -m training.prepare_dataset --download
    & $py -m training.prepare_dataset --build-mapping
}
Write-Host "`nDone. Start the API:  .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload   (Swagger: http://localhost:8000/docs)" -ForegroundColor Green

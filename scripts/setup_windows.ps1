# One-time setup on Windows. Run from the repo root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# Works in Windows PowerShell 5.1: native tools that print warnings to stderr (pip, npm, java)
# are not treated as failures; real failures are caught by exit code.
param([string]$TorchIndex = "https://download.pytorch.org/whl/cu128")
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Need($cmd, $hint) {
  if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
    Write-Host "Missing '$cmd'. $hint" -ForegroundColor Red; exit 1
  }
}
function Check($what) {
  if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $what (exit code $LASTEXITCODE)" -ForegroundColor Red; exit 1 }
  Write-Host "ok: $what" -ForegroundColor Green
}
Need java   "Install Java 21+ (any vendor, e.g. Eclipse Temurin 21 from https://adoptium.net)"
Need node   "Install Node.js 22+ (https://nodejs.org)"
Need python "Install Python 3.12 (https://python.org) and tick 'Add to PATH'"
cmd /c "java -version 2>&1"
node -v
python --version

if (-not (Test-Path .venv)) { python -m venv .venv; Check "create .venv" }
.\.venv\Scripts\python -m pip install --upgrade pip --quiet; Check "upgrade pip"
.\.venv\Scripts\python -m pip install torch --index-url $TorchIndex; Check "install PyTorch (CUDA)"
.\.venv\Scripts\python -m pip install -r requirements.txt --quiet; Check "install requirements"
.\.venv\Scripts\python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

Push-Location bridge
cmd /c "npm install --no-fund --no-audit 2>&1"; Check "npm install"
node test_agent.js; Check "bridge tests"
node test_flashback.js; Check "Flashback parser test"
Pop-Location
.\.venv\Scripts\python -m pytest -q tests; Check "Python tests"

New-Item -ItemType Directory -Force server\plugins | Out-Null
New-Item -ItemType Directory -Force logs | Out-Null
if (-not (Test-Path server\server.properties)) { Copy-Item configs\server.properties server\server.properties }
Write-Host ""
Write-Host "Setup done. Next:" -ForegroundColor Green
Write-Host "  1. Download Paper 1.21.11 (papermc.io/downloads) and save it as server\paper.jar"
Write-Host "  2. Download 'Attribute Swap Fixer' (Modrinth) into server\plugins\"
Write-Host "  3. Run scripts\start_server.ps1 (first run asks you to accept the EULA)"

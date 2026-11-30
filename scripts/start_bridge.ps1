# Start a Mineflayer bridge (one bot per arena). Leave this window open.
#   powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1 -Arenas 4
#   powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1 -Arenas 4 -FirstArena 4 -Port 5556 -Speed 2
# -Speed 2 runs the game at 2x; every trainer/evaluator using this bridge must pass --speed 2 too.
# Output is also written to logs\bridge_<port>.log (UTF-8).
param([int]$Arenas = 1, [int]$FirstArena = 0, [int]$Port = 5555, [double]$Speed = 1)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\bridge_$Port.log"
Set-Content -Path $log -Value "" -Encoding UTF8
cmd /c "node bridge\bridge.js --arenas $Arenas --first-arena $FirstArena --port $Port --speed $Speed 2>&1" | ForEach-Object { $_; Add-Content -Path $log -Value $_ -Encoding UTF8 }

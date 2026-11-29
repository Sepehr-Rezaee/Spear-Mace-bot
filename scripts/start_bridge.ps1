# Start the Mineflayer bridge (one bot per arena). Leave this window open.
# Output is also written to logs\bridge.log (UTF-8) so it can be reviewed later.
param([int]$Arenas = 1)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs | Out-Null
Set-Content -Path logs\bridge.log -Value "" -Encoding UTF8
cmd /c "node bridge\bridge.js --arenas $Arenas 2>&1" | ForEach-Object { $_; Add-Content -Path logs\bridge.log -Value $_ -Encoding UTF8 }

# Start the Paper server in server\ (leave this window open; type `stop` to shut it down).
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot -Parent
Set-Location (Join-Path $root server)
if (-not (Test-Path paper.jar)) { Write-Host "server\paper.jar not found. Download Paper 1.21.11 from papermc.io." -ForegroundColor Red; exit 1 }
if (-not (Test-Path eula.txt) -or -not (Select-String -Path eula.txt -Pattern "eula=true" -Quiet)) {
  Write-Host "Read the Minecraft EULA (https://aka.ms/MinecraftEULA). If you agree, create server\eula.txt containing: eula=true" -ForegroundColor Yellow
  exit 1
}
java -Xms2G -Xmx6G -XX:+UseG1GC -jar paper.jar --nogui

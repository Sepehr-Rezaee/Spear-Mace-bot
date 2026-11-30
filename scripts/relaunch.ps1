# Stops every trainer, evaluator and bridge, then opens all three bridges and all three trainers again.
#   powershell -ExecutionPolicy Bypass -File scripts\relaunch.ps1 -Hours 7 -Speed 1 -Tag 1x
# The Paper server and the Minecraft client are left alone. The old bridge logs are copied to logs\before_<Tag>\.
param([double]$Hours = 7, [double]$Speed = 1, [string]$Tag = "1x")
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

if (Test-Path "runs\masked_$Tag") {
  Write-Host "runs\masked_$Tag already exists. Pick another -Tag so the old run is not mixed in."
  exit 1
}

function Stop-Matching($name, $pattern) {
  Get-CimInstance Win32_Process -Filter "Name='$name'" |
    Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -and $_.CommandLine -match $pattern } |
    ForEach-Object {
      Write-Host ("stopping {0} {1}" -f $name, $_.ProcessId)
      Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
}
Stop-Matching "python.exe" "train\.py|evaluate\.py"
Stop-Matching "node.exe" "bridge\.js"
Stop-Matching "cmd.exe" "bridge\.js"
Stop-Matching "powershell.exe" "start_bridge\.ps1|train\.py|evaluate\.py"
Write-Host "Waiting 8 s for the old bots to leave the server..."
Start-Sleep -Seconds 8

New-Item -ItemType Directory -Force "logs\before_$Tag" | Out-Null
Copy-Item "logs\bridge_*.log" "logs\before_$Tag\" -ErrorAction SilentlyContinue

# keep the PC from sleeping on AC power so the runs survive the night
powercfg /change standby-timeout-ac 0
if ($LASTEXITCODE -ne 0) { Write-Host "Could not turn off sleep. Set Sleep to Never in Settings > System > Power." }
else { Write-Host "Sleep on AC power is off (undo later with: powercfg /change standby-timeout-ac 30)" }

& "$PSScriptRoot\launch_overnight.ps1" -Hours $Hours -Speed $Speed -Tag $Tag -WithBridgeA

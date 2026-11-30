# Opens the overnight training windows: bridges, then three trainers side by side.
#   powershell -ExecutionPolicy Bypass -File scripts\launch_overnight.ps1 -Hours 4 -Speed 2
#   -WithBridgeA  also opens bridge A (arenas 0-3, port 5555); without it bridge A must already run at the same -Speed
#   -SkipBridges  (re)starts only the three trainers when the bridges are already running
#   -Tag          names the runs: runs\masked_<Tag>, runs\flat_<Tag>, runs\bc_ppo_<Tag>
param([double]$Hours = 4, [double]$Speed = 2, [string]$Tag = "s1", [switch]$SkipBridges, [switch]$WithBridgeA)
$root = Split-Path $PSScriptRoot -Parent
function Open-Window($title, $cmd) {
  $full = "`$host.UI.RawUI.WindowTitle = '$title'; Set-Location '$root'; $cmd"
  Start-Process powershell -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $full)
}
if (-not $SkipBridges) {
  if ($WithBridgeA) {
    Open-Window "bridge A (arenas 0-3)" "powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1 -Arenas 4 -FirstArena 0 -Port 5555 -Speed $Speed"
  }
  Open-Window "bridge B (arenas 4-7)" "powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1 -Arenas 4 -FirstArena 4 -Port 5556 -Speed $Speed"
  Open-Window "bridge C (arenas 8-11)" "powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1 -Arenas 4 -FirstArena 8 -Port 5557 -Speed $Speed"
  Write-Host "Waiting 30 s for the bots to join..."
  Start-Sleep -Seconds 30
}
Open-Window "masked PPO (arenas 0-3)" ".venv\Scripts\python train.py --mode masked --arenas 4 --speed $Speed --hours $Hours --run-name masked_$Tag"
Open-Window "flat PPO (arenas 4-7)" ".venv\Scripts\python train.py --mode flat --arenas 4 --first-arena 4 --bridge-port 5556 --speed $Speed --hours $Hours --run-name flat_$Tag"
Open-Window "masked PPO + BC (arenas 8-11)" ".venv\Scripts\python train.py --mode masked --arenas 4 --first-arena 8 --bridge-port 5557 --speed $Speed --hours $Hours --init-from runs\bc\bc.pt --critic-warmup 3 --bc-kl 0.5 --run-name bc_ppo_$Tag"
Write-Host "Launched. Runs write to runs\masked_$Tag, runs\flat_$Tag, runs\bc_ppo_$Tag."

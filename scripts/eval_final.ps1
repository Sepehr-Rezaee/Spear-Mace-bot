# Evaluates the three overnight policies at the same time, one window per bridge (deterministic, real time).
#   powershell -ExecutionPolicy Bypass -File scripts\eval_final.ps1
# Needs the server and the three bridges from relaunch.ps1 still running at -Speed 1, and no trainer running.
# Results: runs\eval\masked_night, runs\eval\flat_night, runs\eval\bc_ppo_night (summary.json + episodes.jsonl).
param([int]$Episodes = 100, [string]$Tag = "night")
$root = Split-Path $PSScriptRoot -Parent
function Open-Window($title, $cmd) {
  $full = "`$host.UI.RawUI.WindowTitle = '$title'; Set-Location '$root'; $cmd"
  Start-Process powershell -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $full)
}
Open-Window "eval masked PPO" ".venv\Scripts\python evaluate.py --policy runs\masked_$Tag\final.pt --arenas 4 --first-arena 0 --bridge-port 5555 --speed 1 --episodes $Episodes --tag masked_$Tag"
Open-Window "eval flat PPO" ".venv\Scripts\python evaluate.py --policy runs\flat_$Tag\final.pt --arenas 4 --first-arena 4 --bridge-port 5556 --speed 1 --episodes $Episodes --tag flat_$Tag"
Open-Window "eval masked PPO + BC" ".venv\Scripts\python evaluate.py --policy runs\bc_ppo_$Tag\final.pt --arenas 4 --first-arena 8 --bridge-port 5557 --speed 1 --episodes $Episodes --tag bc_ppo_$Tag"
Write-Host "Opened three evaluation windows. Each prints a summary when it finishes (about 5 to 10 minutes)."

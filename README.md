# Spear-Mace Combat Agent (CS 175)

Masked PPO agent that learns spear-mace PvP in real Java Minecraft 1.21.11 (Paper server,
Mineflayer bot, one environment step per 50 ms game tick). Compared against a hand-written
rule bot, flat PPO without masks, and masked PPO warm-started by behavior cloning from
recorded human fights. First opponent: a no-AI zombie in full Protection IV netherite holding
2 totems. Every fight starts pre-potted (Strength II + Speed II).

Kit (`configs/kit.json`): netherite Protection IV armor (Feather Falling IV boots), netherite spear
(Lunge III, Sharpness V, Unbreaking III), mace (Wind Burst I, Density V), shield (Unbreaking III),
192 wind charges, 22 splash Strength II / Speed II, 3x16 ender pearls, 64 golden apples, 64 steak,
totem in the offhand and in slot 9. In game: `/kit` replaces your inventory with it, `/kitfight`
also applies the fight-start effects (operator only; `op <name>` in the server console).

## Final submission (CS 175)

Gradescope gets `FinalReport.pdf`; this repository stands in for `project.zip`. Each item the template asks for:

| Item | Where | One-line description |
|---|---|---|
| Report | `FinalReport.pdf` | Final report (7 pages + references + appendix) |
| Notebook | `project.ipynb` | Runs in about 2 s on a CPU from the repo root: results table, training curves, kill-time tests vs. my fights, a real action mask, trained policies on my recorded states |
| Notebook HTML | `project.html` | The notebook with all cell outputs |
| Data | `notebook_data/human_fights_bc.npz` | 4,039 ticks (state, action, mask) from my 19 BC fights (185 KB) |
| Data | `notebook_data/eval_kill_times.json` | Per-fight kill times from the greedy test fights (rule bot and the three learners) |
| Data | `results/` | Training logs, final policies (`final.pt`), evaluation summaries, my parsed fights (see `results/README.md`) |
| Code (src) | `spearmace/`, `bridge/`, `scripts/`, `tests/`, `train.py`, `evaluate.py` | All code written for the project (file-by-file list below) |
| Individual contribution | `IndividualContribution.pdf` | Solo project statement |

Run the notebook: `pip install -r requirements.txt torch jupyter`, then `jupyter notebook project.ipynb` from the repo root.
`scripts/make_notebook.py` regenerates the notebook source (run it from the repo root).

## Run it (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1   # venv, torch (CUDA), npm, tests
# put Paper 1.21.11 at server\paper.jar and Attribute Swap Fixer in server\plugins\
scripts\start_server.ps1          # window 1 (first run: accept EULA, start again, then `stop`)
.venv\Scripts\python scripts\patch_server_config.py ; scripts\start_server.ps1
scripts\start_bridge.ps1 -Arenas 1                                   # window 2
.venv\Scripts\python scripts\setup_world.py --arenas 1               # window 3
.venv\Scripts\python scripts\smoke_test.py                           # mechanics check -> logs\smoke_test.json
.venv\Scripts\python evaluate.py --policy rule --episodes 30 --tag rule
.venv\Scripts\python train.py --mode masked --steps 300000 --run-name masked_s1
.venv\Scripts\python train.py --mode flat   --steps 300000 --run-name flat_s1
```

## Human reference fights and BC warm start

1. Install Fabric + the Flashback mod for 1.21.11 in your own client, join `localhost`.
2. Start a Flashback recording, then run
   `.venv\Scripts\python scripts\human_arena.py --player <your MC name> --fights 30`
   (fresh kit and dummy each fight, same spawn distances as the agent, kill times in `data\human\fights.csv`).
3. Stop and save the recording, copy the replay `.zip` (Flashback's `replays` folder) into `data\raw\`.
4. `.venv\Scripts\python -m spearmace.bc --replays data\raw\*.zip` -> `runs\bc\bc.pt`
5. `.venv\Scripts\python train.py --mode masked --init-from runs\bc\bc.pt --critic-warmup 3 --bc-kl 0.5 --run-name bc_ppo_s1`

## Files

| Path | What it is |
|---|---|
| `bridge/agent.js` | Per-arena Mineflayer agent: per-tick raw state, action executor (look, wind charge, slot, STAB jab, mace hit, use), events |
| `bridge/bridge.js` | Node process hosting one bot per arena; newline-JSON TCP server for Python |
| `bridge/test_agent.js` | Offline tests of packet order (attribute swap in one tick), attack meter, fall distance |
| `spearmace/env.py` | Real-time vectorized Gymnasium env: RCON arena resets, reward, episode metrics |
| `spearmace/spec.py` | State vector, factored action heads, invalid-action masks (incl. slot-conditional attack mask) |
| `spearmace/model.py` | Actor-critic with masked heads; attack head conditioned on the slot chosen in the same tick |
| `spearmace/ppo.py` | CleanRL-style PPO with masking, valid-sample weighting, BC warm-start hooks |
| `spearmace/rule_bot.py` | Hand-written spear-mace baseline (approach, wind-charge launch, swap-smash, recover) |
| `spearmace/techniques.py` | Tick-log detectors: attribute swaps, lunge swaps, reach swaps (+smash), lunges, wind slams, Wind Burst smash chains |
| `spearmace/kit.py` | Kit loading and the vanilla commands that rebuild an arena |
| `spearmace/rcon.py` | Minimal RCON client |
| `spearmace/bridge_client.py` | Python side of the bridge socket; merges ticks so no event is lost |
| `train.py` | Train flat / masked / BC-initialized PPO |
| `evaluate.py` | Evaluate rule bot or checkpoint; writes episodes + summary metrics |
| `scripts/setup_windows.ps1` | One-time environment setup on Windows |
| `scripts/start_server.ps1`, `scripts/start_bridge.ps1` | Launch the Paper server and the bridge |
| `scripts/patch_server_config.py` | Kit datapack + `/kit` `/kitfight` aliases; relax movement checks, disable spawning, vanilla attribute swaps |
| `scripts/setup_world.py` | Game rules, forceloaded arenas, dry run of every reset command |
| `scripts/smoke_test.py` | Verifies kit/effects, jab, Lunge, lunge swap, wind-charge launch, smash, Wind Burst, reach-swap smash, timing |
| `bridge/flashback_parse.js` | Decodes Flashback replays (zip or chunk) into per-tick JSONL of the player's fight |
| `bridge/test_flashback.js` | Builds a synthetic chunk in Flashback's binary layout and checks the parser |
| `spearmace/flashback.py` | Segments fights and turns replay ticks into (state, action, mask) samples + human metrics |
| `spearmace/bc.py` | Behavior cloning with masked cross-entropy; saves a PPO-compatible checkpoint |
| `scripts/human_arena.py` | Resets an arena for a human repeatedly and times kills in server ticks |
| `scripts/verify_masking.py` | Implementation check: our masked PPO vs sb3-contrib MaskablePPO on a toy timing task |
| `configs/kit.json` | Agent kit and dummy definition |
| `configs/server.properties` | Server settings (offline mode, RCON, flat world) |
| `tests/test_offline.py`, `tests/mock_mc.py` | Offline plumbing tests (mock world is for tests only, never for results) |

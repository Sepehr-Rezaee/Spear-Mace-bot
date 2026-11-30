# Results

Final runs from the night of Nov 29 to 30, 2026: real time (20 ticks/s), 4 arenas per learner, about 1.74M steps each, one seed per learner.

- `training/<run>/`: per-update (`updates.csv`) and per-fight (`episodes.csv`) logs, the run config, and the final policy (`final.pt`).
  - `masked_night`: masked PPO
  - `flat_night`: PPO without action masks
  - `bc_ppo_night`: masked PPO warm-started from behavior cloning on my recorded fights
- `eval/<run>/summary.json`: 100 greedy fights per learner after training (`rule`: 60 fights of the rule-based bot).
- `eval/night_eval_stats.json`: per-learner kill-time percentiles and technique counts from those fights.
- `human/human_fights.json`: my 31 recorded fights against the same dummy, parsed from Flashback replays.
- `human/bc_metrics.json`: behavior cloning accuracy on held-out ticks.

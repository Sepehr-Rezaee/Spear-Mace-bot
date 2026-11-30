"""Evaluate a policy (rule bot or PPO checkpoint) for N episodes and write metrics.

  python evaluate.py --policy rule --episodes 50 --tag rule
  python evaluate.py --policy runs/masked_s1/final.pt --episodes 50 --tag masked_s1
Outputs runs/eval/<tag>/episodes.jsonl (with tick logs) and summary.json.
"""
from __future__ import annotations

import argparse
import os

# One CPU thread per process: the network is tiny, and several trainers sharing the PC each grabbing
# every core makes per-tick inference miss its 25-50 ms deadline.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json
import math
from pathlib import Path

import numpy as np
import torch

from spearmace.env import EnvConfig, SpearMaceVecEnv
from spearmace.model import load_checkpoint
from spearmace.rule_bot import RuleBot
from spearmace.spec import MaskConfig
from spearmace.techniques import detect


def summarize(eps: list[dict]) -> dict:
    n = len(eps)
    wins = [e for e in eps if e["win"]]
    ttk = [e["ttk_s"] for e in wins]
    def ci(p, n):
        if n == 0:
            return [float("nan")] * 2
        z = 1.96
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return [round(c - h, 3), round(c + h, 3)]
    wr = len(wins) / n if n else float("nan")
    techs = [e.get("techniques", {}) for e in eps]
    tech_mean = {k: float(np.mean([t.get(k, 0) for t in techs])) for k in (techs[0] if techs else {})}
    dealt = sum(e["dmg_dealt"] for e in eps)
    taken = sum(e["dmg_taken"] for e in eps)
    return {
        "episodes": n,
        "win_rate": wr,
        "win_rate_95ci": ci(wr, n),
        "ttk_mean_s": float(np.mean(ttk)) if ttk else None,
        "ttk_median_s": float(np.median(ttk)) if ttk else None,
        "ttk_std_s": float(np.std(ttk)) if ttk else None,
        "dmg_dealt_per_ep": dealt / max(1, n),
        "dmg_taken_per_ep": taken / max(1, n),
        "damage_ratio": dealt / taken if taken > 0 else None,
        "totems_popped_per_ep": float(np.mean([e["pops"] for e in eps])) if eps else None,
        "wind_charges_per_ep": float(np.mean([e["wind_charges"] for e in eps])) if eps else None,
        "potions_per_ep": float(np.mean([e["potions"] for e in eps])) if eps else None,
        "hunger_used_per_ep": float(np.mean([(e["food_start"] or 0) - (e["food_end"] or 0) for e in eps])) if eps else None,
        "smash_hits_per_ep": float(np.mean([e["smash_hits"] for e in eps])) if eps else None,
        "techniques_per_ep": tech_mean,
        "reasons": {r: sum(1 for e in eps if e["reason"] == r) for r in set(e["reason"] for e in eps)},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, help="'rule' or a checkpoint path")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--arenas", type=int, default=1)
    p.add_argument("--speed", type=float, default=1.0, help="game speed; must match the bridge's --speed")
    p.add_argument("--first-arena", type=int, default=0)
    p.add_argument("--bridge-port", type=int, default=5555)
    p.add_argument("--tag", default=None)
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    p.add_argument("--max-ticks", type=int, default=600)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--kit", default="configs/kit.json")
    args = p.parse_args()
    torch.set_num_threads(1)

    env = SpearMaceVecEnv(EnvConfig(arenas=args.arenas, first_arena=args.first_arena, bridge_port=args.bridge_port,
                                    speed=args.speed,
                                    kit_path=args.kit, max_ticks=args.max_ticks,
                                    seed=args.seed, log_ticks=True, mask=MaskConfig(use_masks=True)))
    tag = args.tag or Path(args.policy).stem
    out = Path("runs/eval") / tag
    out.mkdir(parents=True, exist_ok=True)

    rule = None
    agent = None
    meta = {}
    if args.policy == "rule":
        rule = RuleBot(env.spec, env.cfg.mask)
    else:
        agent, meta = load_checkpoint(args.policy)
        agent.eval()
        # flat agents were trained without masks; evaluate them the same way
        if meta.get("mode") == "flat":
            env.cfg.mask.use_masks = False

    obs, info = env.reset(seed=args.seed)
    if rule:
        for i in range(env.num_envs):
            rule.reset(i)
    eps = []
    with open(out / "episodes.jsonl", "w") as f:
        while len(eps) < args.episodes:
            if rule:
                acts = np.stack([rule.act(i, env.arenas[i].s) for i in range(env.num_envs)])
            else:
                with torch.no_grad():
                    a, *_ = agent.get_action_and_value(torch.as_tensor(obs), torch.as_tensor(info["action_mask"]),
                                                       deterministic=not args.stochastic)
                acts = a.numpy()
            obs, r, term, trunc, info = env.step(acts)
            if rule:
                for i in range(env.num_envs):
                    if not info["was_active"][i]:
                        rule.reset(i)
            for ep in info["episodes"]:
                ep["techniques"] = detect(ep.get("log", []))
                eps.append(ep)
                f.write(json.dumps(ep) + "\n")
                print(f"[eval] ep {len(eps)}: {ep['reason']} ttk={ep['ttk_s']} dmg={ep['dmg_dealt']:.1f} "
                      f"smash={ep['smash_hits']} wc={ep['wind_charges']} swaps={ep['attr_swap_attacks']}")
    s = summarize(eps)
    s.update(policy=args.policy, tag=tag, deterministic=not args.stochastic, meta=meta)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    env.close()


if __name__ == "__main__":
    main()

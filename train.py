"""Train flat or masked PPO against the armored dummy in real Minecraft.

Prerequisites: Paper server running, `python scripts/setup_world.py` done, and
`node bridge/bridge.js --arenas N` running.

Examples
  python train.py --mode masked --arenas 1 --steps 300000 --run-name masked_s1
  python train.py --mode flat   --arenas 1 --steps 300000 --run-name flat_s1
  python train.py --mode masked --init-from runs/bc/bc.pt --critic-warmup 3 --bc-kl 0.5 --run-name bc_ppo_s1
"""
from __future__ import annotations

import argparse
import os

# One CPU thread per process: the network is tiny, and several trainers sharing the PC each grabbing
# every core makes per-tick inference miss its 25-50 ms deadline.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from spearmace.env import EnvConfig, SpearMaceVecEnv
from spearmace.ppo import PPOConfig, train
from spearmace.spec import MaskConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["masked", "flat"], default="masked")
    p.add_argument("--arenas", type=int, default=1)
    p.add_argument("--speed", type=float, default=1.0, help="game speed; must match the bridge's --speed")
    p.add_argument("--first-arena", type=int, default=0, help="must match the bridge's --first-arena")
    p.add_argument("--steps", type=int, default=0, help="0 = derive from --hours (20 steps/s per arena)")
    p.add_argument("--hours", type=float, default=0.0)
    p.add_argument("--num-steps", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--max-ticks", type=int, default=600)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--run-name", default=None)
    p.add_argument("--init-from", default="")
    p.add_argument("--critic-warmup", type=int, default=0)
    p.add_argument("--bc-kl", type=float, default=0.0)
    p.add_argument("--bc-kl-decay", type=int, default=50)
    p.add_argument("--kit", default="configs/kit.json")
    p.add_argument("--bridge-port", type=int, default=5555)
    p.add_argument("--rcon-port", type=int, default=25575)
    p.add_argument("--rcon-password", default="spearmace")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads for this process")
    args = p.parse_args()
    import torch
    torch.set_num_threads(args.threads)

    env_cfg = EnvConfig(arenas=args.arenas, first_arena=args.first_arena, speed=args.speed, kit_path=args.kit, max_ticks=args.max_ticks, seed=args.seed,
                        bridge_port=args.bridge_port, rcon_port=args.rcon_port, rcon_password=args.rcon_password,
                        mask=MaskConfig(use_masks=(args.mode == "masked")))
    steps = args.steps or (int(args.hours * 3600 * 20 * args.speed * args.arenas * 0.93) if args.hours else 300_000)
    env = SpearMaceVecEnv(env_cfg)
    run = args.run_name or f"{args.mode}_s{args.seed}"
    cfg = PPOConfig(run_name=run, total_steps=steps, hours=args.hours, num_steps=args.num_steps, lr=args.lr,
                    ent_coef=args.ent_coef, gamma=args.gamma, seed=args.seed, device=args.device,
                    init_from=args.init_from, critic_warmup_updates=args.critic_warmup, bc_kl_coef=args.bc_kl,
                    bc_kl_decay_updates=args.bc_kl_decay)
    try:
        train(env, cfg, mode=args.mode)
    finally:
        env.close()


if __name__ == "__main__":
    main()

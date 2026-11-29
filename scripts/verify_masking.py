"""Implementation check: our masked PPO vs sb3-contrib MaskablePPO on a toy timing task.

The toy mirrors the real problem's structure: a slot head, an attack head that only pays
off at a full attack meter with the right slot, and an irrelevant movement head.
  obs    one-hot target slot (3), meter, time fraction
  action MultiDiscrete([3 slot, 2 attack, 3 move])
  attack at full meter with the target slot: +1 and a new target; attack otherwise: -0.1
  and the meter resets (a wasted swing). Mask: attack only when the meter is full.

  python scripts/verify_masking.py --steps 60000 --seeds 3
Writes runs/verify_masking/results.csv and curves.png.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EP_LEN, REFILL = 100, 4


class ComboToy(gym.Env):
    def __init__(self, seed=0):
        self.observation_space = gym.spaces.Box(0, 1, (5,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete([3, 2, 3])
        self.rng = np.random.default_rng(seed)

    def _obs(self):
        o = np.zeros(5, np.float32)
        o[self.target] = 1
        o[3] = self.meter / REFILL
        o[4] = self.t / EP_LEN
        return o

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t, self.meter, self.target = 0, 0, int(self.rng.integers(3))
        return self._obs(), {}

    def action_masks(self):
        return np.array([1, 1, 1, 1, self.meter >= REFILL, 1, 1, 1], dtype=bool)

    def step(self, a):
        slot, attack = int(a[0]), int(a[1])
        r = 0.0
        if attack:
            if self.meter >= REFILL and slot == self.target:
                r = 1.0
                self.target = int(self.rng.integers(3))
            else:
                r = -0.1
            self.meter = 0
        else:
            self.meter = min(REFILL, self.meter + 1)
        self.t += 1
        return self._obs(), r, False, self.t >= EP_LEN, {}


class ToyVec:
    """Adapter exposing the interface spearmace.ppo.train expects."""

    def __init__(self, n, seed, use_masks):
        self.envs = [ComboToy(seed + i) for i in range(n)]
        self.num_envs = n
        self.use_masks = use_masks
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space
        self.rets = np.zeros(n)

    def _mask(self, e):
        m = e.action_masks() if self.use_masks else np.ones(8, bool)
        table = np.array([[True, m[4]]] * 3).reshape(-1)  # attack validity does not depend on slot here
        return np.concatenate([m, table])

    def reset(self, seed=None):
        obs = np.stack([e.reset(seed=(seed or 0) + i)[0] for i, e in enumerate(self.envs)])
        self.rets[:] = 0
        return obs, {"action_mask": np.stack([self._mask(e) for e in self.envs]), "active": np.ones(self.num_envs, bool)}

    def step(self, actions):
        obs, rew, term, trunc, final, eps = [], [], [], [], [None] * self.num_envs, []
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            o, r, te, tr, _ = e.step(a)
            self.rets[i] += r
            if te or tr:
                eps.append({"ret": self.rets[i], "win": False, "ttk_s": None, "reason": "timeout", "dmg_dealt": 0,
                            "smash_hits": 0, "wind_charges": 0, "attr_swap_attacks": 0})
                final[i] = o
                self.rets[i] = 0
                o, _ = e.reset()
            obs.append(o); rew.append(r); term.append(te); trunc.append(tr)
        info = {"action_mask": np.stack([self._mask(e) for e in self.envs]), "active": np.ones(self.num_envs, bool),
                "final_obs": final, "episodes": eps}
        return np.stack(obs), np.array(rew, np.float32), np.array(term), np.array(trunc), info

    def pause(self):
        pass


def run_ours(steps, seed, use_masks, out):
    from spearmace.ppo import PPOConfig, train
    name = f"ours_{'masked' if use_masks else 'flat'}_s{seed}"
    env = ToyVec(8, seed * 100, use_masks)
    cfg = PPOConfig(run_name=name, total_steps=steps, num_steps=128, update_epochs=4, num_minibatches=4,
                    gamma=0.99, lr=2.5e-4, ent_coef=0.01, seed=seed, obs_norm_steps=0, out_dir=str(out),
                    reset_after_update=False, save_every=10_000, target_kl=0.0)
    train(env, cfg, mode="masked" if use_masks else "flat", log_fn=lambda *_: None)
    import pandas as pd
    df = pd.read_csv(out / name / "episodes.csv")
    return [(int(r.global_step), float(r.ret)) for r in df.itertuples()]


def run_sb3(steps, seed, out):
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    curve = []

    class CB(BaseCallback):
        def _on_step(self):
            for inf in self.locals["infos"]:
                if "episode" in inf:
                    curve.append((self.num_timesteps, float(inf["episode"]["r"])))
            return True

    venv = make_vec_env(lambda: ComboToy(seed), n_envs=8, seed=seed)
    model = MaskablePPO("MlpPolicy", venv, n_steps=128, batch_size=256, n_epochs=4, gamma=0.99, learning_rate=2.5e-4,
                        ent_coef=0.01, seed=seed, verbose=0, policy_kwargs={"net_arch": [256, 256]})
    model.learn(steps, callback=CB())
    return curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()
    out = ROOT / "runs" / "verify_masking"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(1, args.seeds + 1):
        for algo, fn in [("ours_masked", lambda s: run_ours(args.steps, s, True, out)),
                         ("ours_flat", lambda s: run_ours(args.steps, s, False, out)),
                         ("sb3_maskable_ppo", lambda s: run_sb3(args.steps, s, out))]:
            curve = fn(seed)
            rows += [{"algo": algo, "seed": seed, "step": st, "ret": r} for st, r in curve]
            last = [r for st, r in curve if st > 0.8 * args.steps]
            print(f"{algo:18s} seed {seed}: final-20% mean return {np.mean(last):.2f}", flush=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["algo", "seed", "step", "ret"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

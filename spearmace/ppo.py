"""PPO (clipped objective, GAE) with invalid-action masking, CleanRL-style.

Differences from a textbook vectorized PPO, all forced by the real-time setup:
  * transitions taken while an arena was resetting are stored with valid=0 and dropped
    from every loss term;
  * time-limit truncations are bootstrapped with V(final_obs);
  * the bots idle during the update and every arena is reset afterwards, so episodes
    never contain the frozen wall-clock gap of a gradient step.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import Agent, save_checkpoint


@dataclass
class PPOConfig:
    run_name: str = "masked_ppo"
    total_steps: int = 500_000
    hours: float = 0.0               # optional wall-clock budget (0 = off)
    num_steps: int = 1024            # per arena per rollout (~51 s of game time)
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    update_epochs: int = 6
    num_minibatches: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden: int = 256
    seed: int = 1
    device: str = "cpu"
    save_every: int = 10
    reset_after_update: bool = True
    # warm start
    init_from: str = ""
    critic_warmup_updates: int = 0   # freeze the policy while the value head catches up
    bc_kl_coef: float = 0.0          # KL(pi_bc || pi) anchor, decays linearly to 0
    bc_kl_decay_updates: int = 50
    obs_norm_steps: int = 2048       # steps used to estimate observation mean/std (fresh runs only)
    out_dir: str = "runs"
    extra: dict = field(default_factory=dict)


EP_FIELDS = ["update", "global_step", "wall_s", "arena", "win", "reason", "ticks", "ttk_s", "ret", "dmg_dealt",
             "dmg_taken", "pops", "hits", "jabs", "mace_hits", "smash_hits", "wind_charges", "potions", "retotems",
             "attr_swap_attacks", "lunge_swaps", "reach_swaps", "slot_changes", "misses", "food_start", "food_end", "late_ticks"]


def minibatch_indices(n: int, k: int, device) -> list:
    """Split a shuffled range(n) into k near-equal minibatches. The sample count varies between updates
    (reset ticks are dropped), so plain fixed-size slicing could leave a final minibatch of one sample,
    whose advantage std is undefined (NaN) and poisons the weights."""
    perm = torch.randperm(n, device=device)
    return [idx for idx in torch.tensor_split(perm, max(1, min(k, n // 2))) if len(idx) >= 2]


def _t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def masked_policy_kl(agent_ref: Agent, agent: Agent, obs, mask, actions):
    """Per-head KL(ref || current) summed, evaluated at the stored slot choice."""
    with torch.no_grad():
        _, lref, _, tref = agent_ref.head_logits(obs, mask)
    _, lcur, _, tcur = agent.head_logits(obs, mask)
    kl = 0.0
    for k, (a, b) in enumerate(zip(lref, lcur)):
        if a is None:
            continue
        pa = torch.softmax(a, -1)
        kl = kl + (pa * (torch.log_softmax(a, -1) - torch.log_softmax(b, -1))).sum(-1)
    return kl.mean()


def train(env, cfg: PPOConfig, mode: str = "masked", log_fn=print):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    out = Path(cfg.out_dir) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"ppo": asdict(cfg), "mode": mode,
                                                 "env": _jsonable(getattr(env, "cfg", None))}, indent=2, default=str))
    n = env.num_envs
    obs_dim = env.single_observation_space.shape[0]
    nvec = list(env.single_action_space.nvec)
    H = len(nvec)

    agent = Agent(obs_dim, nvec, cfg.hidden).to(device)
    ref_agent = None
    if cfg.init_from:
        ck = torch.load(cfg.init_from, map_location=device, weights_only=False)
        agent.load_state_dict(ck["model"])
        log_fn(f"[ppo] initialized from {cfg.init_from}")
        if cfg.bc_kl_coef > 0:
            ref_agent = Agent(obs_dim, nvec, cfg.hidden).to(device)
            ref_agent.load_state_dict(ck["model"])
            ref_agent.eval()
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

    T = cfg.num_steps
    obs_b = torch.zeros((T, n, obs_dim), device=device)
    act_b = torch.zeros((T, n, H), dtype=torch.long, device=device)
    logp_b = torch.zeros((T, n), device=device)
    rew_b = torch.zeros((T, n), device=device)
    done_b = torch.zeros((T, n), device=device)
    val_b = torch.zeros((T, n), device=device)
    valid_b = torch.zeros((T, n), device=device)
    mask_dim = None

    ep_file = open(out / "episodes.csv", "w", newline="")
    ep_writer = csv.DictWriter(ep_file, fieldnames=EP_FIELDS, extrasaction="ignore")
    ep_writer.writeheader()
    upd_file = open(out / "updates.csv", "w", newline="")
    upd_writer = None

    obs, info = env.reset(seed=cfg.seed)
    mask, active = info["action_mask"], info["active"]
    mask_dim = mask.shape[1]
    mask_b = torch.zeros((T, n, mask_dim), dtype=torch.bool, device=device)

    # observation normalization stats from the first steps of a fresh run
    if not cfg.init_from and cfg.obs_norm_steps > 0:
        buf = [obs]
        steps = 0
        while steps < cfg.obs_norm_steps:
            a, *_ = agent.get_action_and_value(_t(obs, device), _t(mask, device, torch.bool))
            obs, _, _, _, info = env.step(a.cpu().numpy())
            mask, active = info["action_mask"], info["active"]
            buf.append(obs[active] if active.any() else obs)
            steps += n
        allobs = np.concatenate(buf)
        agent.set_obs_stats(allobs.mean(0), allobs.std(0))
        log_fn(f"[ppo] obs normalization from {len(allobs)} samples")
        env.pause()
        obs, info = env.reset()
        mask, active = info["action_mask"], info["active"]

    global_step, update = 0, 0
    start = time.time()
    stats_seen = len(getattr(getattr(env, "bridge", None), "stats", []) or [])
    num_updates = max(1, cfg.total_steps // (T * n))
    recent: list[dict] = []
    while update < num_updates:
        if cfg.hours and time.time() - start > cfg.hours * 3600:
            log_fn("[ppo] wall-clock budget reached")
            break
        update += 1
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1.0) / num_updates)

        n_eps_before = len(recent)
        invalid_actions, total_actions = 0, 0
        for t in range(T):
            o_t = _t(obs, device)
            m_t = _t(mask, device, torch.bool)
            with torch.no_grad():
                a, lp, _, v = agent.get_action_and_value(o_t, m_t)
            obs_b[t], mask_b[t], act_b[t], logp_b[t], val_b[t] = o_t, m_t, a, lp, v
            valid_b[t] = _t(active, device)
            a_np = a.cpu().numpy()
            legal = info.get("legal_mask")
            if legal is not None and hasattr(env, "spec"):
                from .spec import action_is_valid
                for i in range(n):
                    if active[i]:
                        total_actions += 1
                        invalid_actions += 0 if action_is_valid(env.spec, a_np[i], legal[i]) else 1
            next_obs, r, term, trunc, info = env.step(a_np)
            global_step += int(active.sum())
            r = r.astype(np.float32).copy()
            for i in range(n):
                if trunc[i] and info["final_obs"][i] is not None:
                    with torch.no_grad():
                        r[i] += cfg.gamma * agent.get_value(_t(info["final_obs"][i][None], device)).item()
            done = (term | trunc) | (~active)
            rew_b[t] = _t(r * active, device)
            done_b[t] = _t(done, device)
            for ep in info["episodes"]:
                ep.update(update=update, global_step=global_step, wall_s=round(time.time() - start, 1))
                ep_writer.writerow(ep)
                recent.append(ep)
            obs, mask, active = next_obs, info["action_mask"], info["active"]
        ep_file.flush()

        with torch.no_grad():
            next_value = agent.get_value(_t(obs, device)) * _t(active, device)
        if hasattr(env, "pause"):
            env.pause()

        # GAE with d[t] = "transition t ended an episode (or was invalid)"
        adv = torch.zeros_like(rew_b)
        lastgae = torch.zeros(n, device=device)
        for t in reversed(range(T)):
            nv = next_value if t == T - 1 else val_b[t + 1]
            nonterm = 1.0 - done_b[t]
            delta = rew_b[t] + cfg.gamma * nv * nonterm - val_b[t]
            lastgae = delta + cfg.gamma * cfg.gae_lambda * nonterm * lastgae
            adv[t] = lastgae
        ret = adv + val_b

        valid = valid_b.reshape(-1) > 0.5
        b_obs = obs_b.reshape(-1, obs_dim)[valid]
        b_mask = mask_b.reshape(-1, mask_dim)[valid]
        b_act = act_b.reshape(-1, H)[valid]
        b_logp = logp_b.reshape(-1)[valid]
        b_adv = adv.reshape(-1)[valid]
        b_ret = ret.reshape(-1)[valid]
        b_val = val_b.reshape(-1)[valid]
        N = b_obs.shape[0]
        policy_frozen = update <= cfg.critic_warmup_updates
        kl_coef = cfg.bc_kl_coef * max(0.0, 1.0 - (update - 1) / max(1, cfg.bc_kl_decay_updates)) if ref_agent else 0.0

        clipfracs, approx_kl, pg_l, v_l, ent_l, bc_l = [], 0.0, 0.0, 0.0, 0.0, 0.0
        skipped = 0
        for epoch in range(cfg.update_epochs):
            for idx in minibatch_indices(N, cfg.num_minibatches, device):
                _, newlogp, ent, newv = agent.get_action_and_value(b_obs[idx], b_mask[idx], b_act[idx])
                logratio = newlogp - b_logp[idx]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean().item()
                    clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
                a_mb = b_adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                pg_loss = torch.max(-a_mb * ratio, -a_mb * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
                v_clip = b_val[idx] + (newv - b_val[idx]).clamp(-cfg.clip_coef * 10, cfg.clip_coef * 10)
                v_loss = 0.5 * torch.max((newv - b_ret[idx]) ** 2, (v_clip - b_ret[idx]) ** 2).mean()
                ent_loss = ent.mean()
                loss = cfg.vf_coef * v_loss
                if not policy_frozen:
                    loss = loss + pg_loss - cfg.ent_coef * ent_loss
                    if kl_coef > 0:
                        bc_term = masked_policy_kl(ref_agent, agent, b_obs[idx], b_mask[idx], b_act[idx])
                        loss = loss + kl_coef * bc_term
                        bc_l = bc_term.item()
                if not torch.isfinite(loss):
                    skipped += 1  # never let a bad minibatch write NaNs into the weights
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
                pg_l, v_l, ent_l = pg_loss.item(), v_loss.item(), ent_loss.item()
            if cfg.target_kl and approx_kl > cfg.target_kl and not policy_frozen:
                break

        new_eps = recent[n_eps_before:]
        done_eps = [e for e in new_eps if e.get("reason") in ("kill", "death", "timeout", "out_of_bounds")]
        row = {
            "update": update, "global_step": global_step, "wall_s": round(time.time() - start, 1),
            "samples": N, "episodes": len(done_eps),
            "win_rate": np.mean([e["win"] for e in done_eps]) if done_eps else float("nan"),
            "mean_ret": np.mean([e["ret"] for e in done_eps]) if done_eps else float("nan"),
            "mean_ttk_s": np.mean([e["ttk_s"] for e in done_eps if e["ttk_s"]]) if any(e["win"] for e in done_eps) else float("nan"),
            "mean_dmg": np.mean([e["dmg_dealt"] for e in done_eps]) if done_eps else float("nan"),
            "smash_per_ep": np.mean([e["smash_hits"] for e in done_eps]) if done_eps else float("nan"),
            "wc_per_ep": np.mean([e["wind_charges"] for e in done_eps]) if done_eps else float("nan"),
            "swap_atk_per_ep": np.mean([e["attr_swap_attacks"] for e in done_eps]) if done_eps else float("nan"),
            "lunge_swap_per_ep": np.mean([e["lunge_swaps"] for e in done_eps]) if done_eps else float("nan"),
            "reach_swap_per_ep": np.mean([e["reach_swaps"] for e in done_eps]) if done_eps else float("nan"),
            "pg_loss": pg_l, "v_loss": v_l, "entropy": ent_l, "approx_kl": approx_kl,
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0, "bc_kl": bc_l, "kl_coef": kl_coef,
            "lr": opt.param_groups[0]["lr"], "policy_frozen": policy_frozen,
            "illegal_action_frac": invalid_actions / max(1, total_actions),
            "skipped_minibatches": skipped,
            "bridge_late_frac": _bridge_late_frac(env, stats_seen),
        }
        stats_seen = len(getattr(getattr(env, "bridge", None), "stats", []) or [])
        if upd_writer is None:
            upd_writer = csv.DictWriter(upd_file, fieldnames=list(row.keys()))
            upd_writer.writeheader()
        upd_writer.writerow(row)
        upd_file.flush()
        log_fn(f"[ppo] upd {update}/{num_updates} step {global_step} eps {row['episodes']} win {row['win_rate']:.2f} "
               f"ret {row['mean_ret']:.1f} ttk {row['mean_ttk_s']:.1f}s smash/ep {row['smash_per_ep']:.2f} "
               f"ent {ent_l:.2f} kl {approx_kl:.4f} ({row['wall_s']:.0f}s)")

        meta = {"mode": mode, "update": update, "global_step": global_step, "run": cfg.run_name}
        if update % cfg.save_every == 0:
            save_checkpoint(out / f"ckpt_{update:04d}.pt", agent, meta)
        save_checkpoint(out / "latest.pt", agent, meta)

        if cfg.reset_after_update and update < num_updates:
            obs, info = env.reset()
            mask, active = info["action_mask"], info["active"]

    ep_file.close()
    upd_file.close()
    save_checkpoint(out / "final.pt", agent, {"mode": mode, "global_step": global_step, "run": cfg.run_name})
    return agent


def _bridge_late_frac(env, seen: int) -> float:
    """Share of actions that reached the bot after its next tick (from the bridge's 10 s reports)."""
    stats = getattr(getattr(env, "bridge", None), "stats", None) or []
    late = acts = 0
    for batch in stats[seen:] if seen <= len(stats) else stats:
        for s in batch:
            late += s.get("late", 0)
            acts += s.get("actions", 0)
    return late / acts if acts else float("nan")


def _jsonable(x):
    if x is None:
        return None
    try:
        return asdict(x)
    except TypeError:
        return str(x)

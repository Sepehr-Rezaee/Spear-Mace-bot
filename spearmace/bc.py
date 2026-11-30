"""Behavior cloning on human (state, action, mask) samples with masked cross-entropy.

  python -m spearmace.bc --replays data/raw/*.zip --out runs/bc
Saves runs/bc/bc.pt (same checkpoint format as PPO, so train.py --init-from works),
runs/bc/dataset.npz, runs/bc/human_fights.json (reference metrics) and bc_metrics.json.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .kit import Kit
from .model import Agent, save_checkpoint
from .spec import OBS_DIM, ActionSpec, MaskConfig
from .techniques import detect


def build_dataset(replays: list[str], kit_path: str, out: Path, include_pearl_fights: bool = False):
    from .flashback import ConvertStats, fight_metrics, fight_to_samples, parse_replay, segment_fights
    spec = ActionSpec(Kit.load(kit_path))
    stats = ConvertStats()
    O, A, M, G, fights_meta = [], [], [], [], []
    gid = 0
    for path in replays:
        ticks, summary = parse_replay(path)
        print(f"[bc] {path}: {summary.get('ticks')} ticks, decode failures {summary.get('decodeFailures')}")
        for fight in segment_fights(ticks):
            meta = fight_metrics(fight)
            fstats = ConvertStats()
            o, a, m, log = fight_to_samples(fight, spec, MaskConfig(), stats=fstats)
            meta.update(replay=Path(path).name, fight=gid, techniques=detect(log))
            use = meta["win"] and len(o) > 0 and (include_pearl_fights or not meta["used_pearl"])
            meta["in_bc_dataset"] = bool(use)
            fights_meta.append(meta)
            if use:
                stats.samples += fstats.samples
                for k_, v_ in fstats.masked_fixes.items():
                    stats.masked_fixes[k_] = stats.masked_fixes.get(k_, 0) + v_
                O.append(o); A.append(a); M.append(m); G.append(np.full(len(o), gid))
            gid += 1
    if not O:
        raise SystemExit("no fights found in the replays (each fight should start with a dummy spawn)")
    data = {k: np.concatenate(v) for k, v in zip("OAMG", (O, A, M, G))}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "dataset.npz", obs=data["O"], actions=data["A"], masks=data["M"], fight=data["G"])
    (out / "human_fights.json").write_text(json.dumps(fights_meta, indent=2))
    n_bc = sum(f["in_bc_dataset"] for f in fights_meta)
    print(f"[bc] {len(fights_meta)} fights parsed, {n_bc} used for BC, {stats.samples} samples; "
          f"labels changed by the mask: {stats.masked_fixes}")
    return data, spec, stats


def masked_nll(agent: Agent, obs, mask, actions):
    _, logp, ent, _ = agent.get_action_and_value(obs, mask, actions)
    return -logp.mean(), ent.mean()


def per_head_accuracy(agent: Agent, obs, mask, actions, heads):
    with torch.no_grad():
        a, *_ = agent.get_action_and_value(obs, mask, deterministic=True)
    return {name: float((a[:, k] == actions[:, k]).float().mean()) for k, (name, _) in enumerate(heads)}


def train_bc(data, spec: ActionSpec, out: Path, epochs: int = 60, lr: float = 1e-3, seed: int = 0, val_frac: float = 0.2,
             hidden: int = 256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fights = np.unique(data["G"])
    rng.shuffle(fights)
    n_val = max(1, int(len(fights) * val_frac)) if len(fights) > 1 else 0
    val_ids = set(fights[:n_val].tolist())
    is_val = np.array([g in val_ids for g in data["G"]])
    tr, va = ~is_val, is_val if n_val else ~is_val
    t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt)  # noqa: E731
    Otr, Atr, Mtr = t(data["O"][tr]), t(data["A"][tr], torch.long), t(data["M"][tr], torch.bool)
    Ova, Ava, Mva = t(data["O"][va]), t(data["A"][va], torch.long), t(data["M"][va], torch.bool)

    agent = Agent(OBS_DIM, spec.nvec, hidden)
    agent.set_obs_stats(data["O"][tr].mean(0), data["O"][tr].std(0))
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    best, best_state, hist = float("inf"), None, []
    bs = 256
    for ep in range(epochs):
        perm = torch.randperm(len(Otr))
        agent.train()
        for s in range(0, len(Otr), bs):
            idx = perm[s:s + bs]
            loss, _ = masked_nll(agent, Otr[idx], Mtr[idx], Atr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            vl, _ = masked_nll(agent, Ova, Mva, Ava)
            tl, _ = masked_nll(agent, Otr, Mtr, Atr)
        hist.append({"epoch": ep, "train_nll": float(tl), "val_nll": float(vl)})
        if vl < best:
            best, best_state = float(vl), {k: v.clone() for k, v in agent.state_dict().items()}
    agent.load_state_dict(best_state)
    acc = per_head_accuracy(agent, Ova, Mva, Ava, spec.heads)
    # majority-class baseline per head, to show what cloning adds
    maj = {name: float((Ava[:, k] == torch.mode(Atr[:, k]).values).float().mean()) for k, (name, _) in enumerate(spec.heads)}
    attack_rows = Ava[:, spec.head_index["attack"]] == 1
    with torch.no_grad():
        pred, *_ = agent.get_action_and_value(Ova, Mva, deterministic=True)
    attack_recall = float((pred[attack_rows, spec.head_index["attack"]] == 1).float().mean()) if attack_rows.any() else None
    metrics = {"best_val_nll": best, "val_head_accuracy": acc, "val_majority_baseline": maj,
               "val_attack_recall": attack_recall, "train_samples": int(tr.sum()), "val_samples": int(va.sum()),
               "history": hist}
    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out / "bc.pt", agent, {"mode": "bc", "samples": int(tr.sum())})
    (out / "bc_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[bc] best val NLL {best:.3f}; head accuracy {json.dumps({k: round(v, 3) for k, v in acc.items()})}")
    return agent, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--replays", nargs="+", required=True)
    p.add_argument("--kit", default="configs/kit.json")
    p.add_argument("--out", default="runs/bc")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--include-pearl-fights", action="store_true")
    args = p.parse_args()
    files = sorted({f for pat in args.replays for f in glob.glob(pat)})
    data, spec, _ = build_dataset(files, args.kit, Path(args.out), include_pearl_fights=args.include_pearl_fights)
    train_bc(data, spec, Path(args.out), epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()

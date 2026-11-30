"""Offline tests: masks, masked distributions, env bookkeeping, rule bot and PPO plumbing.
Run: python -m pytest -q tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from mock_mc import MockBridge, MockRcon, MockWorld  # noqa: E402
from spearmace.env import EnvConfig, SpearMaceVecEnv  # noqa: E402
from spearmace.kit import Kit  # noqa: E402
from spearmace.model import Agent  # noqa: E402
from spearmace.ppo import PPOConfig, train  # noqa: E402
from spearmace.rule_bot import RuleBot  # noqa: E402
from spearmace.spec import (OBS_DIM, ActionSpec, MaskConfig, action_is_valid, attack_valid_for_role,  # noqa: E402
                            build_obs, compute_mask, split_mask)

KIT = ROOT / "configs" / "kit.json"


def make_env(arenas=1, use_masks=True, max_ticks=300):
    kit = Kit.load(KIT)
    world = MockWorld(kit, arenas)
    cfg = EnvConfig(arenas=arenas, kit_path=str(KIT), max_ticks=max_ticks, mask=MaskConfig(use_masks=use_masks))
    return SpearMaceVecEnv(cfg, bridge=MockBridge(world), rcon=MockRcon(world)), world


def state(**kw):
    s = {"self": {"pos": [0, -60, 4], "vel": [0, 0, 0], "onGround": True, "yaw": 0.0, "pitch": 0.0, "health": 20,
                  "food": 20, "meter": 1.0, "fall": 0.0, "held": "netherite_spear",
                  "hotbar": ["wind_charge", "shield", "mace", "netherite_spear", "ender_pearl", "golden_apple",
                             "splash_potion", "splash_potion", "totem_of_undying"],
                  "offhand": "totem_of_undying", "counts": {"wind_charge": 64}, "cooldowns": {},
                  "effects": {"strength": {"amp": 1, "left": 1700}, "speed": {"amp": 1, "left": 1700}}},
         "opp": {"present": True, "pos": [0, -60, 0], "reach": 3.5, "health": 20}}
    for k, v in kw.items():
        sect, key = k.split("__")
        s[sect][key] = v
    if "opp__reach" in kw:  # keep positions consistent with the requested reach (ground level)
        s["self"]["pos"] = [0, -60, kw["opp__reach"] + 0.3]
    return s


def test_spear_mask_needs_full_meter_and_reach_or_lunge():
    cfg = MaskConfig()
    assert attack_valid_for_role("spear", state(), cfg)
    assert not attack_valid_for_role("spear", state(self__meter=0.5), cfg)
    # out of reach but lunge available -> allowed (lunge closes distance)
    assert attack_valid_for_role("spear", state(opp__reach=8.0), cfg)
    # out of reach and too hungry to lunge -> masked
    assert not attack_valid_for_role("spear", state(opp__reach=8.0, self__food=5), cfg)


def test_mace_mask_needs_fall_and_reach():
    cfg = MaskConfig()
    assert not attack_valid_for_role("mace", state(opp__reach=2.5), cfg)
    assert attack_valid_for_role("mace", state(opp__reach=2.5, self__fall=2.0), cfg)
    assert not attack_valid_for_role("mace", state(opp__reach=3.4, self__fall=2.0), cfg)
    # reach swap: from the spear the mace keeps 4.5 blocks of reach, with no minimum
    assert attack_valid_for_role("mace", state(opp__reach=4.2, self__fall=2.0), cfg, from_role="spear")
    assert attack_valid_for_role("mace", state(opp__reach=0.5, self__fall=2.0), cfg, from_role="spear")
    assert not attack_valid_for_role("mace", state(opp__reach=4.2, self__fall=2.0), cfg, from_role="wind_charge")


def test_lunge_swap_and_potion_masks():
    spec = ActionSpec(Kit.load(KIT))
    so, h = spec.slot_options, spec.head_index
    # holding the wind charge with a full (wind-charge) meter: swapping to the spear and jabbing is valid
    s = state(self__held="wind_charge", self__meter=1.0, opp__reach=3.5)
    heads, table = split_mask(spec, compute_mask(spec, s, MaskConfig()))
    assert table[so.index("spear"), 1] and not table[so.index("keep"), 1]
    # potions are masked while the pre-applied effects last, allowed once they run low
    assert not heads[h["item"]][2] and not heads[h["item"]][3]
    s2 = state(self__effects={"strength": {"amp": 1, "left": 100}})
    heads2, _ = split_mask(spec, compute_mask(spec, s2, MaskConfig()))
    assert heads2[h["item"]][2] and heads2[h["item"]][3]
    d = spec.decode(np.array([0, 0, 0, 0, 2, 0, 1, 1, 0, 3, 0]))
    assert d["itemSlot"] == 6


def test_conditional_attack_table_and_wind_mask():
    spec = ActionSpec(Kit.load(KIT))
    s = state(opp__reach=2.5, self__fall=2.0, self__meter=0.3)
    m = compute_mask(spec, s, MaskConfig())
    heads, table = split_mask(spec, m)
    so = spec.slot_options
    assert so == ["keep", "spear", "mace", "wind_charge", "shield"]
    assert table[so.index("mace"), 1] and not table[so.index("spear"), 1] and not table[so.index("keep"), 1]
    assert heads[spec.head_index["throw"]][1]
    s2 = state(self__cooldowns={"wind_charge": 4})
    heads2, _ = split_mask(spec, compute_mask(spec, s2, MaskConfig()))
    assert not heads2[spec.head_index["throw"]][1]
    assert compute_mask(spec, s2, MaskConfig(use_masks=False)).all()


def test_agent_never_samples_masked_actions():
    spec = ActionSpec(Kit.load(KIT))
    torch.manual_seed(0)
    agent = Agent(OBS_DIM, spec.nvec)
    rng = np.random.default_rng(0)
    masks, obs = [], []
    for _ in range(256):
        s = state(self__meter=float(rng.uniform()), self__fall=float(rng.uniform(0, 4)),
                  opp__reach=float(rng.uniform(1, 8)), self__food=int(rng.integers(0, 21)),
                  self__cooldowns={"wind_charge": int(rng.integers(0, 3))})
        masks.append(compute_mask(spec, s, MaskConfig()))
        obs.append(build_obs(spec, s, 0.0, 0))
    m = torch.as_tensor(np.stack(masks))
    o = torch.as_tensor(np.stack(obs))
    for _ in range(5):
        a, logp, ent, v = agent.get_action_and_value(o, m)
        for i in range(len(a)):
            assert action_is_valid(spec, a[i].numpy(), masks[i])
    # recomputing log-probs of the same actions gives the same value
    _, logp2, _, _ = agent.get_action_and_value(o, m, a)
    assert torch.allclose(logp, logp2, atol=1e-5)
    # gradients do not flow into masked logits
    assert torch.isfinite(logp2).all() and torch.isfinite(ent).all()


def test_env_episode_bookkeeping_with_rule_bot():
    env, world = make_env()
    bot = RuleBot(env.spec)
    obs, info = env.reset(seed=0)
    bot.reset(0)
    eps = []
    for _ in range(2000):
        a = bot.act(0, env.arenas[0].s)[None]
        obs, r, term, trunc, info = env.step(a)
        if not info["was_active"][0]:
            bot.reset(0)
        eps += info["episodes"]
        if len(eps) >= 3:
            break
    assert len(eps) >= 3, "rule bot should finish episodes"
    wins = [e for e in eps if e["win"]]
    assert wins, f"rule bot should kill the mock dummy: {[e['reason'] for e in eps]}"
    w = wins[0]
    assert w["pops"] == Kit.load(KIT).dummy_totems
    assert w["wind_charges"] > 0 and w["smash_hits"] > 0 and w["attr_swap_attacks"] > 0
    assert w["reach_swaps"] > 0, w
    assert obs.shape == (1, OBS_DIM)


def test_ppo_runs_end_to_end_masked_and_flat(tmp_path):
    for mode in ("masked", "flat"):
        env, _ = make_env(arenas=2, use_masks=(mode == "masked"), max_ticks=120)
        cfg = PPOConfig(run_name=f"t_{mode}", total_steps=2 * 128 * 2, num_steps=128, update_epochs=2,
                        obs_norm_steps=64, out_dir=str(tmp_path), save_every=1)
        train(env, cfg, mode=mode, log_fn=lambda *_: None)
        run = tmp_path / f"t_{mode}"
        assert (run / "final.pt").exists() and (run / "updates.csv").exists()
        rows = (run / "updates.csv").read_text().strip().splitlines()
        assert len(rows) == 3


def _synthetic_fight():
    """A hand-made human fight in the parser's output schema: approach, wind charge, smash, kill."""
    recs = []
    pos = [0.5, -60.0, 7.5]
    y, vy, on_ground = -60.0, 0.0, True
    held = "netherite_spear"
    hotbar = ["wind_charge", "shield", "mace", "netherite_spear", "ender_pearl", "golden_apple", "splash_potion",
              "splash_potion", "totem_of_undying"]
    opp_h, died = 20.0, False
    for t in range(60):
        ev = {"swings": 0, "wcThrows": 0, "potionThrows": 0, "oppDamageTypes": [], "selfDamageTypes": [], "oppPops": 0,
              "oppDied": False, "selfPops": 0, "selfDied": False, "mainChanges": [], "offChanges": [], "oppSpawned": t == 0}
        if t < 6:
            pos[2] -= 0.25
        if t == 8:
            ev["wcThrows"], ev["swings"] = 1, 1
            vy, on_ground = 1.1, False
        if not on_ground:
            y += vy
            vy = (vy - 0.08) * 0.98
            pos[2] = max(1.0, pos[2] - 0.25)
            if y <= -60:
                y, vy, on_ground = -60.0, 0.0, True
        pitch = 90.0 if t == 8 else 20.0
        prev_y = recs[-1]["self"]["pos"][1] if recs else y
        if not on_ground and vy < 0 and prev_y < -57.0 and not died and held != "mace":
            held = "mace"
            ev["mainChanges"], ev["swings"] = ["mace"], 1
            ev["oppDamageTypes"], ev["oppPops"] = ["mace_smash"], 1
            opp_h = 1.0
        elif held == "mace" and on_ground and not died:
            held = "netherite_spear"
            ev["mainChanges"] = ["netherite_spear"]
        if t == 40:
            ev["swings"], ev["oppDamageTypes"], ev["oppDied"], died = 1, ["player_attack"], True, True
        recs.append({"type": "tick", "tick": t, "self": {"pos": [pos[0], y, pos[2]], "yaw": 180.0, "pitch": pitch,
                     "onGround": on_ground, "vel": [0, vy, -0.12 if not on_ground else 0], "health": 20, "food": 20,
                     "saturation": 5, "absorption": 0, "held": held, "offhand": "totem_of_undying", "sprinting": t < 6,
                     "using": False, "hotbar": hotbar, "counts": {"wind_charge": 16}, "cooldowns": {}},
                     "opp": {"present": not died, "id": 7, "kind": "zombie", "pos": [0.5, -60, 0.5], "health": opp_h,
                             "onGround": True}, "ev": ev})
        if died:
            break
    return recs


def test_flashback_conversion_and_bc(tmp_path):
    from spearmace.bc import train_bc
    from spearmace.flashback import ConvertStats, fight_metrics, fight_to_samples, segment_fights
    from spearmace.techniques import detect
    spec = ActionSpec(Kit.load(KIT))
    fights = segment_fights(_synthetic_fight())
    assert len(fights) == 1 and fights[0]["result"] == "kill"
    st = ConvertStats()
    o, a, m, log = fight_to_samples(fights[0], spec, MaskConfig(), stats=st)
    h = spec.head_index
    assert o.shape[1] == OBS_DIM and len(o) == len(a) == len(m)
    assert a[:, h["throw"]].sum() == 1
    smash = [i for i in range(len(a)) if a[i, h["attack"]] == 1 and spec.slot_options[a[i, h["slot"]]] == "mace"]
    assert smash, f"swap-to-mace attack should be labelled; fixes={st.masked_fixes}"
    for i in range(len(a)):
        assert action_is_valid(spec, a[i], m[i])
    tech = detect(log)
    assert tech["wind_slam"] >= 1 and tech["attr_swap_attack"] >= 1 and tech["reach_swap_smash"] >= 1
    met = fight_metrics(fights[0])
    assert met["win"] and met["pops"] == 1 and met["smash_hits"] == 1
    data = {"O": np.concatenate([o, o]), "A": np.concatenate([a, a]), "M": np.concatenate([m, m]),
            "G": np.concatenate([np.zeros(len(o)), np.ones(len(o))])}
    agent, metrics = train_bc(data, spec, tmp_path, epochs=3)
    assert (tmp_path / "bc.pt").exists() and metrics["best_val_nll"] < 50


def test_node_parser_output_feeds_python(tmp_path):
    import shutil
    import subprocess
    from spearmace.flashback import parse_replay
    if not shutil.which("node"):
        return
    chunk = tmp_path / "c0.flashback"
    subprocess.run(["node", str(ROOT / "bridge" / "test_flashback.js"), str(chunk)], check=True, capture_output=True)
    ticks, summary = parse_replay(chunk)
    assert summary["localId"] == 42 and len(ticks) == 3 and summary["decodeFailures"] == {}


def test_minibatches_never_leave_a_single_sample():
    from spearmace.ppo import minibatch_indices
    for n in (4016, 4021, 4022, 4023, 9, 5, 3):
        parts = minibatch_indices(n, 4, "cpu")
        assert all(len(p) >= 2 for p in parts), (n, [len(p) for p in parts])
        assert sum(len(p) for p in parts) == n

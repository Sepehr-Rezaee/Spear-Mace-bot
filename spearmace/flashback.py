"""Flashback replays of human fights -> (state, action, mask) samples for behavior cloning,
plus per-fight human reference metrics.

Pipeline: bridge/flashback_parse.js decodes the replay into per-tick records; this module
segments fights (dummy spawn -> dummy death / timeout), rebuilds each tick in the same raw
state schema the bridge produces, and infers the agent-space action the human took.

Mapping choices (documented in the report):
  * Holding the wind charge is a real slot choice (lunge swaps start from it). A throw is labelled
    on the tick its projectile spawns; a swing in that tick is the throw, not an attack.
  * Items the agent cannot select directly (pearls, gapples, potions) keep the previous slot label.
  * Movement keys come from the position change projected on the look direction.
  * Aim bins come from yaw/pitch relative to the bearing to the dummy, like the env.
  * Labels that the env's mask forbids (e.g. a jab when our estimated meter is not full)
    are replaced by the head's no-op and counted, which measures how well masks match play.
  * Flashback does not record the local player's inventory, cooldown or effect packets. Every
    recorded fight starts from the arena script's /kitfight, so the hotbar comes from the kit, the
    wind-charge cooldown is counted from observed throws (10 ticks), and Strength/Speed count down
    from the fight start.
  * Fights with ender-pearl throws (pearl catching) are excluded from BC by default: the agent has
    no pearl action, so those states and actions are not reproducible in its action space.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spec import (PITCH_MODES, YAW_BINS_DEG, ActionSpec, MaskConfig, build_obs, compute_mask, split_mask)

ROOT = Path(__file__).resolve().parents[1]
ATTACK_SPEED = {"mace": 0.6, "netherite_spear": 0.87, "diamond_spear": 0.95}  # same table as the bridge; else 4.0
SLOT_ROLES = ("spear", "mace", "wind_charge", "shield")


def parse_replay(path: str | Path, node: str = "node", version: str = "1.21.11") -> tuple[list[dict], dict]:
    proc = subprocess.run([node, str(ROOT / "bridge" / "flashback_parse.js"), str(path), "--version", version],
                          capture_output=True, text=True, check=True)
    ticks, summary = [], {}
    for line in proc.stdout.splitlines():
        rec = json.loads(line)
        if rec["type"] == "tick":
            ticks.append(rec)
        else:
            summary = rec
    return ticks, summary


def segment_fights(ticks: list[dict], max_ticks: int = 600) -> list[dict]:
    fights, cur = [], None

    def close(result):
        nonlocal cur
        if cur and len(cur["ticks"]) > 5:
            cur["result"] = result
            fights.append(cur)
        cur = None

    for rec in ticks:
        ev, opp = rec["ev"], rec["opp"]
        if ev.get("oppSpawned"):
            close("reset")
            cur = {"ticks": []}
        if cur is None:
            continue
        cur["ticks"].append(rec)
        if ev.get("oppDied"):
            close("kill")
        elif cur and len(cur["ticks"]) >= max_ticks:
            close("timeout")
    close("reset")
    return fights


def _wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _to_mf(yaw_deg: float, pitch_deg: float) -> tuple[float, float]:
    """Notchian degrees -> mineflayer radians (inverse of the bridge's conversion)."""
    return math.pi - math.radians(yaw_deg), -math.radians(pitch_deg)


def _reach(eye, opp_pos, w=0.6, h=1.95):
    cx = min(max(eye[0], opp_pos[0] - w / 2), opp_pos[0] + w / 2)
    cy = min(max(eye[1], opp_pos[1]), opp_pos[1] + h)
    cz = min(max(eye[2], opp_pos[2] - w / 2), opp_pos[2] + w / 2)
    return math.dist(eye, (cx, cy, cz))


@dataclass
class ConvertStats:
    samples: int = 0
    masked_fixes: dict | None = None

    def __post_init__(self):
        self.masked_fixes = self.masked_fixes or {}


def fight_to_samples(fight: dict, spec: ActionSpec, mask_cfg: MaskConfig, ground_y: float = -60.0,
                     max_ticks: int = 600, stats: ConvertStats | None = None):
    """Return obs (N,D), actions (N,H), masks (N,M), and an env-style tick log for detectors."""
    kit = spec.kit
    h = spec.head_index
    recs = fight["ticks"]
    obs, acts, masks, log = [], [], [], []
    since_reset, fall, use_ticks = 100, 0.0, 0
    opp_pops = 0
    prev_action = None
    stats = stats or ConvertStats()

    kit_hotbar = [None] * 9
    kit_counts: dict = {}
    for e in kit.hotbar:
        name = e["id"].replace("minecraft:", "")
        kit_hotbar[e["slot"]] = name
    for e in kit.hotbar + kit.raw["agent"].get("inventory", []):
        name = e["id"].replace("minecraft:", "")
        kit_counts[name] = kit_counts.get(name, 0) + int(e.get("count", 1))
    effects0 = {x["id"].replace("minecraft:", ""): int(x["seconds"]) * 20 for x in kit.raw["agent"].get("fight_start_effects", [])}
    last_wc = -100
    wc_used = 0

    states = []
    for k, rec in enumerate(recs):
        me, opp = rec["self"], rec["opp"]
        held_name = me.get("held")
        hotbar = me.get("hotbar") if any(me.get("hotbar") or []) else kit_hotbar
        counts = me.get("counts") or dict(kit_counts, wind_charge=max(0, kit_counts.get("wind_charge", 0) - wc_used))
        cooldowns = me.get("cooldowns") or {"wind_charge": max(0, 10 - (k - last_wc))}
        effects = {name: {"amp": 1, "left": max(0, left - k)} for name, left in effects0.items()}
        if k > 0:
            dy = me["pos"][1] - recs[k - 1]["self"]["pos"][1]
            if me.get("onGround"):
                fall = 0.0
            elif dy < 0:
                fall -= dy
        yaw, pitch = _to_mf(me["yaw"], me["pitch"])
        eye = (me["pos"][0], me["pos"][1] + 1.62, me["pos"][2])
        atk_speed = ATTACK_SPEED.get(held_name or "", 4.0)
        meter = min(1.0, (since_reset + 0.5) / (20.0 / atk_speed))
        use_ticks = use_ticks + 1 if me.get("using") else 0
        s = {"t": rec["tick"], "self": {
            "pos": me["pos"], "vel": me["vel"], "onGround": me["onGround"], "yaw": yaw, "pitch": pitch,
            "health": me.get("health"), "food": me.get("food"), "saturation": me.get("saturation"),
            "absorption": me.get("absorption", 0.0), "held": held_name, "hotbar": hotbar,
            "offhand": me.get("offhand"), "counts": counts, "using": me.get("using", False),
            "useTicks": use_ticks, "meter": meter, "atkSpeed": atk_speed, "ticksSinceAttack": since_reset,
            "fall": fall, "height": max(0.0, me["pos"][1] - ground_y), "cooldowns": cooldowns, "effects": effects},
            "opp": {"present": False}}
        if opp.get("present") and opp.get("pos"):
            s["opp"] = {"present": True, "kind": opp.get("kind"), "pos": opp["pos"], "vel": [0, 0, 0],
                        "onGround": opp.get("onGround", True), "health": opp.get("health"), "usingItem": False,
                        "reach": _reach(eye, opp["pos"])}
        states.append(s)

        # meter bookkeeping for the next tick, from what happened during this tick
        ev = rec["ev"]
        if ev.get("wcThrows", 0):
            last_wc = k
            wc_used += ev["wcThrows"]
        throws = ev.get("wcThrows", 0) + ev.get("potionThrows", 0) + ev.get("pearlThrows", 0)
        attacked = ev.get("swings", 0) > 0 and throws == 0
        swapped = bool(ev.get("mainChanges"))
        since_reset = 0 if (attacked or swapped) else since_reset + 1

    for k in range(1, len(recs)):
        s_prev, rec, prev_rec = states[k - 1], recs[k], recs[k - 1]
        ev, me = rec["ev"], rec["self"]
        a = spec.noop()
        throws = ev.get("wcThrows", 0)
        pots = ev.get("potionThrows", 0)
        a[h["throw"]] = 1 if throws else 0
        if pots:
            a[h["item"]] = 2  # replay packets do not say which potion; fights start pre-potted, so this is rare
        elif "totem_of_undying" in (ev.get("offChanges") or []):
            a[h["item"]] = 1
        role_before = kit.role_of_item(s_prev["self"]["held"])
        role_after = kit.role_of_item(states[k]["self"]["held"])
        if role_after != role_before and role_after in spec.slot_options:
            a[h["slot"]] = spec.slot_options.index(role_after)
        if ev.get("swings", 0) > 0 and throws == 0 and pots == 0 and ev.get("pearlThrows", 0) == 0:
            a[h["attack"]] = 1
        a[h["use"]] = 1 if me.get("using") else 0
        v = me["vel"]
        if prev_rec["self"]["onGround"] and not me["onGround"] and 0.3 <= v[1] <= 0.6:
            a[h["jump"]] = 1
        a[h["sprint"]] = 1 if me.get("sprinting") else 0
        # movement keys relative to where the player was looking
        yaw0, _ = _to_mf(prev_rec["self"]["yaw"], prev_rec["self"]["pitch"])
        lx, lz = -math.sin(yaw0), -math.cos(yaw0)
        dx = me["pos"][0] - prev_rec["self"]["pos"][0]
        dz = me["pos"][2] - prev_rec["self"]["pos"][2]
        fwd, side = dx * lx + dz * lz, dx * (-lz) + dz * lx
        a[h["forward"]] = 2 if fwd > 0.05 else (0 if fwd < -0.05 else 1)
        a[h["strafe"]] = 2 if side > 0.05 else (0 if side < -0.05 else 1)
        # aim relative to the bearing to the dummy (same parameterization as the env)
        if s_prev["opp"].get("present"):
            yaw1, pitch1 = _to_mf(me["yaw"], me["pitch"])
            eye = np.array(me["pos"]) + [0, 1.62, 0]
            tgt = np.array(s_prev["opp"]["pos"]) + [0, 1.95 * 0.6, 0]
            d = tgt - eye
            t_yaw = math.atan2(-d[0], -d[2])
            t_pitch = math.atan2(d[1], math.hypot(d[0], d[2]))
            off = _wrap_deg(math.degrees(yaw1 - t_yaw))
            a[h["yaw"]] = int(np.argmin([abs(off - b) for b in YAW_BINS_DEG]))
            pd = math.degrees(pitch1 - t_pitch)
            if me["pitch"] > 60:
                a[h["pitch"]] = PITCH_MODES.index("down")
            elif abs(math.degrees(pitch1)) < 3 and abs(pd) > 6:
                a[h["pitch"]] = PITCH_MODES.index("level")
            elif pd > 6:
                a[h["pitch"]] = PITCH_MODES.index("above")
            elif pd < -6:
                a[h["pitch"]] = PITCH_MODES.index("below")

        # enforce the env mask; count how often human play disagrees with it
        m = compute_mask(spec, s_prev, mask_cfg)
        heads, table = split_mask(spec, m)
        for name in ("slot", "throw", "item", "use", "jump", "forward", "strafe", "sprint", "yaw", "pitch"):
            if not heads[h[name]][a[h[name]]]:
                stats.masked_fixes[name] = stats.masked_fixes.get(name, 0) + 1
                a[h[name]] = spec.noop()[h[name]]
        if a[h["attack"]] and not table[a[h["slot"]], 1]:
            stats.masked_fixes["attack"] = stats.masked_fixes.get("attack", 0) + 1
            a[h["attack"]] = 0

        t_frac = min((k - 1) / max_ticks, 1.0)
        dec = spec.decode(a)
        obs.append(build_obs(spec, s_prev, t_frac, opp_pops, prev_action))
        acts.append(a)
        masks.append(m)
        opp_pops += ev.get("oppPops", 0)
        prev_action = dec
        stats.samples += 1

        act_log = []
        if dec["throw"]:
            act_log.append({"wind": True})
        if dec["attack"]:
            atk = "jab" if role_after == "spear" else ("mace" if role_after == "mace" else "melee")
            act_log.append({"attack": atk, "swapped": role_after != role_before, "fall": s_prev["self"]["fall"],
                            "from": s_prev["self"]["held"]})
        log.append({"t": rec["tick"], "self": {"onGround": me["onGround"], "food": me.get("food"), "vel": me["vel"]},
                    "ev": {"oppDamageTypes": ev.get("oppDamageTypes", [])}, "act": act_log})
    return np.array(obs, np.float32), np.array(acts, np.int64), np.array(masks, bool), log


def fight_metrics(fight: dict) -> dict:
    recs = fight["ticks"]
    evs = [r["ev"] for r in recs]
    win = fight["result"] == "kill"
    return {
        "win": win,
        "used_pearl": sum(e.get("pearlThrows", 0) for e in evs) > 0,
        "pearls": sum(e.get("pearlThrows", 0) for e in evs),
        "ticks": len(recs),
        "ttk_s": len(recs) / 20.0 if win else None,
        "pops": sum(e.get("oppPops", 0) for e in evs),
        "smash_hits": sum(sum(1 for d in e.get("oppDamageTypes", []) if d == "mace_smash") for e in evs),
        "hits": sum(len(e.get("oppDamageTypes", [])) for e in evs),
        "wind_charges": sum(e.get("wcThrows", 0) for e in evs),
        "potions": sum(e.get("potionThrows", 0) for e in evs),
        "food_start": recs[0]["self"].get("food"),
        "food_end": recs[-1]["self"].get("food"),
    }

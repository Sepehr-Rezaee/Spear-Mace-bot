"""Technique detectors over per-tick episode logs (EnvConfig.log_ticks=True, or converted replays).

Definitions follow how spear-mace players use the terms (1 tick = 50 ms):
  attr_swap_attack  any attack sent in the same tick as a hotbar change
  lunge_swap        holding the wind charge (whose meter fills in 5 ticks), swap to the spear and jab
                    in the same tick, so the jab gets the wind charge's full meter and Lunge fires
                    without waiting the spear's ~23-tick cooldown
  reach_swap        holding the spear, swap to the mace and hit in the same tick, so the mace hit keeps
                    the spear's 4.5-block reach; reach_swap_smash = the same with > 1.5 blocks of fall
  lunge             a jab followed within 3 ticks by a hunger drop or a horizontal speed spike
  wind_slam         a mace smash inside an airtime that began with a wind charge throw
  smash_chain       a second (or later) smash in the same airtime, made possible by Wind Burst
Stun slams (spear -> axe -> mace) are out of scope: the kit has no axe.
"""
from __future__ import annotations

import math

TECH = {"lunge_speed": 0.6, "wind_window": 80}


def _role(name):
    if not name:
        return None
    if name.endswith("_spear") or name == "spear":
        return "spear"
    return name


def detect(log: list[dict]) -> dict:
    c = {"attr_swap_attack": 0, "lunge_swap": 0, "reach_swap": 0, "reach_swap_smash": 0, "lunge": 0,
         "wind_slam": 0, "smash_chain": 0, "smash_attacks": 0, "jabs": 0, "wind_charges": 0}
    last_wind_t = -10**9
    airborne_since_wind = False
    smashes_this_air = 0
    for k, rec in enumerate(log):
        t, me = rec["t"], rec["self"]
        if me.get("onGround"):
            airborne_since_wind = False
            smashes_this_air = 0
        for a in rec.get("act", []):
            if a.get("wind"):
                c["wind_charges"] += 1
                last_wind_t = t
                airborne_since_wind = True
            atk = a.get("attack")
            if not atk:
                continue
            swapped = bool(a.get("swapped"))
            src = _role(a.get("from"))
            fall = a.get("fall", 0.0) or 0.0
            if swapped:
                c["attr_swap_attack"] += 1
            if atk == "jab":
                c["jabs"] += 1
                if swapped and src == "wind_charge":
                    c["lunge_swap"] += 1
                food0 = me.get("food")
                for nxt in log[k + 1:k + 4]:
                    v = nxt["self"].get("vel") or [0, 0, 0]
                    f1 = nxt["self"].get("food")
                    if (food0 is not None and f1 is not None and f1 < food0) or math.hypot(v[0], v[2]) > TECH["lunge_speed"]:
                        c["lunge"] += 1
                        break
            elif atk in ("mace", "melee"):
                if swapped and src == "spear":
                    c["reach_swap"] += 1
                if fall > 1.5:
                    c["smash_attacks"] += 1
                    if swapped and src == "spear":
                        c["reach_swap_smash"] += 1
                    if airborne_since_wind and t - last_wind_t <= TECH["wind_window"]:
                        c["wind_slam"] += 1
                    smashes_this_air += 1
                    if smashes_this_air >= 2:
                        c["smash_chain"] += 1
    return c

"""Hand-written spear-mace bot (baseline). Acts in the same action space as the learners and
uses the core attribute swaps the way a player would:

  APPROACH  hold the wind charge (its meter fills in 5 ticks); to close distance or poke, swap to
            the spear and jab in the same tick (lunge swap: full meter without the spear's 23 ticks)
  LAUNCH    on the ground within 6 blocks: look down, jump, throw a wind charge, then hold the spear
  AIR       drift toward the target; once falling (>1.5 blocks) and within 4.5 blocks, swap to the
            mace and hit in the same tick (reach swap smash). Wind Burst throws us back up after a
            smash, so go back to the spear and repeat while airborne
  RECOVER   on landing, go back to holding the wind charge
"""
from __future__ import annotations

import numpy as np

from .spec import YAW_BINS_DEG, ActionSpec, MaskConfig, attack_valid_for_role, bearing_frame, held_role


class RuleBot:
    def __init__(self, spec: ActionSpec, mask_cfg: MaskConfig | None = None):
        self.spec = spec
        self.cfg = mask_cfg or MaskConfig()
        self.phase: dict[int, str] = {}
        self.air_ticks: dict[int, int] = {}

    def reset(self, arena: int) -> None:
        self.phase[arena] = "approach"
        self.air_ticks[arena] = 0

    def act(self, arena: int, s: dict) -> np.ndarray:
        sp, h = self.spec, self.spec.head_index
        a = sp.noop()
        phase = self.phase.setdefault(arena, "approach")
        me, opp = s["self"], s["opp"]
        if not opp.get("present"):
            return a
        hdist, *_ = bearing_frame(s)
        reach = opp.get("reach", 99)
        on_ground = me.get("onGround", False)
        cur = held_role(sp.kit, s)
        wc_ready = "wind_charge" in me.get("hotbar", []) and me.get("cooldowns", {}).get("wind_charge", 0) <= 0
        slot_idx = {r: i for i, r in enumerate(sp.slot_options)}

        def hold(role):
            a[h["slot"]] = slot_idx[role] if role != cur and role in slot_idx else 0

        a[h["yaw"]] = YAW_BINS_DEG.index(0.0)
        a[h["pitch"]] = 0  # aim at the target

        if phase == "air":
            self.air_ticks[arena] = self.air_ticks.get(arena, 0) + 1
            a[h["forward"]] = 2 if hdist > 1.2 else (0 if hdist < 0.5 else 1)
            if me["vel"][1] < 0 and attack_valid_for_role("mace", s, self.cfg, from_role=cur if cur != "mace" else None):
                hold("mace")
                a[h["attack"]] = 1          # reach swap (from the spear) + smash in one tick
                return a
            if on_ground and self.air_ticks[arena] > 4:
                self.phase[arena] = "approach"
                hold("wind_charge")
                return a
            hold("spear")                   # stay on the spear for the next reach swap
            return a

        # approach / launch (launching from point-blank range drops us onto the target)
        if on_ground and wc_ready and hdist <= 6.0:
            a[h["pitch"]] = 3               # straight down
            a[h["jump"]] = 1
            a[h["throw"]] = 1
            hold("spear")                   # throw, then end the tick holding the spear
            self.phase[arena] = "air"
            self.air_ticks[arena] = 0
            return a

        if hdist < self.cfg.spear_min_reach + 0.3:
            a[h["forward"]] = 0             # too close for the spear while the wind charge cools down
        else:
            a[h["forward"]] = 2 if hdist > 3.0 else 1
        a[h["sprint"]] = 1 if hdist > 3.0 else 0
        in_reach = self.cfg.spear_min_reach <= reach <= self.cfg.spear_max_reach
        if attack_valid_for_role("spear", s, self.cfg, from_role=cur if cur != "spear" else None) and (in_reach or hdist > 7.0):
            hold("spear")
            a[h["attack"]] = 1              # lunge swap when coming from the wind charge
            if not in_reach:
                a[h["pitch"]] = 4           # level look gives the longest lunge
        else:
            hold("wind_charge")             # charge the meter on the fast item
        return a

"""State vector, factored action heads and invalid-action masks.

Everything here is a pure function of the raw per-tick state sent by the bridge,
so masks and features can be unit-tested without Minecraft.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kit import Kit

YAW_BINS_DEG = [-60.0, -20.0, -6.0, 0.0, 6.0, 20.0, 60.0]
PITCH_MODES = ["target", "above", "below", "down", "level"]
HELD_ROLES = ["spear", "mace", "wind_charge", "shield", "totem", "potion", "other", "empty"]


@dataclass
class MaskConfig:
    jab_min_meter: float = 0.95      # spear jab needs a (near) full attack meter
    lunge_min_food: int = 6          # Lunge only fires with >= 6 hunger points
    spear_min_reach: float = 2.0     # spear deals no damage when too close
    spear_max_reach: float = 4.5
    melee_reach: float = 3.0         # mace / normal melee reach (eye to hitbox)
    smash_min_fall: float = 1.5      # mace smash needs > 1.5 blocks of fall
    swap_reach: float = 4.5          # mace hit swapped from the spear keeps the spear's reach (no minimum)
    potion_refresh_ticks: int = 200  # re-pot Strength/Speed only when under 10 s remain
    use_masks: bool = True           # False = flat PPO (every action always allowed)


@dataclass
class ActionSpec:
    kit: Kit
    slot_options: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.slot_options:
            self.slot_options = ["keep"] + self.kit.weapon_roles

    @property
    def heads(self) -> list[tuple[str, int]]:
        return [
            ("slot", len(self.slot_options)),
            ("attack", 2),
            ("use", 2),
            ("throw", 2),
            ("item", 4),       # none / re-totem / splash Strength / splash Speed
            ("jump", 2),
            ("forward", 3),    # back / none / forward
            ("strafe", 3),     # left / none / right
            ("sprint", 2),
            ("yaw", len(YAW_BINS_DEG)),
            ("pitch", len(PITCH_MODES)),
        ]

    @property
    def nvec(self) -> list[int]:
        return [n for _, n in self.heads]

    @property
    def head_index(self) -> dict[str, int]:
        return {name: i for i, (name, _) in enumerate(self.heads)}

    @property
    def mask_dim(self) -> int:
        # per-head masks, then attack-validity for each slot option (conditional mask)
        return sum(self.nvec) + 2 * len(self.slot_options)

    def decode(self, a: np.ndarray | list[int]) -> dict:
        """Action indices -> semantic action for the bridge."""
        a = [int(x) for x in a]
        h = self.head_index
        role = self.slot_options[a[h["slot"]]]
        slot = -1 if role == "keep" else self.kit.slot_of(role)
        item = a[h["item"]]
        item_slot = {2: self.kit.slot_of("potion_strength"), 3: self.kit.slot_of("potion_speed")}.get(item, -1)
        return {
            "slot": slot,
            "attack": a[h["attack"]],
            "use": a[h["use"]],
            "throw": a[h["throw"]],
            "item": item,
            "itemSlot": item_slot,
            "jump": a[h["jump"]],
            "forward": a[h["forward"]] - 1,
            "strafe": a[h["strafe"]] - 1,
            "sprint": a[h["sprint"]],
            "yawOff": YAW_BINS_DEG[a[h["yaw"]]],
            "pitchMode": a[h["pitch"]],
        }

    def noop(self) -> np.ndarray:
        h = self.head_index
        a = np.zeros(len(self.heads), dtype=np.int64)
        a[h["forward"]] = 1
        a[h["strafe"]] = 1
        a[h["yaw"]] = YAW_BINS_DEG.index(0.0)
        return a


# ------------------------------------------------------------------ helpers
def held_role(kit: Kit, s: dict) -> str:
    return kit.role_of_item(s["self"].get("held"))


def hotbar_count(s: dict, name: str) -> int:
    return int(s["self"].get("counts", {}).get(name, 0))


def wind_cooldown(s: dict) -> float:
    return float(s["self"].get("cooldowns", {}).get("wind_charge", 0))


def bearing_frame(s: dict) -> tuple[float, float, float, float]:
    """Horizontal distance, unit forward vector (fx, fz) from agent to opponent, and dy."""
    sp = s["self"]["pos"]
    if not s["opp"].get("present"):
        return 0.0, 0.0, 1.0, 0.0
    op = s["opp"]["pos"]
    dx, dz = op[0] - sp[0], op[2] - sp[2]
    d = math.hypot(dx, dz)
    if d < 1e-6:
        return 0.0, 0.0, 1.0, op[1] - sp[1]
    return d, dx / d, dz / d, op[1] - sp[1]


# ------------------------------------------------------------------ masks
def attack_valid_for_role(role: str, s: dict, cfg: MaskConfig, from_role: str | None = None) -> bool:
    """Can an attack with `role` in hand land this tick? `from_role` is what was held before a
    same-tick swap: a swap keeps the old item's meter (lunge swap) and, from the spear, its reach."""
    me, opp = s["self"], s["opp"]
    present = bool(opp.get("present"))
    # The server checks an attack against the position from the tick it was chosen on: the bridge sends
    # it right after that tick's position packet, and a human client handles the attack key before its
    # movement step. So the current reach and fall distance are the ones that decide validity.
    reach = float(opp.get("reach", 99.0)) if present else 99.0
    fall = float(me.get("fall", 0.0))
    if role == "spear":
        if me.get("meter", 0.0) < cfg.jab_min_meter:
            return False
        in_reach = present and cfg.spear_min_reach <= reach <= cfg.spear_max_reach
        can_lunge = me.get("food", 0) >= cfg.lunge_min_food
        return in_reach or can_lunge
    if role == "mace":
        limit = cfg.swap_reach if from_role == "spear" else cfg.melee_reach
        return present and fall > cfg.smash_min_fall and reach <= limit
    return False


def compute_mask(spec: ActionSpec, s: dict, cfg: MaskConfig) -> np.ndarray:
    nvec = spec.nvec
    if not cfg.use_masks:
        return np.ones(spec.mask_dim, dtype=bool)
    h = spec.head_index
    parts = [np.ones(n, dtype=bool) for n in nvec]
    me = s["self"]
    cur_role = held_role(spec.kit, s)

    # slot: only roles that exist in the hotbar right now
    for i, role in enumerate(spec.slot_options):
        if role != "keep":
            parts[h["slot"]][i] = spec.kit.slot_of(role) >= 0 and me["hotbar"][spec.kit.slot_of(role)] is not None

    # throw wind charge: a stack on the hotbar and off cooldown
    parts[h["throw"]][1] = "wind_charge" in me.get("hotbar", []) and wind_cooldown(s) <= 0

    # item: re-totem only after the offhand totem popped, a potion only when its effect runs low
    hotbar = me.get("hotbar", [None] * 9)
    has_totem_hotbar = any(n == "totem_of_undying" for n in hotbar)
    parts[h["item"]][1] = me.get("offhand") != "totem_of_undying" and has_totem_hotbar
    eff = me.get("effects", {})
    for opt, (role, effect) in {2: ("potion_strength", "strength"), 3: ("potion_speed", "speed")}.items():
        i = spec.kit.slot_of(role)
        left = eff.get(effect, {}).get("left", 0)
        parts[h["item"]][opt] = i >= 0 and hotbar[i] == "splash_potion" and left < cfg.potion_refresh_ticks

    # attack (unconditional view = with the current item); the conditional table follows
    by_slot = np.zeros((len(spec.slot_options), 2), dtype=bool)
    by_slot[:, 0] = True
    for i, role in enumerate(spec.slot_options):
        r = cur_role if role == "keep" else role
        by_slot[i, 1] = attack_valid_for_role(r, s, cfg, from_role=cur_role if r != cur_role else None)
    parts[h["attack"]][1] = bool(by_slot[:, 1].any())

    return np.concatenate(parts + [by_slot.reshape(-1)])


def split_mask(spec: ActionSpec, mask: np.ndarray):
    """Split a flat mask into per-head masks and the (n_slot, 2) attack table."""
    out, i = [], 0
    for n in spec.nvec:
        out.append(mask[..., i:i + n])
        i += n
    table = mask[..., i:].reshape(*mask.shape[:-1], len(spec.slot_options), 2)
    return out, table


def action_is_valid(spec: ActionSpec, a, mask: np.ndarray) -> bool:
    heads, table = split_mask(spec, mask)
    for k, (m, ai) in enumerate(zip(heads, a)):
        if k == spec.head_index["attack"]:
            continue
        if not m[int(ai)]:
            return False
    return bool(table[int(a[spec.head_index["slot"]]), int(a[spec.head_index["attack"]])])


# ------------------------------------------------------------------ observation
OBS_FEATURES = [
    "opp_present", "opp_hdist/10", "opp_dy/5", "opp_reach/5",
    "self_v_fwd", "self_v_side", "self_vy",
    "opp_v_fwd", "opp_v_side", "opp_vy",
    "aim_sin", "aim_cos", "pitch/(pi/2)",
    "on_ground", "height/10", "fall/10",
    "health/20", "absorption/16", "food/20", "saturation/20",
    "meter", "atk_speed/4", "ticks_since_attack/40",
    "using", "use_ticks/20",
    *[f"held_{r}" for r in HELD_ROLES],
    "wind_charges/64", "wind_cooldown/10", "totems/4", "offhand_totem", "potions/22",
    "speed_left/600", "strength_left/600", "regen_left/200",
    "opp_health/20", "opp_on_ground", "opp_using_item", "opp_totems_popped/3",
    "opp_is_player", "time_frac",
    "prev_attack", "prev_throw", "prev_swap",
]
OBS_DIM = len(OBS_FEATURES)


def build_obs(spec: ActionSpec, s: dict, t_frac: float, opp_pops: int, prev: dict | None = None) -> np.ndarray:
    me, opp = s["self"], s["opp"]
    hdist, fx, fz, dy = bearing_frame(s)
    # side axis is forward rotated by +90 degrees around y
    sx, sz = -fz, fx

    def frame(v):
        return v[0] * fx + v[2] * fz, v[0] * sx + v[2] * sz, v[1]

    sv = frame(me["vel"])
    ov = frame(opp.get("vel", [0, 0, 0])) if opp.get("present") else (0.0, 0.0, 0.0)

    # aim error: our look direction vs bearing to the opponent (mineflayer yaw: 0 faces -z)
    look_x, look_z = -math.sin(me["yaw"]), -math.cos(me["yaw"])
    cross = look_x * fz - look_z * fx
    dot = look_x * fx + look_z * fz

    role = held_role(spec.kit, s)
    held = [1.0 if role == r else 0.0 for r in HELD_ROLES]
    eff = me.get("effects", {})
    prev = prev or {}
    f = [
        1.0 if opp.get("present") else 0.0,
        hdist / 10.0,
        dy / 5.0,
        min(float(opp.get("reach", 20.0)), 20.0) / 5.0 if opp.get("present") else 4.0,
        sv[0], sv[1], sv[2],
        ov[0], ov[1], ov[2],
        cross, dot, me["pitch"] / (math.pi / 2),
        1.0 if me.get("onGround") else 0.0,
        min(me.get("height", 0.0), 20.0) / 10.0,
        min(me.get("fall", 0.0), 30.0) / 10.0,
        (me.get("health") or 0) / 20.0,
        (me.get("absorption") or 0) / 16.0,
        (me.get("food") or 0) / 20.0,
        (me.get("saturation") or 0) / 20.0,
        float(me.get("meter", 0.0)),
        float(me.get("atkSpeed", 1.0)) / 4.0,
        min(me.get("ticksSinceAttack", 40), 40) / 40.0,
        1.0 if me.get("using") else 0.0,
        min(me.get("useTicks", 0), 40) / 20.0,
        *held,
        min(hotbar_count(s, "wind_charge"), 192) / 64.0,
        min(wind_cooldown(s), 20) / 10.0,
        hotbar_count(s, "totem_of_undying") / 4.0,
        1.0 if me.get("offhand") == "totem_of_undying" else 0.0,
        hotbar_count(s, "splash_potion") / 22.0,
        min(eff.get("speed", {}).get("left", 0), 1200) / 600.0,
        min(eff.get("strength", {}).get("left", 0), 1200) / 600.0,
        min(eff.get("regeneration", {}).get("left", 0), 400) / 200.0,
        (opp.get("health") or 0) / 20.0 if opp.get("present") else 0.0,
        1.0 if opp.get("onGround") else 0.0,
        1.0 if opp.get("usingItem") else 0.0,
        opp_pops / 3.0,
        1.0 if opp.get("kind") == "player" else 0.0,
        t_frac,
        float(prev.get("attack", 0)),
        float(prev.get("throw", 0)),
        1.0 if prev.get("slot", -1) >= 0 else 0.0,
    ]
    out = np.asarray(f, dtype=np.float32)
    assert out.shape[0] == OBS_DIM, (out.shape, OBS_DIM)
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)

"""Real-time Minecraft spear-mace environment (one env step = one 50 ms game tick).

Vectorized over arenas: each arena has its own Mineflayer agent bot and dummy.
Arenas that finish an episode are reset via RCON while the others keep playing;
during a reset the arena returns `active=False` and its transitions must be
ignored by the learner (see `info["active"]`).
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field, replace

import gymnasium as gym
import numpy as np

from .bridge_client import BridgeClient
from .kit import Kit
from .rcon import Rcon, looks_like_error
from .spec import OBS_DIM, ActionSpec, MaskConfig, bearing_frame, build_obs, compute_mask


@dataclass
class RewardConfig:
    damage_dealt: float = 1.0
    damage_taken: float = 1.0
    hit: float = 0.5           # any registered hit on the opponent (covers damage hidden by absorption)
    totem_pop: float = 10.0
    kill: float = 20.0
    death: float = 20.0
    time_penalty: float = 0.01  # per tick, pushes time-to-kill down
    out_of_bounds: float = 5.0


@dataclass
class EnvConfig:
    arenas: int = 1
    first_arena: int = 0             # global number of this env's first arena (bridge --first-arena)
    bridge_host: str = "127.0.0.1"
    bridge_port: int = 5555
    rcon_host: str = "127.0.0.1"
    rcon_port: int = 25575
    rcon_password: str = "spearmace"
    kit_path: str = "configs/kit.json"
    username_prefix: str = "agent"
    arena_spacing: float = 256.0
    center_y: float = -60.0
    max_ticks: int = 600
    max_dist: float = 40.0
    spawn_dist: tuple[float, float] = (5.0, 9.0)
    spawn_angle: tuple[float, float] = (-180.0, 180.0)
    use_kit_function: bool = True    # reset via the spearmace datapack (one command) when it is loaded
    speed: float = 1.0               # game speed: server runs /tick rate 20*speed; bridge must use --speed
    reset_min_ticks: int = 8
    reset_timeout_ticks: int = 120
    log_ticks: bool = False
    seed: int = 0
    reward: RewardConfig = field(default_factory=RewardConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)


class ArenaState:
    def __init__(self):
        self.phase = "resetting"
        self.s: dict | None = None
        self.reset_ticks = 0
        self.spawn = (0.0, 0.0, 0.0)
        self.ep_ticks = 0
        self.prev_opp_h = None
        self.prev_self_h = 20.0
        self.prev_abs = 0.0
        self.opp_pops = 0
        self.missing_opp = 0
        self.prev_action: dict | None = None
        self.stats: dict = {}
        self.log: list = []


def _new_stats() -> dict:
    return dict(ret=0.0, ticks=0, dmg_dealt=0.0, dmg_taken=0.0, pops=0, hits=0, jabs=0, mace_hits=0,
                smash_hits=0, wind_charges=0, potions=0, retotems=0, attr_swap_attacks=0, lunge_swaps=0,
                reach_swaps=0, slot_changes=0, misses=0, food_start=None, food_end=None, late_ticks=0)


class SpearMaceVecEnv(gym.vector.VectorEnv):
    metadata = {"autoreset_mode": "custom: arenas reset in place and report active=False"}

    def __init__(self, cfg: EnvConfig, bridge: BridgeClient | None = None, rcon: Rcon | None = None):
        self.cfg = cfg
        self.kit = Kit.load(cfg.kit_path)
        self.spec = ActionSpec(self.kit)
        self.num_envs = cfg.arenas
        self.single_observation_space = gym.spaces.Box(-10, 10, (OBS_DIM,), np.float32)
        self.single_action_space = gym.spaces.MultiDiscrete(self.spec.nvec)
        self.observation_space = gym.spaces.Box(-10, 10, (self.num_envs, OBS_DIM), np.float32)
        self.action_space = gym.spaces.MultiDiscrete(np.tile(self.spec.nvec, (self.num_envs, 1)))
        self.rng = random.Random(cfg.seed)
        self.bridge = bridge or BridgeClient(cfg.bridge_host, cfg.bridge_port)
        self.rcon = rcon or Rcon(cfg.rcon_host, cfg.rcon_port, cfg.rcon_password).connect()
        self.arenas = [ArenaState() for _ in range(self.num_envs)]
        self.kit_function = False
        if cfg.use_kit_function:
            try:
                self.kit_function = "spearmace" in self.rcon.command("datapack list enabled")
            except Exception:
                self.kit_function = False
        self.bridge.wait_spawned(self.num_envs)
        self._sync_speed()

    def _sync_speed(self) -> None:
        bs = getattr(self.bridge, "bridge_speed", None)
        if bs is not None and abs(bs - self.cfg.speed) > 1e-6:
            raise RuntimeError(f"bridge runs at game speed x{bs} but this run asked for x{self.cfg.speed}; "
                               f"restart the bridge with --speed {self.cfg.speed} (or pass --speed {bs})")
        if hasattr(self.rcon, "command"):
            resp = self.rcon.command(f"tick rate {20 * self.cfg.speed:g}")
            if self.cfg.speed != 1.0 or "rate" in resp.lower():
                print(f"[env] server tick rate {20 * self.cfg.speed:g}/s: {resp.strip()[:80]}")

    # ------------------------------------------------------------- helpers
    def center(self, i: int) -> tuple[float, float, float]:
        return ((self.cfg.first_arena + i) * self.cfg.arena_spacing + 0.5, self.cfg.center_y, 0.5)

    def player(self, i: int) -> str:
        return f"{self.cfg.username_prefix}{self.cfg.first_arena + i}"

    def _obs(self, i: int) -> np.ndarray:
        ar = self.arenas[i]
        return build_obs(self.spec, ar.s, min(ar.ep_ticks / self.cfg.max_ticks, 1.0), ar.opp_pops, ar.prev_action)

    def _mask(self, i: int) -> np.ndarray:
        return compute_mask(self.spec, self.arenas[i].s, self.cfg.mask)

    def _legal(self, i: int) -> np.ndarray:
        """Masks with masking switched on, used to measure illegal actions of the flat agent."""
        if self.cfg.mask.use_masks:
            return self._mask(i)
        return compute_mask(self.spec, self.arenas[i].s, replace(self.cfg.mask, use_masks=True))

    def start_reset(self, i: int) -> None:
        ar = self.arenas[i]
        self.bridge.reset_local(i, slot=max(self.kit.slot_of("spear"), 0))
        dist = self.rng.uniform(*self.cfg.spawn_dist)
        ang = self.rng.uniform(*self.cfg.spawn_angle)
        cmds, spawn = self.kit.reset_commands(self.cfg.first_arena + i, self.player(i), self.center(i), dist, ang,
                                              use_function=self.kit_function)
        for c in cmds:
            resp = self.rcon.command(c)
            if not c.startswith("kill") and looks_like_error(resp):
                print(f"[env] arena {i}: command failed: {c}\n      -> {resp}")
        ar.phase = "resetting"
        ar.reset_ticks = 0
        ar.spawn = spawn

    def _ready(self, i: int) -> bool:
        ar, s = self.arenas[i], self.arenas[i].s
        if s is None or ar.reset_ticks < self.cfg.reset_min_ticks:
            return False
        me, opp = s["self"], s["opp"]
        if not opp.get("present") or (opp.get("health") or 0) < self.kit.dummy_health - 0.01:
            return False
        if (me.get("health") or 0) < 19.5:
            return False
        sp = me["pos"]
        if math.dist((sp[0], sp[2]), (ar.spawn[0], ar.spawn[2])) > 1.5:
            return False
        spear = self.kit.slot_of("spear")
        if spear >= 0 and me["hotbar"][spear] is None:
            return False
        want = len(self.kit.raw["agent"].get("fight_start_effects", []))
        return len(me.get("effects", {})) >= want

    def _begin_episode(self, i: int) -> None:
        ar = self.arenas[i]
        ar.phase = "active"
        ar.ep_ticks = 0
        ar.prev_opp_h = ar.s["opp"].get("health")
        ar.prev_self_h = ar.s["self"].get("health") or 20.0
        ar.prev_abs = ar.s["self"].get("absorption") or 0.0
        ar.opp_pops = 0
        ar.missing_opp = 0
        ar.prev_action = None
        ar.stats = _new_stats()
        ar.stats["food_start"] = ar.s["self"].get("food")
        ar.log = []

    def _advance_reset(self, i: int) -> None:
        ar = self.arenas[i]
        ar.reset_ticks += ar.s.get("ticks", 1)
        if self._ready(i):
            self._begin_episode(i)
        elif ar.reset_ticks > self.cfg.reset_timeout_ticks:
            print(f"[env] arena {i}: reset timed out, retrying")
            self.start_reset(i)

    # ------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng.seed(seed)
        for i in range(self.num_envs):
            self.bridge.flush(i)
            self.start_reset(i)
        deadline = time.time() + 30
        while any(a.phase != "active" for a in self.arenas):
            got = self.bridge.take_all(range(self.num_envs))
            for i, ar in enumerate(self.arenas):
                ar.s = got[i]  # active arenas keep draining too
                if ar.phase != "active":
                    self._advance_reset(i)
            if time.time() > deadline:
                raise TimeoutError("arenas did not become ready; check the server log and smoke test")
        obs = np.stack([self._obs(i) for i in range(self.num_envs)])
        masks = np.stack([self._mask(i) for i in range(self.num_envs)])
        legal = np.stack([self._legal(i) for i in range(self.num_envs)])
        return obs, {"action_mask": masks, "legal_mask": legal, "active": np.ones(self.num_envs, dtype=bool)}

    def pause(self) -> None:
        for i in range(self.num_envs):
            self.bridge.idle(i)

    def step(self, actions):
        actions = np.asarray(actions)
        n = self.num_envs
        rew = np.zeros(n, dtype=np.float32)
        term = np.zeros(n, dtype=bool)
        trunc = np.zeros(n, dtype=bool)
        was_active = np.array([a.phase == "active" for a in self.arenas])
        finished: list[dict] = []
        final_obs: list = [None] * n

        for i, ar in enumerate(self.arenas):
            if ar.phase == "active":
                dec = self.spec.decode(actions[i])
                self.bridge.act(i, dec, ar.s["t"])
                ar.prev_action = dec

        got = self.bridge.take_all(range(n))  # all arenas on their newest tick, see BridgeClient.take_all
        for i, ar in enumerate(self.arenas):
            s = got[i]
            ar.s = s
            if not was_active[i]:
                self._advance_reset(i)
                continue
            r, done, info = self._transition(i)
            rew[i] = r
            if done:
                term[i] = info["terminated"]
                trunc[i] = not info["terminated"]
                final_obs[i] = self._obs(i)
                finished.append(info["episode"])
                self.start_reset(i)

        obs = np.stack([self._obs(i) for i in range(n)])
        masks = np.stack([self._mask(i) for i in range(n)])
        legal = np.stack([self._legal(i) for i in range(n)])
        active = np.array([a.phase == "active" for a in self.arenas])
        info = {"action_mask": masks, "legal_mask": legal, "active": active, "was_active": was_active,
                "final_obs": final_obs, "episodes": finished}
        return obs, rew, term, trunc, info

    # ------------------------------------------------------------- reward
    def _transition(self, i: int):
        ar, s, cfg = self.arenas[i], self.arenas[i].s, self.cfg
        w = cfg.reward
        ev = s.get("ev", {})
        me, opp = s["self"], s["opp"]
        ticks = int(s.get("ticks", 1))
        ar.ep_ticks += ticks
        st = ar.stats

        # damage dealt from the opponent's health bar; totem pops count as a lethal hit
        pops = int(ev.get("oppTotemPops", 0))
        died = bool(ev.get("oppDied", False))
        h = opp.get("health") if opp.get("present") else None
        prev_h = ar.prev_opp_h if ar.prev_opp_h is not None else self.kit.dummy_health
        if pops > 0 or died:
            dealt = prev_h
        elif h is not None:
            dealt = max(0.0, prev_h - h)
        else:
            dealt = 0.0
        if h is not None:
            ar.prev_opp_h = h
        ar.opp_pops += pops
        hits = len(ev.get("oppDamageTypes", []))

        # damage taken (health + absorption), own totem pops count as lethal
        sh = me.get("health") or 0.0
        sa = me.get("absorption") or 0.0
        taken = max(0.0, ar.prev_self_h - sh) + max(0.0, ar.prev_abs - sa)
        if ev.get("selfTotemPops", 0):
            taken = max(taken, ar.prev_self_h)
        ar.prev_self_h, ar.prev_abs = sh, sa
        self_died = bool(ev.get("selfDied", False))

        r = (w.damage_dealt * dealt - w.damage_taken * taken + w.hit * hits + w.totem_pop * pops
             + (w.kill if died else 0.0) - (w.death if self_died else 0.0) - w.time_penalty * ticks)

        hdist, *_ = bearing_frame(s)
        if opp.get("present"):
            ar.missing_opp = 0
        else:
            ar.missing_opp += ticks
        terminated = died or self_died
        reason = "kill" if died else ("death" if self_died else None)
        if not terminated:
            if ar.ep_ticks >= cfg.max_ticks:
                reason = "timeout"
            elif opp.get("present") and hdist > cfg.max_dist:
                reason = "out_of_bounds"
                r -= w.out_of_bounds
            elif ar.missing_opp > 40:
                reason = "lost_opponent"

        # bookkeeping for metrics
        st["ret"] += r
        st["ticks"] = ar.ep_ticks
        st["dmg_dealt"] += dealt
        st["dmg_taken"] += taken
        st["pops"] += pops
        st["hits"] += hits
        st["smash_hits"] += sum(1 for d in ev.get("oppDamageTypes", []) if d == "mace_smash")
        st["wind_charges"] += int(ev.get("windCharges", 0))
        st["potions"] += int(ev.get("potions", 0))
        st["retotems"] += int(ev.get("retotems", 0))
        st["slot_changes"] += int(ev.get("slotChanges", 0))
        st["late_ticks"] += max(0, ticks - 1)
        for a in s.get("act", []):
            atk = a.get("attack")
            if atk == "jab":
                st["jabs"] += 1
            elif atk in ("mace", "melee"):
                st["mace_hits"] += 1
            elif atk == "miss":
                st["misses"] += 1
            if atk and a.get("swapped"):
                st["attr_swap_attacks"] += 1
                src = a.get("from") or ""
                if atk == "jab" and src == "wind_charge":
                    st["lunge_swaps"] += 1
                elif atk in ("mace", "melee") and src.endswith("_spear"):
                    st["reach_swaps"] += 1

        if cfg.log_ticks:
            ar.log.append({"t": s["t"], "ticks": ticks, "r": r, "self": {k: me.get(k) for k in (
                "pos", "vel", "onGround", "health", "food", "meter", "fall", "height", "held", "slot")},
                "opp": {k: opp.get(k) for k in ("pos", "health", "reach", "present")},
                "ev": ev, "act": s.get("act", [])})

        done = reason is not None
        info = {"terminated": terminated}
        if done:
            st["food_end"] = me.get("food")
            st["win"] = bool(died)
            st["reason"] = reason
            st["ttk_s"] = ar.ep_ticks / 20.0 if died else None
            st["arena"] = i
            ep = dict(st)
            if cfg.log_ticks:
                ep["log"] = ar.log
            info["episode"] = ep
        return r, done, info

    def close(self, **kwargs):
        try:
            self.pause()
        finally:
            self.bridge.close()
            self.rcon.close()

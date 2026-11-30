"""Mechanics smoke test against the real server (arena 0). Run after the bridge is up.

  python scripts/smoke_test.py

Checks, in order: kit, effects and dummy present; spear jab damage + Lunge; lunge swap (wind charge
-> spear + jab in one tick); wind charge self-launch; mace smash from a drop; reach-swap smash from
beyond normal reach (spear -> mace + hit in one tick) and the Wind Burst re-launch; plain mace hit;
rule-bot episodes; tick timing. Writes logs/smoke_test.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spearmace.env import EnvConfig, SpearMaceVecEnv  # noqa: E402
from spearmace.rule_bot import RuleBot  # noqa: E402

NOOP = {"slot": -1, "attack": 0, "use": 0, "throw": 0, "item": 0, "jump": 0, "forward": 0, "strafe": 0,
        "sprint": 0, "yawOff": 0.0, "pitchMode": 0}


class Probe:
    def __init__(self, env: SpearMaceVecEnv):
        self.env, self.b, self.r = env, env.bridge, env.rcon
        self.s = env.arenas[0].s
        self.step_ms = []

    def tick(self, **kw) -> dict:
        a = dict(NOOP, **kw)
        t0 = time.perf_counter()
        self.b.act(0, a, self.s["t"])
        self.s = self.b.take(0)
        self.step_ms.append((time.perf_counter() - t0) * 1000)
        return self.s

    def wait(self, n: int) -> list[dict]:
        return [self.tick() for _ in range(n)]

    def place(self, dz: float, dy: float = 0.0, settle: int = 25):
        """Fresh arena, then put the agent dz blocks south of the dummy (facing it), dy blocks up."""
        self.env.start_reset(0)
        for _ in range(200):
            self.s = self.b.take(0)
            self.env.arenas[0].s = self.s
            self.env._advance_reset(0)
            if self.env.arenas[0].phase == "active":
                break
        cx, cy, cz = self.env.center(0)
        self.r.command(f"tp agent0 {cx:.2f} {cy + dy:.2f} {cz + dz:.2f} 180 0")
        self.wait(settle)

    def opp_h(self):
        return self.s["opp"].get("health")


class _Tee:
    """Print to the console and append to a log file under logs/."""
    def __init__(self, path):
        import sys as _s
        path.parent.mkdir(exist_ok=True)
        self.f, self.out = open(path, "w", encoding="utf-8"), _s.stdout

    def write(self, x):
        self.out.write(x)
        self.f.write(x)
        self.f.flush()

    def flush(self):
        self.out.flush()


def main():
    sys.stdout = _Tee(Path(__file__).resolve().parents[1] / "logs" / "smoke_test.log")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0, help="game speed; must match the bridge's --speed")
    cli = ap.parse_args()
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tests": {}, "speed": cli.speed}
    env = SpearMaceVecEnv(EnvConfig(arenas=1, max_ticks=10_000, log_ticks=False, speed=cli.speed))
    env.reset(seed=0)
    pr = Probe(env)
    T = report["tests"]

    def record(name, ok, **info):
        T[name] = {"ok": bool(ok), **info}
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(info, default=str)}")

    # 1. kit + dummy
    s = pr.wait(3)[-1]
    me = s["self"]
    record("kit_and_dummy", s["opp"].get("present") and me["hotbar"][env.kit.slot_of("spear")] is not None,
           hotbar=me["hotbar"], offhand=me["offhand"], opp=s["opp"].get("kind"), opp_health=pr.opp_h(),
           food=me["food"], held=me["held"], kit_datapack=env.kit_function)
    record("fight_start_effects", {"strength", "speed"} <= set(me.get("effects", {})), effects=me.get("effects"))

    # 2. spear jab + lunge, trying each jab packet sequence until one deals damage
    jab_ok_mode = None
    for mode in ("stab_swing", "swing_stab", "attack_entity"):
        pr.place(dz=3.6)
        h0, food0 = pr.opp_h(), pr.s["self"]["food"]
        pos0 = pr.s["self"]["pos"]
        after = [pr.tick(attack=1, jabMode=mode, pitchMode=0)] + pr.wait(12)
        h1 = min((x["opp"].get("health") or h0) for x in after)
        hits = sum(len(x["ev"]["oppDamageTypes"]) for x in after)
        types = sorted({d for x in after for d in x["ev"]["oppDamageTypes"]})
        max_hspeed = max(math.hypot(x["self"]["vel"][0], x["self"]["vel"][2]) for x in after)
        moved = math.dist((pos0[0], pos0[2]), (after[-1]["self"]["pos"][0], after[-1]["self"]["pos"][2]))
        food1 = after[-1]["self"]["food"]
        info = dict(mode=mode, dmg=round(h0 - h1, 2), hits=hits, damage_types=types, max_hspeed=round(max_hspeed, 3),
                    moved=round(moved, 2), food_before=food0, food_after=food1)
        if hits > 0 or h1 < h0:
            jab_ok_mode = mode
            record("spear_jab", True, **info)
            record("lunge", food1 < food0 or moved > 1.0, **info)
            break
        print(f"      jab mode {mode} did nothing: {info}")
    if not jab_ok_mode:
        record("spear_jab", False, note="no jab packet order dealt damage; see bridge log")
    report["jab_mode"] = jab_ok_mode

    # 2b. lunge swap: hold the wind charge until its meter is full, then swap to the spear and jab in one tick
    pr.place(dz=3.6)
    pr.tick(slot=env.kit.slot_of("wind_charge"))
    pr.wait(6)
    h0, food0, meter0 = pr.opp_h(), pr.s["self"]["food"], pr.s["self"]["meter"]
    pos0 = pr.s["self"]["pos"]
    after = [pr.tick(slot=env.kit.slot_of("spear"), attack=1, jabMode=jab_ok_mode or "stab_swing")] + pr.wait(12)
    moved = math.dist((pos0[0], pos0[2]), (after[-1]["self"]["pos"][0], after[-1]["self"]["pos"][2]))
    hits = sum(len(x["ev"]["oppDamageTypes"]) for x in after)
    record("lunge_swap", hits > 0 or moved > 1.0 or after[-1]["self"]["food"] < food0,
           wind_charge_meter=round(meter0, 2), hits=hits, moved=round(moved, 2), food_before=food0,
           food_after=after[-1]["self"]["food"], dmg=round(h0 - min((x["opp"].get("health") or h0) for x in after), 2))

    # 3. wind charge self-launch
    pr.place(dz=4.0)
    y0 = pr.s["self"]["pos"][1]
    wc0 = pr.s["self"]["counts"].get("wind_charge", 0)
    pr.tick(throw=1, jump=1, pitchMode=3)
    traj = pr.wait(30)
    peak = max(x["self"]["pos"][1] for x in traj) - y0
    wc1 = traj[-1]["self"]["counts"].get("wind_charge", 0)
    cd = max(x["self"]["cooldowns"].get("wind_charge", 0) for x in traj[:3])
    record("wind_charge_launch", peak > 2.5, peak_height=round(peak, 2), charges_before=wc0, charges_after=wc1,
           cooldown_seen=cd)

    # 4. smash from a drop: put the agent 7 blocks above the arena, dz blocks off the dummy, and hit once
    #    falling > 1.5 blocks within `max_reach`. swap=True holds the spear and swaps to the mace in the hit tick.
    def drop_and_hit(swap: bool, dz: float, max_reach: float):
        pr.place(dz=dz, dy=7.0, settle=1)
        if not swap:
            pr.tick(slot=env.kit.slot_of("mace"))
        h0 = pr.opp_h()
        hit_at = None
        first = []
        for k in range(40):
            s = pr.s
            if s["self"]["fall"] > 1.5 and s["opp"].get("reach", 9) <= max_reach and s["self"]["vel"][1] < 0:
                first = [pr.tick(slot=env.kit.slot_of("mace") if swap else -1, attack=1)]
                hit_at = (round(s["self"]["fall"], 2), round(s["opp"]["reach"], 2), s["self"]["held"])
                break
            pr.tick()
        after = first + pr.wait(12)
        pops = sum(x["ev"]["oppTotemPops"] for x in after)
        types = sorted({d for x in after for d in x["ev"]["oppDamageTypes"]})
        h1 = min((x["opp"].get("health") or 0) for x in after) if after else h0
        dmg = (h0 - h1) if not pops else h0
        relaunch = max(x["self"]["vel"][1] for x in after) if after else 0.0
        return dict(fall_reach_held=hit_at, health_before=h0, health_after=h1, totem_pops=pops,
                    damage_types=types, dmg_lower_bound=round(dmg, 2), max_up_velocity_after=round(relaunch, 2))

    held_info = drop_and_hit(swap=False, dz=1.3, max_reach=3.0)
    record("mace_smash_drop", held_info["fall_reach_held"] is not None and
           (held_info["dmg_lower_bound"] > 0 or held_info["totem_pops"] > 0), **held_info)
    record("wind_burst_relaunch", held_info["max_up_velocity_after"] > 0.5, **held_info)
    swap_info = drop_and_hit(swap=True, dz=2.6, max_reach=4.4)
    record("reach_swap_smash_beyond_3_blocks", swap_info["fall_reach_held"] is not None and
           (swap_info["dmg_lower_bound"] > 0 or swap_info["totem_pops"] > 0), **swap_info)

    # 5. plain mace hit on the ground for comparison
    pr.place(dz=2.2)
    pr.tick(slot=env.kit.slot_of("mace"))
    pr.wait(25)
    h0 = pr.opp_h()
    after = [pr.tick(attack=1)] + pr.wait(8)
    h1 = min((x["opp"].get("health") or h0) for x in after)
    record("mace_ground_hit", h1 < h0 or any(x["ev"]["oppDamageTypes"] for x in after), dmg=round(h0 - h1, 2),
           damage_types=sorted({d for x in after for d in x["ev"]["oppDamageTypes"]}))

    # 6. rule-bot episodes through the normal env API
    bot = RuleBot(env.spec, env.cfg.mask)
    env.cfg.max_ticks = 600
    obs, info = env.reset(seed=1)
    bot.reset(0)
    eps = []
    t_end = time.time() + 120
    while len(eps) < 3 and time.time() < t_end:
        obs, r, term, trunc, info = env.step(bot.act(0, env.arenas[0].s)[None])
        if not info["was_active"][0]:
            bot.reset(0)
        eps += info["episodes"]
    record("rule_bot_episodes", len(eps) > 0, episodes=[{k: e[k] for k in (
        "reason", "ttk_s", "dmg_dealt", "pops", "smash_hits", "wind_charges", "lunge_swaps", "reach_swaps",
        "jabs")} for e in eps])

    # 7. timing
    ms = sorted(pr.step_ms)
    stats = env.bridge.stats[-3:]
    record("timing", ms[len(ms) // 2] < 60 / cli.speed, python_step_ms_median=round(ms[len(ms) // 2], 1),
           python_step_ms_p95=round(ms[int(len(ms) * 0.95)], 1), bridge_stats=stats)

    env.pause()
    out = ROOT / "logs" / "smoke_test.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    n_ok = sum(1 for v in T.values() if v["ok"])
    print(f"\n{n_ok}/{len(T)} checks passed. Report: {out}")
    env.close()


if __name__ == "__main__":
    main()

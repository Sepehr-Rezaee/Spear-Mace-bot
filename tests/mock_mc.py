"""A crude stand-in for Paper + the Node bridge, used ONLY to test plumbing offline
(env bookkeeping, masks, rule bot control flow, PPO code paths). Its physics and
damage numbers are rough approximations and none of its outputs are results.
"""
from __future__ import annotations

import math
import re


class MockArena:
    def __init__(self, i, center, kit):
        self.i, self.center, self.kit = i, center, kit
        self.tick = 0
        self.action = None
        self.restore()
        self.dummy_h = 0.0
        self.dummy_totems = 0
        self.dummy_present = False

    def restore(self):
        self.pos = [self.center[0], self.center[1], self.center[2] + 6]
        self.vel = [0.0, 0.0, 0.0]
        self.on_ground = True
        self.yaw, self.pitch = 0.0, 0.0
        self.health, self.food = 20.0, 20
        self.hotbar = [None] * 9
        self.counts = {}
        for e in self.kit.hotbar:
            name = e["id"].replace("minecraft:", "")
            self.hotbar[e["slot"]] = name
            self.counts[name] = self.counts.get(name, 0) + int(e.get("count", 1))
        self.offhand = "totem_of_undying"
        self.effects = {}
        self.slot = self.kit.slot_of("spear")
        self.since_attack = 100
        self.pending_reset = False
        self.fall = 0.0
        self.wc_cd = 0
        self.ev = self.empty_ev()
        self.acts = []

    @staticmethod
    def empty_ev():
        return {"oppTotemPops": 0, "oppDied": False, "oppDamageTypes": [], "selfTotemPops": 0, "selfDied": False,
                "selfDamageTypes": [], "attacksSent": [], "slotChanges": 0, "windCharges": 0, "potions": 0, "retotems": 0}

    def reach(self):
        eye = (self.pos[0], self.pos[1] + 1.62, self.pos[2])
        c = self.center
        cx = min(max(eye[0], c[0] - 0.3), c[0] + 0.3)
        cy = min(max(eye[1], c[1]), c[1] + 1.95)
        cz = min(max(eye[2], c[2] - 0.3), c[2] + 0.3)
        return math.dist(eye, (cx, cy, cz))

    def bearing(self):
        dx, dz = self.center[0] - self.pos[0], self.center[2] - self.pos[2]
        d = math.hypot(dx, dz) or 1e-6
        return dx / d, dz / d, d

    def hurt_dummy(self, dmg, kind):
        if not self.dummy_present:
            return
        self.ev["oppDamageTypes"].append(kind)
        if dmg >= self.dummy_h:
            if self.dummy_totems > 0:
                self.dummy_totems -= 1
                self.dummy_h = 1.0
                self.ev["oppTotemPops"] += 1
            else:
                self.dummy_h = 0.0
                self.ev["oppDied"] = True
                self.dummy_present = False
        else:
            self.dummy_h -= dmg

    SPEED = {"netherite_spear": 0.87, "mace": 0.6}

    def meter(self, name):
        return min(1.0, (self.since_attack + 0.5) / (20.0 / self.SPEED.get(name or "", 4.0)))

    def apply(self, a):
        log = {"t": self.tick, "a": a}
        fx, fz, d = self.bearing()
        start = self.slot
        start_item = self.hotbar[start] or ""
        log["from"] = start_item or None
        meter = self.meter(start_item)  # a same-tick swap keeps the old item's meter
        if a["throw"] and self.counts.get("wind_charge", 0) > 0 and self.wc_cd <= 0:
            self.counts["wind_charge"] -= 1
            self.wc_cd = 10
            self.ev["windCharges"] += 1
            if a["pitchMode"] == 3 and self.pos[1] - self.center[1] < 1.0:
                self.vel[1] = 1.1
                self.on_ground = False
            self.ev["slotChanges"] += 1
        if a["slot"] >= 0 and a["slot"] != self.slot:
            self.slot = a["slot"]
            self.ev["slotChanges"] += 1
            self.pending_reset = True
        if self.slot != start:
            log["swapped"] = True
        if a["attack"]:
            held = self.hotbar[self.slot] or ""
            r = self.reach()
            if held.endswith("_spear"):
                log["attack"] = "jab"
                if meter >= 0.95:
                    if 2.0 <= r <= 4.5:
                        self.hurt_dummy(2.5, "spear")
                    if self.food >= 6:
                        self.vel[0] += fx * 0.9
                        self.vel[2] += fz * 0.9
                        self.food -= 3
            elif held == "mace" and r <= (4.5 if start_item.endswith("_spear") else 3.0):
                log["attack"] = "mace"
                if self.fall > 1.5:
                    f = self.fall
                    dmg = 3 + 4 * min(f, 3) + 2 * max(0, min(f - 3, 5)) + max(0, f - 8)
                    self.hurt_dummy(dmg * 0.6, "mace_smash")
                else:
                    self.hurt_dummy(2.0 * meter, "player_attack")
            else:
                log["attack"] = "miss"
            self.since_attack = 0
            log["fall"] = self.fall
        self.action = a
        self.acts.append(log)

    def step(self):
        self.tick += 1
        if self.pending_reset:
            self.since_attack = 0
            self.pending_reset = False
        else:
            self.since_attack += 1
        self.wc_cd = max(0, self.wc_cd - 1)
        a = self.action or {"forward": 0, "strafe": 0, "jump": 0, "sprint": 0}
        fx, fz, _ = self.bearing()
        sx, sz = -fz, fx
        speed = 0.13 * (1.3 if a.get("sprint") else 1.0)
        mvx = (fx * a.get("forward", 0) + sx * a.get("strafe", 0)) * speed
        mvz = (fz * a.get("forward", 0) + sz * a.get("strafe", 0)) * speed
        if self.on_ground and a.get("jump"):
            self.vel[1] = 0.42
            self.on_ground = False
        self.vel[0] = self.vel[0] * (0.6 if self.on_ground else 0.91) + mvx
        self.vel[2] = self.vel[2] * (0.6 if self.on_ground else 0.91) + mvz
        oldy = self.pos[1]
        for k in range(3):
            self.pos[k] += self.vel[k]
        if not self.on_ground:
            self.vel[1] = (self.vel[1] - 0.08) * 0.98
        if self.pos[1] <= self.center[1]:
            self.pos[1] = self.center[1]
            self.vel[1] = 0.0
            self.on_ground = True
        dy = self.pos[1] - oldy
        if self.on_ground:
            self.fall = 0.0
        elif dy < 0:
            self.fall -= dy
        meter = self.meter(self.hotbar[self.slot])
        s = {
            "t": self.tick, "ms": 0,
            "self": {"pos": list(self.pos), "vel": list(self.vel), "onGround": self.on_ground, "yaw": self.yaw,
                     "pitch": self.pitch, "health": self.health, "food": self.food, "saturation": 5.0,
                     "absorption": 0.0, "slot": self.slot, "held": self.hotbar[self.slot], "hotbar": list(self.hotbar),
                     "offhand": self.offhand, "counts": dict(self.counts), "using": False, "useTicks": 0,
                     "meter": meter, "atkSpeed": 1.0, "ticksSinceAttack": self.since_attack, "fall": self.fall,
                     "height": self.pos[1] - self.center[1], "cooldowns": {"wind_charge": self.wc_cd},
                     "effects": dict(self.effects)},
            "opp": {"present": False},
            "ev": self.ev, "act": self.acts,
        }
        if self.dummy_present or self.ev["oppDied"]:
            s["opp"] = {"present": True, "id": 7, "kind": "zombie", "pos": list(self.center), "vel": [0, 0, 0],
                        "yaw": 0, "onGround": True, "health": self.dummy_h, "usingItem": False,
                        "reach": self.reach(), "height": 1.95}
        self.ev = self.empty_ev()
        self.acts = []
        return {"type": "obs", "a": self.i, "t": self.tick, "s": s}


class MockWorld:
    def __init__(self, kit, arenas=1, spacing=256.0, center_y=-60.0):
        self.kit = kit
        self.arenas = [MockArena(i, (i * spacing + 0.5, center_y, 0.5), kit) for i in range(arenas)]


class MockBridge:
    def __init__(self, world: MockWorld):
        self.world = world
        self.spawned = set(range(len(world.arenas)))

    def wait_spawned(self, n, timeout=0):
        return None

    def act(self, arena, action, obs_tick):
        self.world.arenas[arena].apply(action)

    def reset_local(self, arena, slot=0):
        ar = self.world.arenas[arena]
        ar.since_attack, ar.fall, ar.action = 100, 0.0, None
        ar.slot = slot

    def idle(self, arena):
        self.world.arenas[arena].action = None

    def flush(self, arena):
        pass

    def take(self, arena, timeout=0):
        from spearmace.bridge_client import merge_observations
        return merge_observations([self.world.arenas[arena].step()])

    def take_all(self, arenas, timeout=0):
        return {a: self.take(a) for a in arenas}

    def close(self):
        pass


class MockRcon:
    def __init__(self, world: MockWorld):
        self.world = world
        self.log = []

    def _arena_for(self, x):
        return min(self.world.arenas, key=lambda a: abs(a.center[0] - x))

    def command(self, cmd):
        self.log.append(cmd)
        if cmd.startswith("datapack list"):
            return "There are no data packs enabled"
        m = re.match(r"effect give agent(\d+) minecraft:(\w+) (\d+)", cmd)
        if m and m.group(2) in ("strength", "speed"):
            self.world.arenas[int(m.group(1))].effects[m.group(2)] = {"amp": 1, "left": int(m.group(3)) * 20}
            return "Applied effect"
        m = re.match(r"tp (agent(\d+)) ([-\d.]+) ([-\d.]+) ([-\d.]+)", cmd)
        if m:
            ar = self.world.arenas[int(m.group(2))]
            ar.pos = [float(m.group(3)), float(m.group(4)), float(m.group(5))]
            ar.vel = [0.0, 0.0, 0.0]
            ar.on_ground, ar.fall = ar.pos[1] <= ar.center[1], 0.0
            return "Teleported"
        m = re.match(r"summon \S+ ([-\d.]+) ([-\d.]+) ([-\d.]+)", cmd)
        if m:
            ar = self._arena_for(float(m.group(1)))
            ar.dummy_present, ar.dummy_h, ar.dummy_totems = True, self.world.kit.dummy_health, self.world.kit.dummy_totems
            return "Summoned new Zombie"
        m = re.match(r"clear agent(\d+)", cmd)
        if m:
            ar = self.world.arenas[int(m.group(1))]
            keep_pos = ar.pos
            ar.restore()
            ar.pos = keep_pos
            return "Removed items"
        m = re.match(r"kill @e\[tag=sm_a(\d+)\]", cmd)
        if m:
            self.world.arenas[int(m.group(1))].dummy_present = False
            return "Killed"
        return ""

    def close(self):
        pass

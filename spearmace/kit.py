"""Kit loading and the vanilla commands that rebuild an arena between episodes."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

ARMOR_SLOTS = {"head": "armor.head", "chest": "armor.chest", "legs": "armor.legs", "feet": "armor.feet"}


def _components(entry: dict) -> str:
    parts = []
    ench = entry.get("enchantments")
    if ench:
        inner = ",".join(f'"{k}":{v}' for k, v in ench.items())
        parts.append(f"minecraft:enchantments={{{inner}}}")
    if entry.get("potion"):
        parts.append(f'minecraft:potion_contents={{potion:"{entry["potion"]}"}}')
    return f"[{','.join(parts)}]" if parts else ""


def item_arg(entry: dict) -> str:
    """Item argument for /item replace, e.g. minecraft:mace[minecraft:enchantments={...}] 1"""
    return f"{entry['id']}{_components(entry)} {int(entry.get('count', 1))}"


def item_snbt(entry: dict) -> str:
    """Item stack SNBT for entity equipment (1.21.5+ format)."""
    comps = []
    ench = entry.get("enchantments")
    if ench:
        inner = ",".join(f'"{k}":{v}' for k, v in ench.items())
        comps.append(f'"minecraft:enchantments":{{{inner}}}')
    c = f",components:{{{','.join(comps)}}}" if comps else ""
    return f'{{id:"{entry["id"]}",count:{int(entry.get("count", 1))}{c}}}'


@dataclass
class Kit:
    raw: dict

    @classmethod
    def load(cls, path: str | Path) -> "Kit":
        return cls(json.loads(Path(path).read_text()))

    @property
    def hotbar(self) -> list[dict]:
        return self.raw["agent"]["hotbar"]

    def slot_of(self, role: str) -> int:
        for e in self.hotbar:
            if e["role"] == role:
                return int(e["slot"])
        return -1

    def role_of_item(self, name: str | None) -> str:
        if not name:
            return "empty"
        if name.endswith("_spear"):
            return "spear"
        if name == "mace":
            return "mace"
        if name == "wind_charge":
            return "wind_charge"
        if name == "shield":
            return "shield"
        if name == "totem_of_undying":
            return "totem"
        if "potion" in name:
            return "potion"
        return "other"

    @property
    def weapon_roles(self) -> list[str]:
        """Hotbar roles the agent can switch to directly (the slot head's options besides 'keep').
        The wind charge is one because lunge swaps start from holding it: its meter fills in 5 ticks."""
        return [r for r in ("spear", "mace", "wind_charge", "shield") if self.slot_of(r) >= 0]

    @property
    def dummy_totems(self) -> int:
        return int(self.raw["dummy"].get("totems", 0))

    @property
    def dummy_health(self) -> float:
        return float(self.raw["dummy"].get("health", 20))

    # ------------------------------------------------------------- commands
    def give_commands(self, player: str) -> list[str]:
        """Replace the whole inventory with the kit, equip armor, heal and feed."""
        a = self.raw["agent"]
        cmds = [f"clear {player}", f"effect clear {player}"]
        for e in a["hotbar"]:
            cmds.append(f"item replace entity {player} hotbar.{e['slot']} with {item_arg(e)}")
        for e in a.get("inventory", []):
            cmds.append(f"item replace entity {player} inventory.{e['slot']} with {item_arg(e)}")
        for k, e in a.get("armor", {}).items():
            cmds.append(f"item replace entity {player} {ARMOR_SLOTS[k]} with {item_arg(e)}")
        if a.get("offhand"):
            cmds.append(f"item replace entity {player} weapon.offhand with {item_arg(a['offhand'])}")
        cmds.append(f"effect give {player} minecraft:instant_health 1 10 true")
        cmds.append(f"effect give {player} minecraft:saturation 1 10 true")
        return cmds

    def effect_commands(self, player: str) -> list[str]:
        """Effects active at the start of every fight (pre-potted Strength II + Speed II)."""
        return [f"effect give {player} {e['id']} {int(e['seconds'])} {int(e['amplifier'])} true"
                for e in self.raw["agent"].get("fight_start_effects", [])]

    def datapack_files(self) -> dict[str, str]:
        """Datapack giving the kit to the command's executor: /function spearmace:kit (and kit_fight,
        which also applies the fight-start effects). patch_server_config.py maps /kit and /kitfight to them."""
        kit = "\n".join(c.replace(" @PLAYER", " @s") for c in self.give_commands("@PLAYER")) + "\n"
        fight = kit + "\n".join(c.replace(" @PLAYER", " @s") for c in self.effect_commands("@PLAYER")) + "\n"
        mcmeta = ('{"pack": {"description": "Spear-mace kit (CS 175 project)", '
                  '"min_format": [94, 0], "max_format": [94, 1]}}\n')
        return {
            "pack.mcmeta": mcmeta,
            "data/spearmace/function/kit.mcfunction": kit,
            "data/spearmace/function/kit_fight.mcfunction": fight,
        }

    def summon_dummy_command(self, x: float, y: float, z: float, tag: str) -> str:
        d = self.raw["dummy"]
        eq = []
        for k, e in d.get("armor", {}).items():
            eq.append(f"{k}:{item_snbt(e)}")
        totem = '{id:"minecraft:totem_of_undying",count:1}'
        t = int(d.get("totems", 0))
        if t >= 1:
            eq.append(f"offhand:{totem}")
        if t >= 2:
            eq.append(f"mainhand:{totem}")
        drop = "drop_chances:{head:0.0f,chest:0.0f,legs:0.0f,feet:0.0f,mainhand:0.0f,offhand:0.0f}"
        hp = float(d.get("health", 20))
        nbt = (
            f"{{NoAI:{'1b' if d.get('no_ai', True) else '0b'},PersistenceRequired:1b,Silent:1b,CanPickUpLoot:0b,"
            f"IsBaby:0b,Tags:[\"sm\",\"{tag}\"],DeathLootTable:\"minecraft:empty\","
            f"equipment:{{{','.join(eq)}}},{drop},"
            f"attributes:[{{id:\"minecraft:max_health\",base:{hp}d}}],Health:{hp}f}}"
        )
        return f"summon {d.get('entity', 'minecraft:zombie')} {x:.2f} {y:.2f} {z:.2f} {nbt}"

    def reset_commands(self, arena: int, player: str, center: tuple[float, float, float],
                       spawn_dist: float, spawn_angle_deg: float,
                       use_function: bool = False) -> tuple[list[str], tuple[float, float, float]]:
        cx, cy, cz = center
        tag = f"sm_a{arena}"
        ang = math.radians(spawn_angle_deg)
        px, pz = cx + spawn_dist * math.sin(ang), cz + spawn_dist * math.cos(ang)
        # Minecraft yaw: 0 faces +z, 90 faces -x. Face the dummy.
        yaw = math.degrees(math.atan2(-(cx - px), (cz - pz)))
        sel = f"x={cx:.1f},y={cy:.1f},z={cz:.1f},distance=..64"
        cmds = [
            f"kill @e[tag={tag}]",
            f"kill @e[type=minecraft:item,{sel}]",
            f"kill @e[type=minecraft:wind_charge,{sel}]",
            f"kill @e[type=minecraft:potion,{sel}]",
        ]
        if use_function:
            cmds.append(f"execute as {player} run function spearmace:kit_fight")
        else:
            cmds += self.give_commands(player) + self.effect_commands(player)
        cmds.append(f"tp {player} {px:.2f} {cy:.2f} {pz:.2f} {yaw:.1f} 0")
        cmds.append(self.summon_dummy_command(cx, cy, cz, tag))
        return cmds, (px, cy, pz)

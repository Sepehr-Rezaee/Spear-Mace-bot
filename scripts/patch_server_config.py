"""Patch Paper/Spigot configs after the first server start, and install the kit datapack + /kit.

  python scripts/patch_server_config.py --server server

* datapack server/<level-name>/datapacks/spearmace: /function spearmace:kit (and kit_fight)
* commands.yml aliases: /kit -> replace your inventory with the spear-mace kit (armor equipped,
  healed, fed); /kitfight -> the same plus Strength II + Speed II, exactly how every training fight
  starts. Both need operator rights (run `op <your name>` in the server console once).

* paper-global.yml: update-equipment-on-player-actions -> false (vanilla attribute swapping;
  the Attribute Swap Fixer plugin does the same and more, this is a belt-and-braces default)
* spigot.yml: relax movement checks so wind-charge launches and lunges are never rubber-banded
* bukkit.yml: no natural mob spawning
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spearmace.kit import Kit  # noqa: E402


def set_everywhere(node, key, value) -> int:
    n = 0
    if isinstance(node, dict):
        for k in list(node.keys()):
            if k == key:
                node[k] = value
                n += 1
            else:
                n += set_everywhere(node[k], key, value)
    elif isinstance(node, list):
        for x in node:
            n += set_everywhere(x, key, value)
    return n


def patch(path: Path, fn):
    if not path.exists():
        print(f"  missing {path} (start the server once first)")
        return
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    msg = fn(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"  {path.name}: {msg}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="server")
    p.add_argument("--kit", default="configs/kit.json")
    args = p.parse_args()
    root = Path(args.server)

    # kit datapack in the world folder (works before or after the world exists)
    level = "world"
    props = root / "server.properties"
    if props.exists():
        for line in props.read_text(encoding="utf-8").splitlines():
            if line.startswith("level-name="):
                level = line.split("=", 1)[1].strip() or "world"
    pack = root / level / "datapacks" / "spearmace"
    for rel, text in Kit.load(args.kit).datapack_files().items():
        f = pack / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
    print(f"  datapack written to {pack}")

    cmds = root / "commands.yml"
    data = yaml.safe_load(cmds.read_text(encoding="utf-8")) if cmds.exists() else None
    data = data or {"command-block-overrides": [], "ignore-vanilla-permissions": False, "aliases": {}}
    data.setdefault("aliases", {})
    data["aliases"] = data["aliases"] or {}
    data["aliases"]["kit"] = ["minecraft:function spearmace:kit"]
    data["aliases"]["kitfight"] = ["minecraft:function spearmace:kit_fight"]
    cmds.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print("  commands.yml: /kit and /kitfight aliases added")

    def paper_global(d):
        n = set_everywhere(d, "update-equipment-on-player-actions", False)
        return f"update-equipment-on-player-actions=false ({n} key(s))" if n else "key not found (plugin handles it)"

    def spigot(d):
        s = d.setdefault("settings", {})
        s["moved-wrongly-threshold"] = 10.0
        s["moved-too-quickly-multiplier"] = 1000.0
        return "movement checks relaxed"

    def bukkit(d):
        sl = d.setdefault("spawn-limits", {})
        for k in ("monsters", "animals", "water-animals", "water-ambient", "water-underground-creature", "axolotls", "ambient"):
            sl[k] = 0
        return "natural spawning off"

    patch(root / "config" / "paper-global.yml", paper_global)
    patch(root / "spigot.yml", spigot)
    patch(root / "bukkit.yml", bukkit)


if __name__ == "__main__":
    main()

"""One-time world setup over RCON, plus a dry run of every arena reset command.

  python scripts/setup_world.py --arenas 1

Game rule names changed in recent versions, so each rule is tried under its old and new
name and the first one the server accepts is used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spearmace.kit import Kit  # noqa: E402
from spearmace.rcon import Rcon, looks_like_error  # noqa: E402

GAMERULES = [  # (candidate names, value)
    (["doDaylightCycle", "advance_time"], "false"),
    (["doWeatherCycle", "advance_weather"], "false"),
    (["doMobSpawning", "spawn_mobs"], "false"),
    (["doPatrolSpawning", "spawn_patrols"], "false"),
    (["doTraderSpawning", "spawn_wandering_traders"], "false"),
    (["doInsomnia", "spawn_phantoms"], "false"),
    (["doMobLoot", "mob_drops"], "false"),
    (["doImmediateRespawn", "immediate_respawn"], "true"),
    (["announceAdvancements", "show_advancement_messages"], "false"),
    (["sendCommandFeedback", "send_command_feedback"], "false"),
    (["logAdminCommands", "log_admin_commands"], "false"),
    (["commandBlockOutput", "command_block_output"], "false"),
    (["spawnRadius", "respawn_radius"], "0"),
    (["keepInventory", "keep_inventory"], "false"),
]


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
    sys.stdout = _Tee(Path(__file__).resolve().parents[1] / "logs" / "setup_world.log")
    p = argparse.ArgumentParser()
    p.add_argument("--arenas", type=int, default=1)
    p.add_argument("--spacing", type=float, default=256.0)
    p.add_argument("--center-y", type=float, default=-60.0)
    p.add_argument("--kit", default="configs/kit.json")
    p.add_argument("--rcon-port", type=int, default=25575)
    p.add_argument("--rcon-password", default="spearmace")
    p.add_argument("--prefix", default="agent")
    args = p.parse_args()

    kit = Kit.load(args.kit)
    problems = 0
    with Rcon(port=args.rcon_port, password=args.rcon_password) as r:
        print("server:", r.command("version")[:120].replace("\n", " "))
        for names, value in GAMERULES:
            ok = False
            for name in names:
                resp = r.command(f"gamerule {name} {value}")
                if not looks_like_error(resp):
                    print(f"  gamerule {name} = {value}")
                    ok = True
                    break
            if not ok:
                print(f"  (skipped) none of {names} accepted")
        # world spawn 64 blocks north of arena 0, so a joining player never lands inside an arena
        for c in ["time set noon", "weather clear 1000000", "difficulty normal",
                  f"setworldspawn 0 {int(args.center_y)} -64", "kill @e[type=!minecraft:player]"]:
            resp = r.command(c)
            print(f"  {c} -> {resp.strip()[:80]}")

        packs = r.command("datapack list enabled")
        has_kit = "spearmace" in packs
        print(f"  kit datapack loaded: {has_kit}" + ("" if has_kit else
              "  (run scripts/patch_server_config.py, then restart the server or run /reload)"))
        for i in range(args.arenas):
            cx, cy, cz = i * args.spacing + 0.5, args.center_y, 0.5
            x0, z0 = int(cx) - 32, int(cz) - 32
            resp = r.command(f"forceload add {x0} {z0} {x0 + 64} {z0 + 64}")
            print(f"  arena {i}: forceload -> {resp.strip()[:80]}")
            player = f"{args.prefix}{i}"
            r.command(f"whitelist add {player}")  # harmless when the whitelist is off
            online = r.command("list")
            if player not in online:
                print(f"  arena {i}: whitelisted {player}; bot offline, so the kit dry run is skipped "
                      f"(start the bridge and rerun to check it)")
                continue
            r.command(f"gamemode survival {player}")
            cmds, spawn = kit.reset_commands(i, player, (cx, cy, cz), 7.0, 0.0)  # item-by-item: pinpoints bad syntax
            if has_kit:
                cmds.append(f"execute as {player} run function spearmace:kit_fight")
            for c in cmds:
                resp = r.command(c)
                bad = looks_like_error(resp) and not c.startswith("kill")
                if bad and ("No player was found" in resp or "No entity was found" in resp):
                    bad = False  # target went offline mid-run; not a syntax problem
                if bad:
                    problems += 1
                    print(f"  FAIL {c}\n       -> {resp.strip()}")
            print(f"  arena {i}: reset dry run done, agent spawn {tuple(round(v, 1) for v in spawn)}")
    if problems:
        print(f"\n{problems} command(s) failed. Paste this output to Claude to fix the kit syntax.")
        sys.exit(1)
    print("\nWorld ready.")


if __name__ == "__main__":
    main()

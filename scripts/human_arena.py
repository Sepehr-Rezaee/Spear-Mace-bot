"""Human reference fights: resets a dedicated arena for you over and over and times each kill
with server ticks. Record the whole session with Flashback; the replay becomes BC data.

  python scripts/human_arena.py --player YourName --fights 30

Each fight: fresh kit with Strength II + Speed II applied, spawn 5-9 blocks from a fresh 2-totem
dummy (same setup and distribution as the agent),
"GO" title, then the clock runs until the dummy dies or 30 s pass. Results go to
data/human/fights.csv (win, ttk in ticks and seconds).
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spearmace.kit import Kit  # noqa: E402
from spearmace.rcon import Rcon  # noqa: E402


def gametime(r: Rcon) -> int:
    m = re.search(r"(\d+)", r.command("time query gametime"))
    return int(m.group(1)) if m else -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--player", required=True)
    p.add_argument("--fights", type=int, default=30)
    p.add_argument("--arena", type=int, default=16, help="arena number (x = number * 256); keep it clear of training arenas")
    p.add_argument("--max-seconds", type=float, default=30.0)
    p.add_argument("--kit", default="configs/kit.json")
    p.add_argument("--rcon-password", default="spearmace")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    kit = Kit.load(args.kit)
    rng = random.Random(args.seed)
    cx, cy, cz = args.arena * 256 + 0.5, -60.0, 0.5
    tag = f"sm_a{args.arena}"
    out = ROOT / "data" / "human"
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "fights.csv", "a", newline="")
    w = csv.writer(f)
    if f.tell() == 0:
        w.writerow(["time", "fight", "win", "ttk_ticks", "ttk_s", "spawn_dist"])

    with Rcon(password=args.rcon_password) as r:
        print("server tick rate -> 20/s (normal speed for human play):", r.command("tick rate 20").strip()[:60])
        r.command(f"forceload add {int(cx) - 32} {int(cz) - 32} {int(cx) + 32} {int(cz) + 32}")
        r.command(f"gamemode survival {args.player}")
        use_fn = "spearmace" in r.command("datapack list enabled")
        for i in range(args.fights):
            dist = rng.uniform(5.0, 9.0)
            cmds, _ = kit.reset_commands(args.arena, args.player, (cx, cy, cz), dist, rng.uniform(-180, 180),
                                         use_function=use_fn)
            for c in cmds:
                r.command(c)
            r.command(f'title {args.player} title {{"text":"GO","color":"red"}}')
            t0 = gametime(r)
            win, t_end = False, None
            deadline = time.time() + args.max_seconds + 1
            while time.time() < deadline:
                if "passed" not in r.command(f"execute if entity @e[tag={tag}]"):
                    win, t_end = True, gametime(r)
                    break
                if gametime(r) - t0 >= args.max_seconds * 20:
                    break
                time.sleep(0.02)
            ttk = (t_end - t0) if win else None
            w.writerow([time.strftime("%H:%M:%S"), i, win, ttk, ttk / 20 if ttk else "", round(dist, 2)])
            f.flush()
            print(f"fight {i + 1}/{args.fights}: {'KILL in %.2f s' % (ttk / 20) if win else 'timeout'}")
            time.sleep(1.5)
    f.close()


if __name__ == "__main__":
    main()

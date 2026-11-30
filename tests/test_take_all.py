"""Reproduces the stuck one-tick-late states and checks that take_all() clears them.

A fake bridge ticks 4 arenas every PERIOD seconds, one bot after another about 1.5 ms apart (like
the real bridge), and counts actions whose obs tick is older than the arena's current tick (the
same rule as bridge/agent.js). Two one-off glitches are injected at tick GLITCH_AT:

  hold: arena 2's observation is delayed into the next tick (a GC pause can do this).
        Reading arenas one by one then leaves arenas 0 and 1 a tick behind for good.
  skip: arena 0 skips a physics tick and catches up next tick, ticking first in its burst
        (seen live on bot a4). A plain "everyone has reported" barrier then fires before
        arenas 1-3 send their new tick and stays a tick behind on them for good.

take_all() must recover from both on the next step.

Run: python tests/test_take_all.py   (or pytest)
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from spearmace.bridge_client import BridgeClient, merge_observations  # noqa: E402

PERIOD = 0.05
ARENAS = 4
TICKS = 120
GLITCH_AT = 30
GAP = 0.0015


def fake_bridge(port_box: list, late: list, ready: threading.Event, glitch: str):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port_box.append(srv.getsockname()[1])
    ready.set()
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    tick = [0] * ARENAS
    lock = threading.Lock()

    def reader():
        buf = b""
        while True:
            try:
                chunk = conn.recv(1 << 16)
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                m = json.loads(line)
                if m.get("type") == "act":
                    with lock:
                        if m["t"] < tick[m["a"]]:
                            late[m["a"]].append(tick[m["a"]])

    threading.Thread(target=reader, daemon=True).start()

    def send(msgs):
        conn.sendall(b"".join((json.dumps(m) + "\n").encode() for m in msgs))

    held = None
    start = time.perf_counter()
    for k in range(1, TICKS + 1):
        while time.perf_counter() < start + k * PERIOD:
            time.sleep(0.0005)
        for a in range(ARENAS):
            with lock:
                tick[a] = k
            msg = {"type": "obs", "a": a, "t": k, "s": {"t": k, "ev": {}}}
            victim = 2 if glitch == "hold" else 0
            if a == victim and k == GLITCH_AT:
                held = msg
                continue
            if a == victim and k == GLITCH_AT + 1:
                send([held, msg])
            else:
                send([msg])
            time.sleep(GAP)
    time.sleep(0.2)
    conn.close()
    srv.close()


def plain_barrier(bc: BridgeClient, arenas, timeout=1.0):
    """The first take_all(): wait until every arena has something, then drain."""
    deadline = time.time() + timeout
    with bc._cv:
        while any(not bc._pending[a] for a in arenas):
            if bc._closed:
                raise ConnectionError
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError
            bc._cv.wait(left)
        got = {a: bc._pending[a] for a in arenas}
        for a in arenas:
            bc._pending[a] = []
    return {a: merge_observations(o) for a, o in got.items()}


def run(glitch: str, reader: str) -> list[int]:
    port_box, late, ready = [], [[] for _ in range(ARENAS)], threading.Event()
    th = threading.Thread(target=fake_bridge, args=(port_box, late, ready, glitch), daemon=True)
    th.start()
    ready.wait()
    bc = BridgeClient(port=port_box[0], connect_timeout=5)
    s = [bc.take(a) for a in range(ARENAS)]
    try:
        while True:
            for a in range(ARENAS):
                bc.act(a, {}, s[a]["t"])
            if reader == "take_all":
                got = bc.take_all(range(ARENAS), timeout=1.0)
                s = [got[a] for a in range(ARENAS)]
            elif reader == "barrier":
                got = plain_barrier(bc, range(ARENAS))
                s = [got[a] for a in range(ARENAS)]
            else:
                s = [bc.take(a, timeout=1.0) for a in range(ARENAS)]
            time.sleep(0.004)  # policy forward + bookkeeping
    except (TimeoutError, ConnectionError):
        pass
    bc.close()
    th.join(timeout=2)
    return [len([t for t in l if t > GLITCH_AT + 3]) for l in late]


def test_take_all_recovers_from_a_held_observation():
    assert sum(run("hold", "take_all")) == 0


def test_take_all_recovers_from_a_skipped_tick():
    assert sum(run("skip", "take_all")) == 0


if __name__ == "__main__":
    n = TICKS - GLITCH_AT - 3
    print(f"late actions after the glitch, per arena (out of ~{n}):")
    for glitch, readers in (("hold", ("one_by_one", "take_all")), ("skip", ("barrier", "take_all"))):
        for r in readers:
            print(f"  {glitch:4s} {r:10s}", run(glitch, r))
    assert sum(run("hold", "one_by_one")) > n, "hold reproduction failed"
    assert sum(run("skip", "barrier")) > n, "skip reproduction failed"
    assert sum(run("hold", "take_all")) == 0 and sum(run("skip", "take_all")) == 0
    print("ok")

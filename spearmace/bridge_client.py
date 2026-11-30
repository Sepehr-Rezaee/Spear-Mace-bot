"""TCP client for bridge/bridge.js (newline-delimited JSON).

The bridge sends one observation per arena per game tick. If Python falls behind,
several ticks can arrive between two env steps; `take()` merges them so no damage,
totem pop or executed action is lost.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from collections import defaultdict

EVENT_COUNTERS = ("oppTotemPops", "selfTotemPops", "slotChanges", "windCharges", "potions", "retotems")
EVENT_FLAGS = ("oppDied", "selfDied")
EVENT_LISTS = ("oppDamageTypes", "selfDamageTypes", "attacksSent")


def merge_observations(obs_list: list[dict]) -> dict:
    """Merge consecutive per-tick observations: keep the newest state, accumulate events."""
    last = obs_list[-1]
    if len(obs_list) == 1:
        merged = dict(last["s"])
        merged["ticks"] = 1
        return merged
    merged = dict(last["s"])
    ev = {k: 0 for k in EVENT_COUNTERS}
    ev.update({k: False for k in EVENT_FLAGS})
    ev.update({k: [] for k in EVENT_LISTS})
    acts: list = []
    for o in obs_list:
        e = o["s"].get("ev", {})
        for k in EVENT_COUNTERS:
            ev[k] += e.get(k, 0)
        for k in EVENT_FLAGS:
            ev[k] = ev[k] or bool(e.get(k, False))
        for k in EVENT_LISTS:
            ev[k] += list(e.get(k, []))
        acts += list(o["s"].get("act", []))
    merged["ev"] = ev
    merged["act"] = acts
    merged["ticks"] = len(obs_list)
    return merged


class BridgeClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5555, connect_timeout: float = 60.0):
        self.host, self.port = host, port
        self.sock: socket.socket | None = None
        self._cv = threading.Condition()
        self._pending: dict[int, list[dict]] = defaultdict(list)
        self._latest_tick: dict[int, int] = {}
        self.spawned: set[int] = set()
        self.bridge_speed: float | None = None
        self.stats: list = []
        self._closed = False
        self._connect(connect_timeout)
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _connect(self, timeout: float) -> None:
        deadline = time.time() + timeout
        last_err = None
        while time.time() < deadline:
            try:
                self.sock = socket.create_connection((self.host, self.port), timeout=5)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.sock.settimeout(None)
                return
            except OSError as e:
                last_err = e
                time.sleep(1.0)
        raise ConnectionError(f"could not reach bridge at {self.host}:{self.port}: {last_err}")

    def _read_loop(self) -> None:
        buf = b""
        while not self._closed:
            try:
                chunk = self.sock.recv(1 << 16)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._handle(msg)
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def _handle(self, msg: dict) -> None:
        kind = msg.get("type")
        with self._cv:
            if kind == "obs":
                a = msg["a"]
                msg["_rx"] = time.monotonic()
                self._pending[a].append(msg)
                if len(self._pending[a]) > 400:  # nobody is consuming; keep memory bounded
                    self._pending[a] = self._pending[a][-200:]
                self._latest_tick[a] = msg["t"]
                self.spawned.add(a)
            elif kind == "status":
                if "speed" in msg:
                    self.bridge_speed = float(msg["speed"])
                if msg.get("event") == "spawn":
                    self.spawned.add(msg["a"])
                elif msg.get("event") == "end":
                    self.spawned.discard(msg["a"])
            elif kind == "stats":
                self.stats.append(msg["stats"])
                self.stats = self.stats[-100:]
            self._cv.notify_all()

    # ------------------------------------------------------------------ API
    def send(self, msg: dict) -> None:
        self.sock.sendall((json.dumps(msg, separators=(",", ":")) + "\n").encode())

    def act(self, arena: int, action: dict, obs_tick: int) -> None:
        self.send({"type": "act", "a": arena, "t": obs_tick, "u": action})

    def reset_local(self, arena: int, slot: int = 0) -> None:
        self.send({"type": "reset_local", "a": arena, "slot": slot})

    def idle(self, arena: int) -> None:
        self.send({"type": "idle", "a": arena})

    def flush(self, arena: int) -> None:
        with self._cv:
            self._pending[arena].clear()

    def take(self, arena: int, timeout: float = 2.0) -> dict:
        """Block until at least one new observation for `arena` exists, then merge and return all of them."""
        deadline = time.time() + timeout
        with self._cv:
            while not self._pending[arena]:
                if self._closed:
                    raise ConnectionError("bridge connection closed")
                left = deadline - time.time()
                if left <= 0:
                    raise TimeoutError(f"no observation from arena {arena} for {timeout:.1f} s")
                self._cv.wait(left)
            obs = self._pending[arena]
            self._pending[arena] = []
        return merge_observations(obs)

    def take_all(self, arenas, timeout: float = 2.0) -> dict[int, dict]:
        """Block until every arena has a new observation, then drain all of them at the same instant.

        Taking arenas one by one can leave an early arena one tick behind for good: if a later
        arena's observation is delayed past the next tick, the early arena's fresh tick arrives
        while we wait and is only read next step, so every action for it lands a tick late.
        Draining everything after the last arrival keeps all arenas on their newest tick."""
        arenas = list(arenas)
        deadline = time.time() + timeout
        # Bots tick in a burst a few ms wide once per period. If the arena we waited on ticks first in
        # its burst, the others still hold last period's observation; anything that arrived well before
        # the newest one is from the previous tick, so wait (briefly) for its fresh one too.
        period = 0.05 / (self.bridge_speed or 1.0)
        stale_gap, settle_cap = 0.4 * period, 0.6 * period
        with self._cv:
            while True:
                missing = [a for a in arenas if not self._pending[a]]
                if not missing:
                    break
                if self._closed:
                    raise ConnectionError("bridge connection closed")
                left = deadline - time.time()
                if left <= 0:
                    raise TimeoutError(f"no observation from arena(s) {missing} for {timeout:.1f} s")
                self._cv.wait(left)
            settle_until = time.monotonic() + settle_cap
            while True:
                newest = max(self._pending[a][-1]["_rx"] for a in arenas)
                stale = [a for a in arenas if self._pending[a][-1]["_rx"] < newest - stale_gap]
                left = settle_until - time.monotonic()
                if not stale or left <= 0 or self._closed:
                    break
                self._cv.wait(left)
            got = {a: self._pending[a] for a in arenas}
            for a in arenas:
                self._pending[a] = []
        return {a: merge_observations(obs) for a, obs in got.items()}

    def wait_spawned(self, arenas: int, timeout: float = 120.0) -> None:
        deadline = time.time() + timeout
        with self._cv:
            while len([a for a in range(arenas) if a in self.spawned]) < arenas:
                left = deadline - time.time()
                if left <= 0:
                    raise TimeoutError(f"only arenas {sorted(self.spawned)} spawned")
                self._cv.wait(left)

    def close(self) -> None:
        self._closed = True
        try:
            self.sock.close()
        except OSError:
            pass

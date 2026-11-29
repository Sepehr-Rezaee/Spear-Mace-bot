"""Minimal Source RCON client for the Paper server (no dependencies)."""
from __future__ import annotations

import socket
import struct
import threading

LOGIN, COMMAND, RESPONSE = 3, 2, 0


class RconError(RuntimeError):
    pass


class Rcon:
    def __init__(self, host: str = "127.0.0.1", port: int = 25575, password: str = "spearmace", timeout: float = 5.0):
        self.host, self.port, self.password, self.timeout = host, port, password, timeout
        self.sock: socket.socket | None = None
        self._id = 0
        self._lock = threading.Lock()

    def connect(self) -> "Rcon":
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        rid, _ = self._request(LOGIN, self.password)
        if rid == -1:
            raise RconError("RCON authentication failed (check rcon.password in server.properties)")
        return self

    def close(self) -> None:
        if self.sock:
            self.sock.close()
            self.sock = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()

    def _recv_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RconError("RCON connection closed")
            buf += chunk
        return buf

    def _request(self, kind: int, body: str) -> tuple[int, str]:
        self._id += 1
        data = struct.pack("<ii", self._id, kind) + body.encode("utf-8") + b"\x00\x00"
        self.sock.sendall(struct.pack("<i", len(data)) + data)
        (length,) = struct.unpack("<i", self._recv_exact(4))
        payload = self._recv_exact(length)
        rid, _ = struct.unpack("<ii", payload[:8])
        return rid, payload[8:-2].decode("utf-8", errors="replace")

    def command(self, cmd: str) -> str:
        with self._lock:
            if self.sock is None:
                self.connect()
            _, text = self._request(COMMAND, cmd.lstrip("/"))
            return text


ERROR_MARKERS = ("Unknown", "Incorrect", "Invalid", "Expected", "Could not", "No entity was found",
                 "Can't", "cannot", "Malformed", "Unparseable", "<--[HERE]")


def looks_like_error(response: str) -> bool:
    return any(m in response for m in ERROR_MARKERS)

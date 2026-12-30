"""The server's side of a WebSocket (RFC 6455) over an accepted HTTP connection. Standard library only."""
from __future__ import annotations

import base64
import hashlib
import struct
import threading

GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
TEXT, BINARY, CLOSE, PING, PONG = 1, 2, 8, 9, 10
MOST = 32 << 20   # a message


class Closed(Exception):
    """The other side is gone, or sent what is no WebSocket message."""


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1(key.strip().encode() + GUID).digest()).decode()


def masked(data: bytes, mask: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return data
    pad = (mask * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "little") ^ int.from_bytes(pad, "little")).to_bytes(n, "little")


class WebSocket:
    def __init__(self, reader, writer):
        self.reader, self.writer, self.lock = reader, writer, threading.Lock()

    def _read(self, n: int) -> bytes:
        try:
            data = self.reader.read(n)
        except (OSError, ValueError) as e:
            raise Closed(str(e)) from None
        if len(data) != n:
            raise Closed("the connection ended")
        return data

    def send(self, data: str | bytes, kind: int | None = None) -> None:
        body = data.encode() if isinstance(data, str) else bytes(data)
        kind = kind or (TEXT if isinstance(data, str) else BINARY)
        n = len(body)
        head = bytes([0x80 | kind]) + (bytes([n]) if n < 126 else b"\x7e" + struct.pack(">H", n) if n < 65536 else b"\x7f" + struct.pack(">Q", n))
        with self.lock:
            try:
                self.writer.write(head + body)
                self.writer.flush()
            except (OSError, ValueError) as e:
                raise Closed(str(e)) from None

    def receive(self) -> str | bytes:
        """The next whole message: str for text, bytes for binary. Closed when there is none."""
        kind, parts, size = 0, [], 0
        while True:
            first, second = self._read(2)
            op, n = first & 15, second & 127
            if not second & 128 or first & 0x70:
                raise Closed("a client's frames are masked and use no extension")
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            size += n
            if size > MOST or (op >= 8 and n > 125):
                raise Closed("the message is too long")
            mask = self._read(4)
            data = masked(self._read(n), mask)
            if op == CLOSE:
                try:
                    self.send(data[:2], CLOSE)
                except Closed:
                    pass
                raise Closed("closed")
            if op == PING:
                size -= n
                self.send(data, PONG)
                continue
            if op == PONG:
                size -= n
                continue
            if (op == 0) != bool(kind) or op not in (0, TEXT, BINARY):
                raise Closed("frames out of order")
            kind = kind or op
            parts.append(data)
            if first & 0x80:
                body = b"".join(parts)
                if kind == BINARY:
                    return body
                try:
                    return body.decode()
                except UnicodeDecodeError:
                    raise Closed("text that is not UTF-8") from None

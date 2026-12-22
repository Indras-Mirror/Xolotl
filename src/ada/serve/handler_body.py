"""Reading a request's body (plain and chunked, with the size and time limits) and watching its client."""
from __future__ import annotations

import io
import re
import select
import selectors
import socket
import threading
import time

from serve.engine.process import WakeEvent


def _client_gone(sock) -> bool:
    if sock.recv(1, socket.MSG_PEEK) == b"":
        return True
    # A peek keeps returning the same trailing byte even after FIN. Look behind it
    # without consuming a pipelined request or changing the socket's blocking mode.
    if hasattr(select, "POLLRDHUP"):
        probe = select.poll()
        probe.register(sock, select.POLLRDHUP)
        return any(mask & (select.POLLRDHUP | select.POLLHUP | select.POLLERR) for _, mask in probe.poll(0))
    return False


class BadBody(Exception):
    """A request body that cannot be read (malformed or oversized): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _size_text(n: int) -> str:
    return f"{n >> 20} MiB" if n >= 1 << 20 else f"{n >> 10} KiB"


def _checked_max_tokens(req: dict, *keys: str) -> int:
    """Validate max_completion_tokens / max_tokens (int, not bool; None/0/-1 = rest of context)."""
    picked = 0
    for key in keys:
        v = req.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{key}: expected an integer, not {v!r}")
        if v < -1:
            raise ValueError(f"{key}: expected an integer >= -1, not {v!r}")
        if not picked and v:
            picked = v
    return picked


def _clean_log_token(text: str, limit: int = 64) -> str:
    """Strip ASCII control characters and bound length before printing an untrusted identifier."""
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()
    return clean[:limit] + ("..." if len(clean) > limit else "")


_UNREAD_BACKOFF_S = 0.5                             # wait before re-peeking a socket that still holds unread bytes
# The whole time a request line and its headers have to arrive in, from the connection's start. They come before any
# authentication and a client has no reason to send them slowly; the per-read deadline (handler.HTTP_BODY_S) alone
# lets one that sends a byte per read hold its thread for as long as it likes.
HTTP_HEAD_S = 30.0


class _Deadline(io.RawIOBase):
    """The read side of a connection, with an optional time (`deadline`, monotonic) after which a read is a timeout.
    A read waits for the shorter of the connection's own timeout and what is left of it."""

    def __init__(self, raw, sock, deadline: float | None):
        self.raw, self.sock, self.deadline = raw, sock, deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        if self.deadline is None:
            return self.raw.readinto(buffer)
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the read deadline passed")
        timeout = self.sock.gettimeout()
        self.sock.settimeout(left if timeout is None else min(timeout, left))
        try:
            return self.raw.readinto(buffer)
        finally:
            self.sock.settimeout(timeout)

    def close(self) -> None:
        try:
            self.raw.close()
        finally:
            super().close()


def body_reading(shared):
    """The mixin over make_handler's shared."""
    class BodyReading:
        """The Handler methods that read the request body and notice the client leaving."""

        def _chunked(self) -> bool:
            """The body is sent as Transfer-Encoding: chunked (it wins over a Content-Length, RFC 9112)."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def setup(self):
            """The request's reads carry the head's deadline until its headers are in (parse_request)."""
            super().setup()
            self.rfile = io.BufferedReader(_Deadline(self.rfile.detach(), self.connection, time.monotonic() + HTTP_HEAD_S))

        def parse_request(self):
            try:
                return super().parse_request()
            finally:
                self.rfile.raw.deadline = None

        def _read(self, n: int) -> bytes:
            """rfile.read with the stalled client named: the handler's timeout (HTTP_BODY_S) turns a connection that
            stopped arriving into a 408 and gives the thread back, instead of holding it for the life of the server."""
            try:
                return self.rfile.read(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _readline(self, n: int) -> bytes:
            """rfile.readline under the same deadline."""
            try:
                return self.rfile.readline(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _read_chunked(self, limit: int, keep: bool = True) -> bytes:
            """Decode a chunked body: at most `limit` bytes (413 beyond it; the size is checked before a chunk is
            read, so a huge announced chunk is never allocated), 400 for a malformed one. keep=False drops it."""
            parts, total = [], 0
            while True:
                line = self._readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for i in range(65):                      # at most 64 trailer fields and the terminator
                        trailer = self._readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if i == 64 or len(trailer) > 8192 or not trailer.endswith(b"\r\n"):
                            break
                    raise BadBody(400, "incomplete or oversized chunk trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
                left = size
                while left > 0:
                    piece = self._read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self._read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self, limit: int | None = None) -> bytes:
            """The request body, chunked or by Content-Length, at most `limit` (default shared.max_payload) bytes."""
            self._body_read = True                     # from here the body is not read again: a drain after this
                                                       # point has nothing left to read
            limit = shared.max_payload if limit is None else min(limit, shared.max_payload)
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True
                raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
            body = self._read(length)
            if len(body) != length:
                raise BadBody(400, "the request body ended before Content-Length bytes arrived")
            return body

        def _is_json_content_type(self) -> bool:
            return (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() == "application/json"

        def _client_cancel(self) -> threading.Event:
            """The event set when this request's client hangs up, watched from the first call."""
            if self.cancel is None:
                self.cancel = WakeEvent()
                self._watch_client(self.cancel)
            return self.cancel

        def _watch_client(self, cancel: threading.Event) -> None:
            """Cancel the request when its client hangs up: a readable socket with nothing to read is EOF (the
            request is fully read, so data is not a hang-up). Uses a selector and socketpair to wake on done/cancel
            without polling, and backs off while unread bytes remain in the receive buffer."""
            done = self.watch_done = WakeEvent()
            sock = self.connection

            def watch():
                if done.is_set() or cancel.is_set():
                    return
                sel = wake_r = wake_w = None
                detach_done = detach_cancel = None
                wake_ready = False
                try:
                    wake_r, wake_w = socket.socketpair()
                    sel = selectors.DefaultSelector()
                    sel.register(wake_r, selectors.EVENT_READ)
                    wake_ready = True
                    sel.register(sock, selectors.EVENT_READ)
                    def wake():
                        try:
                            wake_w.send(b"\x00")
                        except OSError:
                            pass
                    done.add_callback(wake)
                    detach_done = lambda: done.remove_callback(wake)
                    if hasattr(cancel, "add_callback"):
                        cancel.add_callback(wake)
                        detach_cancel = lambda: cancel.remove_callback(wake)
                    while not done.is_set() and not cancel.is_set():
                        events = sel.select()
                        if any(key.fileobj is wake_r for key, _ in events):
                            return
                        if any(key.fileobj is sock for key, _ in events):
                            try:
                                gone = _client_gone(sock)
                            except BlockingIOError:
                                continue
                            if gone:
                                if not done.is_set():
                                    cancel.set()
                                return
                            # Unread bytes sit in the receive buffer (trailing data or pipelined request):
                            # keep watching wake_r while backing off so level-triggered readiness cannot busy-spin.
                            sel.unregister(sock)
                            if sel.select(timeout=_UNREAD_BACKOFF_S):
                                return
                            if done.is_set() or cancel.is_set():
                                return
                            sel.register(sock, selectors.EVENT_READ)
                    return
                except (ConnectionError, TimeoutError):
                    if not done.is_set():
                        cancel.set()
                    return
                except (OSError, ValueError, TypeError):
                    if wake_ready:
                        return
                finally:
                    if detach_done is not None:
                        detach_done()
                    if detach_cancel is not None:
                        detach_cancel()
                    if sel is not None:
                        try:
                            sel.close()
                        except OSError:
                            pass
                    for s in (wake_r, wake_w):
                        if s is not None:
                            try:
                                s.close()
                            except OSError:
                                pass
                # Fallback if socketpair/selector is unavailable
                while not cancel.is_set() and not done.wait(_UNREAD_BACKOFF_S):
                    try:
                        with selectors.DefaultSelector() as probe:
                            probe.register(sock, selectors.EVENT_READ)
                            readable = bool(probe.select(timeout=0))
                        gone = readable and _client_gone(sock)
                    except BlockingIOError:
                        gone = False
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError, TypeError):
                        return
                    if gone:
                        if not done.is_set():
                            cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="client-watch").start()

    return BodyReading

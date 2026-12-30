"""/v1/live, the WebSocket of a live conversation with the loaded model (serve/omni/talk.py), and /live, a page that uses it."""
from __future__ import annotations

import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

from serve import ROOT
from serve.engine.errors import EngineDied, EngineStuck, GpuBusy
from serve.engine.flags import flag_value
from serve.omni.talk import Talk
from serve.omni.websocket import PING, Closed, WebSocket, accept_key
from serve.security import key_matches, origin_allowed

PAGE = {"": ("page.html", "text/html; charset=utf-8"), "/page.js": ("page.js", "text/javascript"), "/sound.js": ("sound.js", "text/javascript"),
        "/page.css": ("page.css", "text/css")}


def live_routes(router, shared):
    """The mixin over make_handler's router and shared."""
    class LiveRoutes:
        def _live_page(self, name: str) -> None:
            if name not in PAGE:
                return self._json(404, {"error": {"message": "not found"}})
            file, kind = PAGE[name]
            body = (ROOT / "serve" / "omni" / file).read_bytes()
            if not name:
                return self._html(body)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _live(self) -> None:
            """The handshake (a browser cannot put the API key in a header here, so ?key= counts too), then the conversation."""
            query = parse_qs(urlsplit(self.path).query)
            given = query.get("key", [""])[0]
            if shared.api_key and not (given and key_matches(given, shared.api_key)) and not self._authorized():
                return
            origin = self.headers.get("Origin")
            if origin and not shared.api_key and not self._split_page(origin) and not origin_allowed(
                    origin, self.headers.get("Host"), shared.host_names, [*shared.trusted_origins, *shared.cors_origins]):
                return self._json(403, {"error": {"type": "forbidden", "message": f"web pages of {origin} may not use this server without an API key"}})
            key = self.headers.get("Sec-WebSocket-Key")
            if (self.headers.get("Upgrade") or "").lower() != "websocket" or not key:
                return self._json(426, {"error": {"message": "/v1/live is a WebSocket"}}, {"Upgrade": "websocket"})
            name = query.get("model", [None])[0]
            svc = router.shown() if name is None else router.service_for(name)
            if svc is None:
                return self._json(404, {"error": {"message": "model not found"}})
            voice = flag_value((getattr(svc.engine, "spawn", None) or (None, []))[1], "--live-voice")
            if not voice:
                return self._json(501, {"error": {"type": "unsupported", "message": f"{svc.model} was started without --live (MiniCPM-o 5.5 has it)"}})
            if not svc.live_place.acquire(blocking=False):
                return self._json(409, {"error": {"type": "busy", "message": "someone else is talking to it"}})
            try:
                svc.load()
                self._talk(svc, voice, key)
            except (EngineDied, EngineStuck, GpuBusy) as e:
                if not self.close_connection:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            finally:
                svc.last_request_at = time.time()
                svc.live_place.release()

        def _talk(self, svc, voice: str, key: str) -> None:
            self.close_connection = True                    # from here on there is no HTTP answer any more
            self.protocol_version = "HTTP/1.1"
            self.send_response(101)
            for k, v in (("Upgrade", "websocket"), ("Connection", "Upgrade"), ("Sec-WebSocket-Accept", accept_key(key))):
                self.send_header(k, v)
            self.end_headers()
            ws, talk = WebSocket(self.rfile, self.wfile), Talk(svc.engine, voice)

            def out():
                try:
                    talk.run_out(ws.send, lambda: ws.send(b"", PING))
                    ws.send(b"\x03\xe8", 8)
                except (Closed, EngineDied):
                    pass

            print("[server] live: a conversation starts", flush=True)
            writer = threading.Thread(target=out, daemon=True)
            try:
                ws.send(json.dumps(talk.state()))
                writer.start()
                while writer.is_alive():
                    message = ws.receive()                  # (a client that is still there answers the pings within the socket's timeout)
                    try:
                        talk.take(message)
                    except (ValueError, TypeError, OverflowError) as e:
                        ws.send(json.dumps({"event": "error", "text": str(e)}))
            except (Closed, EngineDied):
                pass
            finally:
                talk.leave()
                print("[server] live: the conversation ended", flush=True)

    return LiveRoutes

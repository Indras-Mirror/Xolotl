"""Speed up HTTPServer.shutdown() in tests by lowering BaseServer.serve_forever's default poll_interval."""
import socketserver

_orig_serve_forever = socketserver.BaseServer.serve_forever


def _fast_serve_forever(self, poll_interval=0.01):
    return _orig_serve_forever(self, poll_interval=poll_interval)


socketserver.BaseServer.serve_forever = _fast_serve_forever

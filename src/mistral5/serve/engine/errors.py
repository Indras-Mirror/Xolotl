"""Errors raised for a request by the engine process and the server."""
from __future__ import annotations

# The ERR codes the engine gives a machine-readable form: `ERR <code> key=N ...: <message>`
ERR_CODES = ("context_overflow", "context_no_room", "context_kv_room")

# The engine's exit code for a start it refused for its settings (what was asked does not fit): the same flags are refused
# again, so the start is not retried (include/xolotl/core/start_refusal.hpp kExitSettingsRefused)
SETTINGS_REFUSED_EXIT = 78


def split_err(text: str) -> tuple[str | None, dict[str, int], str]:
    """(code, fields, message) of an ERR text (the line without `ERR `): the code and integer fields of a coded error,
    else (None, {}, text)."""
    head, sep, message = text.partition(": ")
    words = head.split()
    if sep and len(words) > 1 and words[0] in ERR_CODES:
        fields = {}
        for w in words[1:]:
            k, _, v = w.partition("=")
            if not v.lstrip("-").isdigit():
                return None, {}, text
            fields[k] = int(v)
        return words[0], fields, message
    return None, {}, text


class EngineDied(RuntimeError):
    """The engine process ended mid-request."""


class EngineStartError(EngineDied):
    """The engine ended before READY; the message is its error lines, else its last log line. `shown`: the server
    printed it."""

    def __init__(self, message: str, log: str | None = None):
        super().__init__(message)
        self.log, self.shown = log, False


class EngineStarting(RuntimeError):
    """The engine has not said READY yet, so there is no context size to plan with (a 503)."""


class ServerStarting(EngineStarting):
    """The server is up but still checking its models, so what the request needs is not there yet (a 503 with
    Retry-After)."""


class ModelUnavailable(RuntimeError):
    """The model's start-up checks failed, so the server never registered it; the message says why (a 503)."""


class ModelBusy(RuntimeError):
    """A model control was refused because requests are active or queued."""


class EngineSilent(EngineDied):
    """The engine was silent too long (or ignored a STOP) and the server ended it; the next request restarts it."""


class KvRoomRefused(ValueError):
    """A prompt the KV pool cannot back while nothing running could give room back (`ERR context_kv_room`): a 400,
    worded as a prompt over the context, and counted apart from other refusals (xolotl_kv_refused_total)."""


class EngineError(ValueError):
    """The engine failed a request for a reason of its own (a CUDA error, a timed-out device wait): a 500, not the
    request's fault. A ValueError, so every path that ends a request on the engine's ERR line still does."""


class ClientGone(Exception):
    """The client left while its request waited for its model's turn."""


class EngineStuck(RuntimeError):
    """The engine survived QUIT, terminate and kill."""


class WakeBlocked(RuntimeError):
    """A sleeping engine cannot wake yet: the VRAM its state needs is not free. The engine is untouched and stays asleep."""


class GpuBusy(RuntimeError):
    """The model is unloaded and free VRAM is below min_free_vram_mib, so the engine is not started."""


class ServerPaused(RuntimeError):
    """The server is paused (POST /pause), so this request is refused until POST /wake (a 503 with Retry-After)."""


class QueueFull(RuntimeError):
    """The router's queue holds `max-queue` waiting requests already, so this one is refused (a 429 with Retry-After)."""


class QueueTimeout(RuntimeError):
    """The request waited `queue-timeout` for its model's turn and is answered instead (a 503 with Retry-After)."""

"""A value built on first use, once, by whichever thread asks first."""
from __future__ import annotations

import threading


class Lazy:
    def __init__(self, make):
        self._make, self._lock, self._done, self._value = make, threading.Lock(), False, None

    def get(self):
        if not self._done:
            with self._lock:
                if not self._done:
                    self._value = self._make()
                    self._done = True
                    self._make = None
        return self._value

    @property
    def built(self) -> bool:
        return self._done

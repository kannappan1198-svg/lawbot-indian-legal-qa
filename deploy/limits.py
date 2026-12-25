"""Simple abuse guards: message length, per-visitor rate, app-wide daily AI quota."""
import threading
import time
from datetime import date

MAX_CHARS, PER_MINUTE, PER_DAY = 500, 5, 200


def allow_visitor(stamps, now=None):
    """Sliding 60 s window. `stamps` is a list kept in the visitor's session."""
    now = time.time() if now is None else now
    stamps[:] = [t for t in stamps if now - t < 60]
    if len(stamps) >= PER_MINUTE:
        return False
    stamps.append(now)
    return True


class DailyQuota:
    def __init__(self, limit=PER_DAY):
        self.limit, self.day, self.used = limit, date.today(), 0
        self.lock = threading.Lock()

    def left(self):
        return self.limit if self.day != date.today() else self.limit - self.used

    def take(self):
        with self.lock:
            if self.day != date.today():
                self.day, self.used = date.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True

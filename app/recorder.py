"""JSONL event/telemetry recorder. Named recorder.py to avoid shadowing the stdlib logging module."""
import dataclasses
import json
import os
import threading
import time

import numpy as np


def _clean(o):
    if dataclasses.is_dataclass(o):
        return {k: _clean(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


class Recorder:
    def __init__(self, path=None, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._f = None
        self.events = []  # kept in memory only when no file path (tests / sim)
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            self._f = open(path, "a", encoding="utf-8")

    def log(self, kind, **data):
        rec = {"t": self.clock(), "kind": kind, **_clean(data)}
        with self._lock:
            if self._f:
                self._f.write(json.dumps(rec) + "\n")
                if kind in ("transition", "fault", "command_ack"):
                    self._f.flush()
            else:
                self.events.append(rec)

    def close(self):
        with self._lock:
            if self._f:
                self._f.close()
                self._f = None

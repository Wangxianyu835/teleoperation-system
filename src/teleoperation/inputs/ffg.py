"""Independent serial readers and a nonblocking per-side FFG snapshot."""

from collections import deque
from threading import Event, Lock, Thread
import time

from ffg_capture.config import DeviceConfig
from ffg_capture.device import FFGConnectionError, FFGSource


class LiveFFG:
    def __init__(self, ports, logger, *, record=False, baudrate=None):
        if (not set(ports) <= {"left", "right"} or any(not port or port.lower() == "auto" for port in ports.values())
                or len({port.casefold() for port in ports.values()}) != len(ports)):
            raise ValueError("Each FFG side requires an explicit, distinct serial port")
        self.ports = dict(ports)
        self.logger = logger
        serial_options = {} if baudrate is None else {"baudrates": (baudrate,)}
        self.sources = {side: FFGSource(DeviceConfig(side=side, port=port, **serial_options), logger)
                        for side, port in ports.items()}
        self._stop = Event()
        self._lock = Lock()
        self._latest = {}
        self._threads = []
        self._pending = deque(maxlen=4096) if record else None
        self._dropped = 0

    def start(self):
        for side, source in self.sources.items():
            thread = Thread(target=self._read, args=(side, source), name=f"FFG-{side}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def _read(self, side, source):
        while not self._stop.is_set():
            try:
                source.start()
                latest_at = time.monotonic()
                while not self._stop.is_set() and source.is_running:
                    sample = source.read(timeout_s=0.05)
                    if sample is None:
                        if time.monotonic() - latest_at > 1.0:
                            self.logger.warning("%s FFG stopped delivering frames, reconnecting", side)
                            break
                        continue
                    latest_at = time.monotonic()
                    if sample.side != side:
                        raise ValueError(f"Port {self.ports[side]} supplied {sample.side} FFG for {side}")
                    with self._lock:
                        self._latest[side] = sample
                        if self._pending is not None:
                            self._dropped += int(len(self._pending) == self._pending.maxlen)
                            self._pending.append(sample)
            except FFGConnectionError as error:
                self.logger.warning("%s FFG: %s", side, error)
            except Exception:
                self.logger.exception("%s FFG reader stopped", side)
                return
            finally:
                with self._lock:
                    self._latest.pop(side, None)
                source.stop()
            self._stop.wait(1)

    def latest(self):
        with self._lock:
            return dict(self._latest)

    def drain_recording(self):
        with self._lock:
            if self._pending is None:
                return ()
            if self._dropped:
                raise RuntimeError(f"FFG recording queue lost {self._dropped} samples")
            samples = tuple(self._pending)
            self._pending.clear()
            return samples

    def close(self):
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=5)
        if any(thread.is_alive() for thread in self._threads):
            raise RuntimeError("FFG serial worker did not close within its shutdown deadline")

"""Read Linker TA encoder angles through a CAN adapter or a recorded poll stream."""

from collections import Counter
from dataclasses import dataclass
import json
import logging
import math
from threading import Event, Lock, Thread
import time

from .linker_ta import TA_NAMES


SIDE_BLOCKS = {"left": (0x65, 0x66), "right": (0x67, 0x68)}
BLOCK_LENGTHS = {0x65: (8,), 0x66: (6, 7, 8), 0x67: (8,), 0x68: (6, 7, 8)}
MAX_FRAMES_PER_POLL = 32


@dataclass(frozen=True)
class ArmSample:
    host_time_ns: int
    sequence: int
    positions_rad: dict[str, float]
    fault_mask: int | None


def decode_poll(frames, sequence):
    """Assemble each side independently from one bounded query window."""
    blocks = {}
    for frame in frames:
        can_id, stamp, data = frame
        if can_id not in BLOCK_LENGTHS:
            continue
        if can_id in blocks or len(data) not in BLOCK_LENGTHS[can_id]:
            blocks[can_id] = None
        else:
            blocks[can_id] = (stamp, data)

    samples = {}
    for side, (first, last) in SIDE_BLOCKS.items():
        start, end = blocks.get(first), blocks.get(last)
        if start is None or end is None:
            continue
        payload = start[1] + end[1][:6]
        angles = [
            math.radians(((int.from_bytes(payload[i:i + 2], "big", signed=True) + 1800) % 3600 - 1800) / 10)
            for i in range(0, 14, 2)
        ]
        samples[side] = ArmSample(
            min(start[0], end[0]), sequence, dict(zip(TA_NAMES[side], angles)),
            end[1][6] & 0x7F if len(end[1]) >= 7 else None,
        )
    return samples


class LinkerTACANSource:
    """Own one adapter. The simulation reads the latest result without waiting for CAN."""

    def __init__(self, open_bus, query, *, rate_hz, timeout_ms, recording=None,
                 transport_error=OSError, clock=time.monotonic_ns, retain_complete_ms=None):
        self.open_bus, self.query = open_bus, query
        self.period_ns = round(1e9 / rate_hz)
        self.timeout_ns = round(timeout_ms * 1e6)
        self.retain_complete_ns = (
            None if retain_complete_ms is None else round(retain_complete_ms * 1e6))
        self.recording, self.transport_error, self.clock = recording, transport_error, clock
        self.stop, self.lock = Event(), Lock()
        self.samples, self.counts = {}, Counter()
        self.sequence = 0
        self.error = None
        self.worker = Thread(target=self._run, name="Linker TA CAN", daemon=True)

    @classmethod
    def from_adapter(cls, interface, channel, **kwargs):
        try:
            import can
        except ImportError as error:
            raise RuntimeError("Install teleoperation-system-retargeting[lta-can] for live LTA CAN") from error
        if channel.isdecimal():
            channel = int(channel)
        return cls(
            lambda: can.Bus(interface=interface, channel=channel, bitrate=1_000_000,
                            can_filters=[{"can_id": n, "can_mask": 0x7ff, "extended": False}
                                         for n in BLOCK_LENGTHS]),
            can.Message(arbitration_id=0x04, is_extended_id=False),
            transport_error=(can.CanError, OSError), **kwargs,
        )

    def start(self):
        self.worker.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                bus = self.open_bus()
                try:
                    while not self.stop.is_set():
                        started = self.clock()
                        self._poll(bus)
                        self.stop.wait(max(0, started + self.period_ns - self.clock()) / 1e9)
                finally:
                    bus.shutdown()
            except self.transport_error as error:
                logging.getLogger(__name__).warning("LTA CAN connection: %s", error)
                with self.lock:
                    self.samples = {}
                    self.counts["transport_errors"] += 1
                self.stop.wait(0.5)
            except Exception as error:
                with self.lock:
                    self.samples, self.error = {}, error
                return

    def _poll(self, bus):
        # Drain responses that arrived between requests before sending a new query.
        for _ in range(MAX_FRAMES_PER_POLL):
            if bus.recv(0) is None:
                break
        else:
            with self.lock:
                self.samples = {}
                self.counts["receive_backlog"] += 1
            return
        request_ns = self.clock()
        bus.send(self.query, timeout=self.timeout_ns / 1e9)
        deadline = request_ns + self.timeout_ns
        frames = []
        ids = set()
        for _ in range(MAX_FRAMES_PER_POLL):
            remaining = deadline - self.clock()
            if self.stop.is_set() or remaining <= 0:
                break
            msg = bus.recv(remaining / 1e9)
            received = self.clock()
            if msg is None or received > deadline:
                break
            if (msg.arbitration_id not in BLOCK_LENGTHS or msg.is_extended_id or msg.is_remote_frame
                    or msg.is_error_frame or msg.is_fd):
                continue
            frames.append((msg.arbitration_id, received, bytes(msg.data)))
            ids.add(msg.arbitration_id)
            if len(ids) == len(BLOCK_LENGTHS):
                break
        self.sequence += 1
        samples = decode_poll(frames, self.sequence)
        if self.recording is not None:
            try:
                self.recording.write(json.dumps({
                    "request_ns": request_ns, "finished_ns": self.clock(),
                    "frames": [[can_id, stamp, data.hex()] for can_id, stamp, data in frames],
                    "positions_rad": {side: sample.positions_rad for side, sample in samples.items()},
                }) + "\n")
            except OSError as error:
                raise RuntimeError("Could not write the LTA CAN recording") from error
        with self.lock:
            if self.retain_complete_ns is None:
                self.samples = samples
            else:
                self.samples.update(samples)
            self.counts["polls"] += 1
            for side in TA_NAMES:
                self.counts[f"{side}_complete" if side in samples else f"{side}_incomplete"] += 1

    def latest(self, now_ns):
        with self.lock:
            if self.error is not None:
                raise RuntimeError("LTA CAN reader stopped") from self.error
            if self.retain_complete_ns is None:
                return dict(self.samples)
            # A partial poll can arrive between two control ticks. Keep the
            # last full pair within its original deadline, including any fault.
            return {side: sample for side, sample in self.samples.items()
                    if 0 <= now_ns - sample.host_time_ns <= self.retain_complete_ns}

    def summary(self):
        with self.lock:
            return dict(self.counts)

    def close(self):
        self.stop.set()
        if self.worker.ident is not None:
            self.worker.join(timeout=5)
        if self.worker.is_alive():
            raise RuntimeError("LTA CAN reader did not stop")


class LinkerTACANReplay:
    """Play recorded CAN polls on the host clock using the original spacing."""

    def __init__(self, recording):
        self.polls = iter(recording)
        self.origin_ns = self.first_ns = self.previous_ns = None
        self.sequence = 0
        self.samples = {}
        self.pending = self._next_poll()
        if self.pending is None:
            raise ValueError("LTA CAN recording is empty")

    def _next_poll(self):
        line = next(self.polls, None)
        if line is None:
            return None
        poll = json.loads(line)
        start, end = poll["request_ns"], poll["finished_ns"]
        if end < start or (self.previous_ns is not None and start < self.previous_ns):
            raise ValueError("LTA CAN recording has unordered poll timestamps")
        frames = [(can_id, stamp, bytes.fromhex(data)) for can_id, stamp, data in poll["frames"]]
        if any(not start <= stamp <= end for _, stamp, _ in frames):
            raise ValueError("LTA CAN frame timestamp is outside its poll")
        self.previous_ns = end
        if self.first_ns is None:
            self.first_ns = start
        return end - self.first_ns, frames

    def latest(self, now_ns):
        if self.origin_ns is None:
            self.origin_ns = now_ns
        while self.pending is not None and self.origin_ns + self.pending[0] <= now_ns:
            _, frames = self.pending
            self.sequence += 1
            self.samples = decode_poll(
                [(can_id, stamp - self.first_ns + self.origin_ns, data) for can_id, stamp, data in frames],
                self.sequence,
            )
            self.pending = self._next_poll()
        return dict(self.samples)

    def summary(self):
        return {"polls_replayed": self.sequence}

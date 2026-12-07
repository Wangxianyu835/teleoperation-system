"""Read-only subscription to the Linker TA v2.0.1 ROS 2 snapshot."""

from dataclasses import dataclass
from threading import Event, Lock, Thread
import time
from types import MappingProxyType

import numpy as np


TA_NAMES = {
    side: tuple(f"joint{axis}" for axis in range(first, first + 7))
    for side, first in (("left", 61), ("right", 51))
}
ALL_TA_NAMES = frozenset(name for names in TA_NAMES.values() for name in names)
TA_DIAGNOSTIC_NAME = "linkerta/arm"


@dataclass(frozen=True)
class LinkerTASample:
    host_time_ns: int
    ros_time_ns: int
    sequence: int
    positions_rad: MappingProxyType


def decode_joint_state(message, *, ros_now_ns, received_ns, sequence, max_age_ns):
    names = tuple(message.name)
    angles = np.asarray(message.position, dtype=np.float64)
    stamp = message.header.stamp
    stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    age = ros_now_ns - stamp_ns
    if (len(names) != 14 or set(names) != ALL_TA_NAMES or angles.shape != (14,)
            or not np.isfinite(angles).all()):
        raise ValueError("Linker TA requires 14 distinct named finite positions in radians")
    if stamp_ns <= 0 or not 0 <= stamp.nanosec < 1_000_000_000 or not 0 <= age <= max_age_ns:
        raise ValueError("Linker TA ROS timestamp is absent, future, or stale")
    return LinkerTASample(received_ns - age, stamp_ns, sequence,
                          MappingProxyType(dict(zip(names, angles.tolist()))))


class LinkerTASource:
    def __init__(self, topic, diagnostics_topic, max_age_s, logger, diagnostic_name=TA_DIAGNOSTIC_NAME):
        self.topic, self.diagnostics_topic = topic, diagnostics_topic
        self.max_age_ns = int(max_age_s * 1e9)
        self.logger, self.diagnostic_name = logger, diagnostic_name
        self._sample = None
        self._stamp = 0
        self._sequence = 0
        self._healthy_at = None
        self._diagnostic_stamp = 0
        self._lock = Lock()
        self._stop = Event()
        self._thread = None

    def start(self):
        import rclpy
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState

        self.context = Context()
        rclpy.init(args=[], context=self.context)
        try:
            self.node = rclpy.create_node("teleoperation_linker_ta_input", context=self.context)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.node.create_subscription(JointState, self.topic, self._receive, qos_profile_sensor_data)
            self.node.create_subscription(DiagnosticArray, self.diagnostics_topic, self._diagnostics,
                                          qos_profile_sensor_data)
            self._thread = Thread(target=self._spin, name="Linker-TA-ROS", daemon=True)
            self._thread.start()
        except Exception:
            self.close()
            raise

    def _spin(self):
        try:
            while self.context.ok() and not self._stop.is_set():
                self.executor.spin_once(timeout_sec=0.05)
        except Exception:
            self.logger.exception("Linker TA ROS receiver stopped")
        finally:
            with self._lock:
                self._sample = None
                self._healthy_at = None

    def _receive(self, message):
        with self._lock:
            try:
                sample = decode_joint_state(
                    message, ros_now_ns=self.node.get_clock().now().nanoseconds,
                    received_ns=time.monotonic_ns(), sequence=self._sequence + 1,
                    max_age_ns=self.max_age_ns,
                )
            except (ValueError, TypeError) as error:
                self._sample = None
                self.logger.warning("%s", error)
                return
            if sample.ros_time_ns <= self._stamp:
                return
            self._sample, self._stamp, self._sequence = sample, sample.ros_time_ns, sample.sequence

    def _diagnostics(self, message):
        statuses = [status for status in message.status if status.name == self.diagnostic_name]
        if not statuses:
            return
        stamp = message.header.stamp
        stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        age = self.node.get_clock().now().nanoseconds - stamp_ns
        with self._lock:
            if stamp_ns <= self._diagnostic_stamp or not 0 <= age <= 1_000_000_000:
                return
            self._diagnostic_stamp = stamp_ns
            if len(statuses) == 1 and statuses[0].level == 0:
                self._healthy_at = time.monotonic_ns() - age
            else:
                self._healthy_at = self._sample = None

    def latest(self, now_ns):
        with self._lock:
            if self._healthy_at is None or not 0 <= now_ns - self._healthy_at <= 1_000_000_000:
                return None
            sample = self._sample
            if sample is not None and 0 <= now_ns - sample.host_time_ns <= self.max_age_ns:
                return sample
            return None

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise RuntimeError("Linker TA ROS receiver did not stop")
        if hasattr(self, "executor"):
            self.executor.shutdown(timeout_sec=0)
        if hasattr(self, "node"):
            self.node.destroy_node()
        if hasattr(self, "context"):
            self.context.try_shutdown()

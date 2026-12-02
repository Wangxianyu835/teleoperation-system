"""Turn fresh LTA samples into rate-limited native arm commands."""

from collections import Counter
from dataclasses import replace
import numpy as np


class LinkerTAArmControl:
    def __init__(self, backends, mappers, initial, *, max_age_ms):
        self.mappers = mappers
        self.initial = initial
        self.max_age_ns = round(max_age_ms * 1e6)
        self.speeds = {}
        self.stats = {}
        for model, mapper in mappers.items():
            backend = backends[model]
            bullet, client, body = backend.bullet_binding
            for side in mapper.axes:
                part = f"{side}_arm"
                names = backend.spec.parts[part].joint_names
                limits = [bullet.getJointInfo(body, backend.names[name], physicsClientId=client)[11]
                          for name in names]
                speeds = np.minimum(limits, 1.0)
                if not np.isfinite(speeds).all() or np.any(speeds <= 0):
                    raise ValueError(f"{model}/{part}: invalid URDF velocity limits")
                self.speeds[model, part] = speeds
                self.stats[model, part] = Counter()

    def updates(self, samples, previous, *, now_ns, origin_ns, dt):
        updates = {model: {} for model in self.mappers}
        for model, mapper in self.mappers.items():
            for side in mapper.axes:
                part = f"{side}_arm"
                stats = self.stats[model, part]
                sample = samples.get(side)
                if sample is None:
                    stats["missing"] += 1
                    continue
                age = now_ns - sample.host_time_ns
                if not 0 <= age <= self.max_age_ns:
                    stats["stale"] += 1
                    continue
                if sample.fault_mask:
                    stats["fault"] += 1
                    continue
                old = previous[model].parts[part]
                reference = self.initial[model].parts[part].positions
                target, saturated = mapper.map(sample, side, reference)
                step = self.speeds[model, part] * min(dt, 0.1)
                updates[model][part] = replace(
                    old, positions=old.positions + np.clip(target - old.positions, -step, step),
                    source_timestamp=(sample.host_time_ns - origin_ns) / 1e9,
                    source_timebase="lta_can_host_monotonic_seconds", observed=True, status="tracking",
                    target_sequence=sample.sequence,
                    target_expires_time=(sample.host_time_ns - origin_ns + self.max_age_ns) / 1e9,
                    source_is_new=old.target_sequence != sample.sequence,
                )
                stats["limited_axes"] += saturated
                stats["max_sample_age_ms"] = max(stats["max_sample_age_ms"], age / 1e6)
                stats["unknown_fault_status"] += int(sample.fault_mask is None)
        return updates

    def capture_actual(self, batch, actual):
        for (model, part), stats in self.stats.items():
            command = batch[model].parts[part]
            stats[command.status] += 1
            error = float(np.max(np.abs(command.positions - actual[model][part])))
            stats["max_readback_error_rad"] = max(stats["max_readback_error_rad"], error)

    def summary(self):
        return {model: {part: dict(stats) for (name, part), stats in self.stats.items() if name == model}
                for model in self.mappers}

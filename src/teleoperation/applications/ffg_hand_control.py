"""Turn nonblocking FFG snapshots into updates for the shared hand command pipeline."""

from collections import Counter
import time

from teleoperation.retargeting.hand.ffg_mapping import FFGCalibration, make_mapper


class FFGHandRetargeter:
    def __init__(self, specs, calibrations, max_age_ms, *, clock=time.monotonic_ns):
        self.specs = dict(specs)
        self.max_age_ns = int(max_age_ms * 1_000_000)
        self.clock = clock
        self.calibrations = {side: FFGCalibration(side, path) for side, path in calibrations.items()}
        self.mappers = {
            side: [make_mapper(spec, calibration) for spec in self.specs.values() if spec.side == side]
            for side, calibration in self.calibrations.items()
        }
        self.last_timestamp = dict.fromkeys(calibrations, -1)
        self.tracking = set()
        self.counts = {side: Counter() for side in calibrations}
        self.max_sample_age_ns = dict.fromkeys(calibrations, 0)

    def retarget(self, snapshot):
        """Return fresh results and explicit losses. Omit sides awaiting a new packet."""
        now = self.clock()
        results = {}
        for side, calibration in self.calibrations.items():
            sample = snapshot.get(side)
            if sample is None:
                status = "missing"
            else:
                age = now - sample.host_time_ns
                if not 0 <= age <= self.max_age_ns:
                    status = "stale"
                elif sample.host_time_ns <= self.last_timestamp[side]:
                    self.counts[side]["repeated_or_out_of_order"] += 1
                    continue
                else:
                    self.last_timestamp[side] = sample.host_time_ns
                    fractions = calibration.normalize(sample)
                    if fractions is not None:
                        self.tracking.add(side)
                        self.counts[side]["accepted"] += 1
                        self.max_sample_age_ns[side] = max(self.max_sample_age_ns[side], age)
                        for mapper in self.mappers[side]:
                            results[mapper.spec.key], _ = mapper.map_normalized(sample, fractions)
                        continue
                    status = "invalid"
            self.counts[side][status] += 1
            if side in self.tracking:
                self.tracking.remove(side)
                results.update((mapper.spec.key, None) for mapper in self.mappers[side])
        return results

    def summary(self):
        return {
            "max_age_ms": self.max_age_ns / 1_000_000,
            "sides": {side: {**counts, "max_accepted_age_ms": self.max_sample_age_ns[side] / 1_000_000}
                      for side, counts in self.counts.items()},
        }

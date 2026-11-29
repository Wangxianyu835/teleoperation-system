"""Versioned HDF5 recording for FFG and future motion streams."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .api import FFGSample
from .console import timestamp_label
from .frames import CHANNEL_NAMES, EXPECTED_FFG_CHANNELS

SCHEMA_VERSION = "linker_motion_capture_v1"


def create_session_path(
    output_dir: str | Path,
    stream_id: str,
    *,
    suffix: str = "",
) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{stream_id}_{timestamp_label()}"
    if suffix:
        stem += f"_{suffix}"
    candidate = directory / f"{stem}.h5"
    index = 1
    while candidate.exists():
        candidate = directory / f"{stem}_{index:02d}.h5"
        index += 1
    return candidate


class CaptureRecorder:
    """Append-only writer for FFG streams sharing one host monotonic clock."""

    def __init__(
        self,
        path: str | Path,
        *,
        stream_id: str,
        device_info: dict[str, Any],
        calibration: dict[str, Any] | None = None,
        session_metadata: dict[str, Any] | None = None,
        additional_streams: dict[str, tuple[dict, dict | None]] | None = None,
    ) -> None:
        additional = additional_streams or {}
        if additional and ({stream_id, *additional} != {"ffg_left", "ffg_right"} or len(additional) != 1):
            raise ValueError("A dual recording needs distinct ffg_left and ffg_right streams")

        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream_id = stream_id
        self._file = h5py.File(self.path, "x")
        self._count = 0
        self._closed = False
        self._last_flush = datetime.now(timezone.utc)
        metadata = dict(session_metadata or {})
        metadata.update(
            {
                "schema_version": SCHEMA_VERSION,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "stream_id": stream_id,
                "channel_count": EXPECTED_FFG_CHANNELS,
                "channel_names": list(CHANNEL_NAMES),
                "position_unit": "rad",
                "layout_id": "ffg_raw21_5_4_4_4_4_v1",
            }
        )
        self._file.attrs["metadata_json"] = json.dumps(
            metadata, ensure_ascii=False, allow_nan=False
        )
        self._file.attrs["schema_version"] = SCHEMA_VERSION

        self._file.attrs["clock_domain"] = "host_monotonic"
        devices = self._file.create_group("devices")
        calibrations = self._file.create_group("calibrations")
        streams = self._file.create_group("streams")
        self._counts = {}
        for key, (info, profile) in {stream_id: (device_info, calibration), **additional}.items():
            device = devices.create_group(key)
            for name, value in info.items():
                device.attrs[name] = "" if value is None else str(value)
            if profile:
                target = calibrations.create_group(key) if additional else calibrations
                target.attrs["active_calibration_json"] = json.dumps(
                    profile, ensure_ascii=False, allow_nan=False
                )
            self._create_stream(streams.create_group(key))
            self._counts[key] = 0
        primary = streams[stream_id]
        self._host_time = primary["host_time_ns"]
        self._sequence = primary["sequence"]
        events = self._file.create_group("events")
        self._event_time = events.create_dataset(
            "time_ns",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int64,
            chunks=(128,),
        )
        self._event_sequence = events.create_dataset(
            "stream_sequence",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int64,
            chunks=(128,),
        )
        self._event_label = events.create_dataset(
            "label",
            shape=(0,),
            maxshape=(None,),
            dtype=h5py.string_dtype(encoding="utf-8"),
            chunks=(128,),
        )
        self._event_metadata = events.create_dataset(
            "metadata_json",
            shape=(0,),
            maxshape=(None,),
            dtype=h5py.string_dtype(encoding="utf-8"),
            chunks=(128,),
        )
        self._event_count = 0
        self._file.flush()

    @property
    def count(self) -> int:
        return self._count

    @staticmethod
    def _create_stream(group):
        group.attrs["channel_names_json"] = json.dumps(list(CHANNEL_NAMES))
        group.attrs["position_unit"] = "rad"
        group.attrs["device_kind"] = "linker_ffg"
        group.attrs["layout_id"] = "ffg_raw21_5_4_4_4_4_v1"
        datasets = {
            "host_time_ns": ((), np.int64),
            "device_time_ns": ((), np.int64),
            "sequence": ((), np.int64),
            "positions_rad": ((EXPECTED_FFG_CHANNELS,), np.float64),
            "realforce": ((5,), np.float64),
            "realforce_valid": ((), np.bool_),
            "valid": ((), np.bool_),
            "status": ((), h5py.string_dtype(encoding="utf-8")),
        }
        for name, (shape, dtype) in datasets.items():
            group.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape),
                                 dtype=dtype, chunks=(1024, *shape))

    def append(self, sample: FFGSample) -> None:
        if self._closed:
            raise RuntimeError("Capture recorder is closed")
        key = f"ffg_{sample.side}" if len(self._counts) > 1 else self.stream_id
        if key not in self._counts or (key in {"ffg_left", "ffg_right"} and key != f"ffg_{sample.side}"):
            raise ValueError(f"No recording stream for {sample.side} FFG")
        group = self._file["streams"][key]
        index = self._counts[key]
        if index and (sample.host_time_ns <= group["host_time_ns"][index - 1]
                      or sample.sequence <= group["sequence"][index - 1]):
            raise ValueError(f"{key}: sample time and sequence must increase")
        values = {
            "host_time_ns": sample.host_time_ns,
            "device_time_ns": -1 if sample.device_time_ns is None else sample.device_time_ns,
            "sequence": sample.sequence,
            "positions_rad": sample.positions_rad,
            "realforce": np.nan if sample.force_response is None else sample.force_response,
            "realforce_valid": sample.force_response is not None,
            "valid": sample.valid,
            "status": sample.status,
        }
        for name, value in values.items():
            dataset = group[name]
            dataset.resize((index + 1, *dataset.shape[1:]))
            dataset[index] = value
        self._counts[key] = index + 1
        self._count = sum(self._counts.values())

        now = datetime.now(timezone.utc)
        if (now - self._last_flush).total_seconds() >= 0.5:
            self._file.flush()
            self._last_flush = now

    def mark_event(
        self,
        label: str,
        *,
        host_time_ns: int | None = None,
        stream_sequence: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("Capture recorder is closed")
        index = self._event_count
        for dataset in (
            self._event_time,
            self._event_sequence,
            self._event_label,
            self._event_metadata,
        ):
            dataset.resize((index + 1, *dataset.shape[1:]))
        self._event_time[index] = int(
            time.monotonic_ns() if host_time_ns is None else host_time_ns
        )
        self._event_sequence[index] = (
            self._sequence[-1]
            if stream_sequence is None and self._counts[self.stream_id]
            else int(stream_sequence or 0)
        )
        self._event_label[index] = str(label)
        self._event_metadata[index] = json.dumps(
            metadata or {}, ensure_ascii=False, allow_nan=False
        )
        self._event_count += 1
        self._file.flush()

    def close(self) -> None:
        if self._closed:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._lock_safe_file():
            # An interrupt can arrive after resizing one dataset but before the
            # complete frame is written. Keep only fully committed frames.
            for key, count in self._counts.items():
                group = self._file["streams"][key]
                for dataset in group.values():
                    dataset.resize((count, *dataset.shape[1:]))
                group.attrs["sample_count"] = count
                group.attrs["closed_at_utc"] = now
            events = self._file["events"]
            for dataset in events.values():
                dataset.resize((self._event_count,))
            events.attrs["event_count"] = self._event_count
            self._file.attrs["sample_count"] = self._count
            self._file.attrs["closed_at_utc"] = now
            self._file.flush()
            self._file.close()
        self._closed = True

    class _LockSafeFile:
        def __init__(self, handle: h5py.File) -> None:
            self.handle = handle

        def __enter__(self) -> h5py.File:
            return self.handle

        def __exit__(self, *_: object) -> None:
            return None

    def _lock_safe_file(self) -> "_LockSafeFile":
        return CaptureRecorder._LockSafeFile(self._file)

    def __enter__(self) -> "CaptureRecorder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def write_summary(path: str | Path, payload: dict[str, Any]) -> Path:
    summary_path = Path(path).with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return summary_path.resolve()

"""Restart-safe active runtime and resource accounting for formal benchmarks."""

from __future__ import annotations

import json
import os
import platform
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import psutil
import torch

from reproduce_algonauts import write_json


SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hardware() -> dict[str, object]:
    payload: dict[str, object] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        payload.update(
            {
                "gpu": properties.name,
                "gpu_total_memory_mb": properties.total_memory / 1024**2,
            }
        )
    return payload


class RuntimeRecorder:
    """Accumulate completed-stage time across interrupted process invocations."""

    def __init__(self, path: Path, **identity: object) -> None:
        self.path = path
        if path.exists():
            self.payload = json.loads(path.read_text(encoding="utf-8"))
            for key, value in identity.items():
                existing = self.payload.get("identity", {}).get(key)
                if existing is not None and existing != value:
                    raise ValueError(
                        f"Runtime identity mismatch for {key}: {existing!r} != {value!r}"
                    )
            self.payload.setdefault("identity", {}).update(identity)
        else:
            self.payload = {
                "schema_version": SCHEMA_VERSION,
                "status": "running",
                "created_utc": _utc_now(),
                "identity": identity,
                "hardware": _hardware(),
                "timing_seconds": {},
                "completed_stage_events": {},
                "peak_torch_gpu_allocated_mb": 0.0,
                "peak_torch_gpu_reserved_mb": 0.0,
                "peak_process_ram_mb": 0.0,
            }
        self._commit()

    def _commit(self) -> None:
        self.payload["updated_utc"] = _utc_now()
        self.payload["total_active_seconds"] = float(
            sum(float(value) for value in self.payload["timing_seconds"].values())
        )
        write_json(self.path, self.payload)

    def _refresh(self) -> None:
        """Merge stages written by another recorder instance in this process."""
        if self.path.exists():
            self.payload = json.loads(self.path.read_text(encoding="utf-8"))

    def mark_status(self, status: str) -> None:
        self._refresh()
        self.payload["status"] = status
        self._commit()

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        device: torch.device | None = None,
    ) -> Iterator[None]:
        self._refresh()
        use_cuda = device is not None and device.type == "cuda"
        if use_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        try:
            yield
        except BaseException:
            self.payload["last_failed_stage"] = name
            self.payload["last_failed_utc"] = _utc_now()
            self._commit()
            raise
        if use_cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        timings = self.payload["timing_seconds"]
        timings[name] = float(timings.get(name, 0.0)) + elapsed
        events = self.payload["completed_stage_events"]
        events[name] = int(events.get(name, 0)) + 1
        if use_cuda:
            self.payload["peak_torch_gpu_allocated_mb"] = max(
                float(self.payload.get("peak_torch_gpu_allocated_mb", 0.0)),
                torch.cuda.max_memory_allocated(device) / 1024**2,
            )
            self.payload["peak_torch_gpu_reserved_mb"] = max(
                float(self.payload.get("peak_torch_gpu_reserved_mb", 0.0)),
                torch.cuda.max_memory_reserved(device) / 1024**2,
            )
        memory = psutil.Process().memory_info()
        peak_bytes = getattr(memory, "peak_wset", memory.rss)
        self.payload["peak_process_ram_mb"] = max(
            float(self.payload.get("peak_process_ram_mb", 0.0)),
            peak_bytes / 1024**2,
        )
        self.payload["last_completed_stage"] = name
        self._commit()


def load_runtime(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_resource_report(
    output_dir: Path,
    cache_dir: Path,
    *,
    subject: int,
    model: str,
) -> dict[str, object]:
    model_runtime = load_runtime(output_dir / "runtime_metrics.json")
    cache_runtime_path = cache_dir / "runtime_metrics.json"
    cache_runtime = load_runtime(cache_runtime_path) if cache_runtime_path.exists() else None
    feature_timing_available = bool(
        cache_runtime is not None
        and cache_runtime.get("completed_stage_events", {}).get("feature_extraction", 0)
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "subject": subject,
        "model": model,
        "timing_scope": {
            "feature_cache": "shared CaffeNet extraction and FC selection",
            "encoding": "candidate construction, pooling, fitting, prediction, evaluation",
            "active_time": "sum of completed timed stages; excludes pauses between resumes",
        },
        "feature_cache_runtime": cache_runtime,
        "encoding_runtime": model_runtime,
        "feature_cache_timing_available": feature_timing_available,
        "feature_seconds": (
            float(cache_runtime["timing_seconds"].get("feature_extraction", 0.0))
            if feature_timing_available
            else None
        ),
        "encoding_seconds": float(model_runtime["total_active_seconds"]),
        "end_to_end_active_seconds": (
            float(model_runtime["total_active_seconds"])
            + float(cache_runtime["total_active_seconds"])
            if feature_timing_available
            else None
        ),
    }
    write_json(output_dir / "resource_report.json", report)
    return report

"""Compute telemetry for evaluation and training runs."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class ComputeMetrics:
    phase: str
    wall_clock_sec: float = 0.0
    peak_gpu_vram_gb: float = 0.0
    avg_latency_ms: float = 0.0
    throughput_tokens_per_sec: float = 0.0
    n_samples: int = 0
    total_output_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _torch():
    try:
        import torch

        return torch
    except ImportError:
        return None


def gpu_allocated_gb() -> float:
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return 0.0
    total = 0.0
    for i in range(torch.cuda.device_count()):
        total += torch.cuda.memory_allocated(i) / (1024**3)
    return float(total)


def gpu_peak_allocated_gb() -> float:
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return 0.0
    total = 0.0
    for i in range(torch.cuda.device_count()):
        total += torch.cuda.max_memory_allocated(i) / (1024**3)
    return float(total)


def reset_peak_gpu_stats() -> None:
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


class ComputeLogger:
    """Accumulate wall-clock, VRAM, latency, and token throughput."""

    def __init__(self, phase: str = "eval") -> None:
        self.phase = phase
        self._t0: float | None = None
        self._t1: float | None = None
        self.n_samples = 0
        self.total_output_tokens = 0
        self._latencies_ms: list[float] = []
        self.extra: dict[str, Any] = {}

    def start(self) -> None:
        reset_peak_gpu_stats()
        self._t0 = time.perf_counter()
        self._t1 = None

    def stop(self) -> None:
        self._t1 = time.perf_counter()

    def record_sample(self, latency_ms: float, output_tokens: int = 0) -> None:
        self.n_samples += 1
        self._latencies_ms.append(float(latency_ms))
        self.total_output_tokens += int(output_tokens)

    @contextmanager
    def sample(self) -> Iterator[dict[str, Any]]:
        """Context manager that times one sample; set `output_tokens` on the yielded dict."""
        meta: dict[str, Any] = {"output_tokens": 0}
        t0 = time.perf_counter()
        try:
            yield meta
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.record_sample(dt_ms, int(meta.get("output_tokens", 0)))

    def metrics(self) -> ComputeMetrics:
        if self._t0 is None:
            wall = 0.0
        else:
            end = self._t1 if self._t1 is not None else time.perf_counter()
            wall = max(0.0, end - self._t0)

        avg_latency = (
            sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else 0.0
        )
        throughput = self.total_output_tokens / wall if wall > 0 else 0.0

        return ComputeMetrics(
            phase=self.phase,
            wall_clock_sec=round(wall, 4),
            peak_gpu_vram_gb=round(gpu_peak_allocated_gb(), 4),
            avg_latency_ms=round(avg_latency, 4),
            throughput_tokens_per_sec=round(throughput, 4),
            n_samples=self.n_samples,
            total_output_tokens=self.total_output_tokens,
            extra=dict(self.extra),
        )

    def save(self, path: str | Path) -> ComputeMetrics:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        m = self.metrics()
        path.write_text(json.dumps(m.to_dict(), indent=2), encoding="utf-8")
        return m

    def as_markdown(self) -> str:
        m = self.metrics()
        lines = [
            f"- **phase**: `{m.phase}`",
            f"- **wall_clock_sec**: {m.wall_clock_sec}",
            f"- **peak_gpu_vram_gb**: {m.peak_gpu_vram_gb}",
            f"- **avg_latency_ms**: {m.avg_latency_ms}",
            f"- **throughput_tokens_per_sec**: {m.throughput_tokens_per_sec}",
            f"- **n_samples**: {m.n_samples}",
            f"- **total_output_tokens**: {m.total_output_tokens}",
        ]
        return "\n".join(lines)

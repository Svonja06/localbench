"""GPU sampling via nvidia-smi."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

NVIDIA_SMI_QUERY = "name,memory.used,memory.total,utilization.gpu,temperature.gpu"


@dataclass(frozen=True)
class GpuSample:
    name: str
    memory_used_mb: int
    memory_total_mb: int
    utilization_pct: int
    temperature_c: int


def parse_nvidia_smi(text: str) -> list[GpuSample]:
    samples = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != 5:
            continue
        try:
            samples.append(GpuSample(
                name=parts[0].strip(),
                memory_used_mb=int(float(parts[1].strip())),
                memory_total_mb=int(float(parts[2].strip())),
                utilization_pct=int(float(parts[3].strip())),
                temperature_c=int(float(parts[4].strip())),
            ))
        except (ValueError, TypeError):
            continue
    return samples


def query_gpus(runner=subprocess.run) -> list[GpuSample]:
    try:
        result = runner(
            ["nvidia-smi", f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return parse_nvidia_smi(result.stdout)

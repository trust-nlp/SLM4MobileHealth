"""NVML cumulative GPU energy measurement and inference efficiency helpers."""

from __future__ import annotations

import ctypes as C


def energy_values(start_mj: int, end_mj: int, n: int, seconds: float) -> dict:
    """Convert NVML cumulative millijoule readings into per-admission GPU energy metrics."""
    if not (end_mj > start_mj >= 0):
        raise ValueError("GPU energy counter did not increase")
    if n <= 0 or seconds <= 0:
        raise ValueError("n and seconds must be positive")
    joules = (end_mj - start_mj) / 1000.0
    return {
        "gpu_energy_joules": joules,
        "gpu_energy_j_per_admission": joules / n,
        "gpu_energy_wh": joules / 3600.0,
        "average_gpu_power_watts": joules / seconds,
        "energy_start_millijoules": int(start_mj),
        "energy_end_millijoules": int(end_mj),
        "energy_method": "NVML cumulative GPU energy counter",
        "cpu_energy_included": False,
    }


class GPUEnergy:
    """Read cumulative energy consumption (millijoules) for a specific CUDA GPU via NVML."""

    def __init__(self, uuid: str):
        self.lib = C.CDLL("libnvidia-ml.so.1")
        self.check(self.lib.nvmlInit_v2())
        self.handle = C.c_void_p()
        self.uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
        self.lib.nvmlDeviceGetHandleByUUID.argtypes = [C.c_char_p, C.POINTER(C.c_void_p)]
        self.check(self.lib.nvmlDeviceGetHandleByUUID(self.uuid.encode(), C.byref(self.handle)))
        self.lib.nvmlDeviceGetUUID.argtypes = [C.c_void_p, C.c_char_p, C.c_uint]
        actual = C.create_string_buffer(96)
        self.check(self.lib.nvmlDeviceGetUUID(self.handle, actual, len(actual)))
        if actual.value.decode() != self.uuid:
            raise RuntimeError("NVML device differs from the allocated CUDA GPU")
        self.lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [
            C.c_void_p,
            C.POINTER(C.c_ulonglong),
        ]

    @staticmethod
    def check(status: int) -> None:
        if status:
            raise RuntimeError(f"NVML call failed with status {status}")

    def read(self) -> int:
        value = C.c_ulonglong()
        self.check(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, C.byref(value)))
        return int(value.value)

    def close(self) -> None:
        self.check(self.lib.nvmlShutdown())

    def __enter__(self) -> GPUEnergy:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

"""In-process NVML GPU telemetry sampler and run-stability flagger (GEMINI.md & Rule 3).

Queries nvml.dll via ctypes in ~50 microseconds outside timed kernel windows so
no external subprocess perturbation is introduced. Never deletes or hides runs;
attaches explicit stability flags and reasons to every measurement record.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

# Official NVML clocksEventReasons bitmasks (nvml.h)
NVML_REASON_GPU_IDLE = 0x0000000000000001
NVML_REASON_APP_CLOCKS = 0x0000000000000002
NVML_REASON_SW_POWER_CAP = 0x0000000000000004
NVML_REASON_HW_SLOWDOWN = 0x0000000000000008
NVML_REASON_SYNC_BOOST = 0x0000000000000010
NVML_REASON_SW_THERMAL_SLOWDOWN = 0x0000000000000020
NVML_REASON_HW_THERMAL_SLOWDOWN = 0x0000000000000040
NVML_REASON_HW_POWER_BRAKE = 0x0000000000000080

SEVERE_THROTTLE_MASK = (
    NVML_REASON_HW_SLOWDOWN
    | NVML_REASON_SW_THERMAL_SLOWDOWN
    | NVML_REASON_HW_THERMAL_SLOWDOWN
    | NVML_REASON_HW_POWER_BRAKE
)


@dataclass(frozen=True)
class GpuSnapshot:
    available: bool
    temp_c: int
    sm_clock_mhz: int
    mem_clock_mhz: int
    pstate: int
    power_w: float
    clock_event_reasons: int


class NvmlSampler:
    """Lightweight in-process NVML handle wrapper."""

    def __init__(self, device_index: int = 0) -> None:
        self.available = False
        self._nvml = None
        self._handle = ctypes.c_void_p()
        try:
            lib = ctypes.WinDLL("nvml.dll")
            if lib.nvmlInit_v2() == 0:
                if lib.nvmlDeviceGetHandleByIndex_v2(device_index, ctypes.byref(self._handle)) == 0:
                    self._nvml = lib
                    self.available = True
        except Exception:
            self.available = False

    def sample(self) -> GpuSnapshot:
        if not self.available or self._nvml is None:
            return GpuSnapshot(False, -1, -1, -1, -1, -1.0, 0)

        temp = ctypes.c_uint(0)
        sm_clk = ctypes.c_uint(0)
        mem_clk = ctypes.c_uint(0)
        pstate = ctypes.c_uint(0)
        power_mw = ctypes.c_uint(0)
        reasons = ctypes.c_ulonglong(0)

        self._nvml.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(temp))
        self._nvml.nvmlDeviceGetClockInfo(self._handle, 0, ctypes.byref(sm_clk))
        self._nvml.nvmlDeviceGetClockInfo(self._handle, 2, ctypes.byref(mem_clk))
        self._nvml.nvmlDeviceGetPerformanceState(self._handle, ctypes.byref(pstate))
        self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(power_mw))
        self._nvml.nvmlDeviceGetCurrentClocksEventReasons(self._handle, ctypes.byref(reasons))

        return GpuSnapshot(
            available=True,
            temp_c=int(temp.value),
            sm_clock_mhz=int(sm_clk.value),
            mem_clock_mhz=int(mem_clk.value),
            pstate=int(pstate.value),
            power_w=round(float(power_mw.value) / 1000.0, 3),
            clock_event_reasons=int(reasons.value),
        )

    def close(self) -> None:
        if self.available and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self.available = False


def decode_clock_reasons(bitmask: int) -> list[str]:
    names: list[str] = []
    mapping = [
        (NVML_REASON_GPU_IDLE, "gpu_idle"),
        (NVML_REASON_APP_CLOCKS, "app_clocks_setting"),
        (NVML_REASON_SW_POWER_CAP, "sw_power_cap"),
        (NVML_REASON_HW_SLOWDOWN, "hw_slowdown"),
        (NVML_REASON_SYNC_BOOST, "sync_boost"),
        (NVML_REASON_SW_THERMAL_SLOWDOWN, "sw_thermal_slowdown"),
        (NVML_REASON_HW_THERMAL_SLOWDOWN, "hw_thermal_slowdown"),
        (NVML_REASON_HW_POWER_BRAKE, "hw_power_brake"),
    ]
    for bit, label in mapping:
        if bitmask & bit:
            names.append(label)
    return names


def summarize_telemetry_and_stability(
    snapshots: Sequence[GpuSnapshot],
    pass_us_per_query: Sequence[float],
    is_cuda: bool,
    max_safe_temp_c: int = 85,
    max_sm_clock_rel_drift: float = 0.15,
    max_rel_iqr: float = 0.20,
) -> dict[str, object]:
    """Aggregate telemetry across timed passes and flag any thermal/clock/jitter instability."""
    arr_us = np.asarray(pass_us_per_query, dtype=np.float64)
    med_us = float(np.median(arr_us))
    q25_us = float(np.quantile(arr_us, 0.25))
    q75_us = float(np.quantile(arr_us, 0.75))
    iqr_us = q75_us - q25_us
    rel_iqr = iqr_us / max(med_us, 1e-12)

    unstable_reasons: list[str] = []
    if rel_iqr > max_rel_iqr:
        unstable_reasons.append(f"latency_rel_iqr_{rel_iqr:.3f}_gt_{max_rel_iqr:.2f}")

    if not is_cuda or not snapshots or not snapshots[0].available:
        return {
            "gpu_telemetry_available": False,
            "gpu_temp_c_min": None,
            "gpu_temp_c_max": None,
            "gpu_temp_c_end": None,
            "gpu_sm_clock_mhz_min": None,
            "gpu_sm_clock_mhz_max": None,
            "gpu_sm_clock_mhz_median": None,
            "gpu_mem_clock_mhz_min": None,
            "gpu_mem_clock_mhz_max": None,
            "gpu_pstates_observed": [],
            "gpu_pstate_end": None,
            "gpu_power_w_mean": None,
            "gpu_power_w_max": None,
            "gpu_clock_reasons_hex": None,
            "gpu_clock_reasons_decoded": [],
            "latency_rel_iqr": round(rel_iqr, 5),
            "timing_unstable": len(unstable_reasons) > 0,
            "unstable_reasons": unstable_reasons,
        }

    temps = [s.temp_c for s in snapshots]
    sm_clks = [s.sm_clock_mhz for s in snapshots]
    mem_clks = [s.mem_clock_mhz for s in snapshots]
    pstates = sorted({f"P{s.pstate}" for s in snapshots})
    powers = [s.power_w for s in snapshots]
    reasons_or = 0
    for s in snapshots:
        reasons_or |= s.clock_event_reasons

    sm_med = float(np.median(sm_clks))
    sm_drift = (max(sm_clks) - min(sm_clks)) / max(sm_med, 1.0)

    if max(temps) >= max_safe_temp_c:
        unstable_reasons.append(f"gpu_temp_{max(temps)}C_ge_{max_safe_temp_c}C")
    if reasons_or & SEVERE_THROTTLE_MASK:
        severe_decoded = decode_clock_reasons(reasons_or & SEVERE_THROTTLE_MASK)
        unstable_reasons.append("nvml_throttle:" + "+".join(severe_decoded))
    if len(pstates) > 1:
        unstable_reasons.append("pstate_transition:" + "->".join(pstates))
    if sm_drift > max_sm_clock_rel_drift:
        unstable_reasons.append(f"sm_clock_drift_{sm_drift:.3f}_gt_{max_sm_clock_rel_drift:.2f}")

    return {
        "gpu_telemetry_available": True,
        "gpu_temp_c_min": int(min(temps)),
        "gpu_temp_c_max": int(max(temps)),
        "gpu_temp_c_end": int(temps[-1]),
        "gpu_sm_clock_mhz_min": int(min(sm_clks)),
        "gpu_sm_clock_mhz_max": int(max(sm_clks)),
        "gpu_sm_clock_mhz_median": round(sm_med, 1),
        "gpu_mem_clock_mhz_min": int(min(mem_clks)),
        "gpu_mem_clock_mhz_max": int(max(mem_clks)),
        "gpu_pstates_observed": pstates,
        "gpu_pstate_end": f"P{snapshots[-1].pstate}",
        "gpu_power_w_mean": round(float(np.mean(powers)), 3),
        "gpu_power_w_max": round(float(max(powers)), 3),
        "gpu_clock_reasons_hex": f"0x{reasons_or:x}",
        "gpu_clock_reasons_decoded": decode_clock_reasons(reasons_or),
        "latency_rel_iqr": round(rel_iqr, 5),
        "timing_unstable": len(unstable_reasons) > 0,
        "unstable_reasons": unstable_reasons,
    }


def snapshot_to_dict(s: GpuSnapshot) -> dict[str, object]:
    return asdict(s)

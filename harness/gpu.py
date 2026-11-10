"""GPU state for every run: NVML polling (device level) and a snapshot of the power settings.

Device-level used memory includes everything on the GPU, so the poller records a baseline before the worker starts
and the run reports peak minus baseline. The GPU runs no display (dGPU only for compute) or the baseline shows it.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pynvml

from quantize.common import ROOT

MIB = 1024 * 1024
LOCK_PATH = ROOT / "work" / "gpu.lock"   # one GPU user at a time: benchmark runs, speed runs, the demo service


class GpuBusy(RuntimeError):
    def __init__(self, holder: dict | None) -> None:
        self.holder = holder
        super().__init__(f"GPU in use by {holder or 'another process'}")


def _read_holder(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text() or "null")
    except (OSError, ValueError):
        return None


@contextmanager
def gpu_lock(purpose: str, path: Path | None = None):
    """Exclusive, non-blocking flock; raises GpuBusy with the holder's {pid, purpose, since}. Released on exit,
    and by the kernel if the process dies, so a crash never leaves a stale lock."""
    path = path or LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GpuBusy(_read_holder(path)) from None
        f.seek(0)
        f.truncate()
        f.write(json.dumps({"pid": os.getpid(), "purpose": purpose, "since": time.strftime("%Y-%m-%dT%H:%M:%S")}))
        f.flush()
        yield
    finally:
        f.close()


def lock_holder(path: Path | None = None) -> dict | None:
    """Who holds the GPU lock (None if free)."""
    path = path or LOCK_PATH
    if not path.exists():
        return None
    with open(path) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return _read_holder(path) or {"purpose": "unknown"}
    return None


def _handle(index: int = 0):
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByIndex(index)


def power_profile() -> str | None:
    """Ubuntu power profile (power-profiles-daemon). It sets the CPU limits; the GPU stays at 80 W in every profile
    on this laptop (measured 2026-10-31: Extreme too, Dynamic Boost is not running)."""
    exe = shutil.which("powerprofilesctl")
    if not exe:
        return None
    out = subprocess.run([exe, "get"], capture_output=True, text=True)
    return out.stdout.strip() or None


PLATFORM_PROFILE = Path("/sys/firmware/acpi/platform_profile")


def platform_profile() -> str | None:
    """Firmware platform profile (Lenovo Fn+Q mode). On this Legion it sets the real CPU limits and the GPU limit;
    powermode bench and fixed choose max-power (Extreme)."""
    try:
        return PLATFORM_PROFILE.read_text().strip() or None
    except OSError:
        return None


POWERMODE = Path.home() / ".local" / "bin" / "powermode"   # the author's CPU power script (bench | fixed | daily | custom)
CPUFREQ = Path("/sys/devices/system/cpu")


def cpu_state() -> dict:
    """CPU power mode and clocks: the powermode profile name, P-core and E-core clocks (mean of the current
    clocks, and the lock if min = max on every core of the type)."""
    exe = shutil.which("powermode") or (str(POWERMODE) if POWERMODE.exists() else None)
    mode = None
    if exe:
        out = subprocess.run([exe, "status", "--short"], capture_output=True, text=True)
        mode = out.stdout.strip() or None
    state = {"powermode": mode}
    for kind in ("core", "atom"):
        try:
            cpus = _expand((CPUFREQ.parent.parent / f"cpu_{kind}" / "cpus").read_text().strip())
        except OSError:
            continue
        cur, locks = [], set()
        for c in cpus:
            d = CPUFREQ / f"cpu{c}" / "cpufreq"
            try:
                cur.append(int((d / "scaling_cur_freq").read_text()) / 1000)
                lo, hi = (int((d / n).read_text()) for n in ("scaling_min_freq", "scaling_max_freq"))
            except OSError:
                continue
            locks.add(hi // 1000 if lo == hi else None)
        name = "p" if kind == "core" else "e"
        state[f"{name}_core_mhz_mean"] = round(sum(cur) / len(cur)) if cur else None
        state[f"{name}_core_lock_mhz"] = locks.pop() if len(locks) == 1 else None
    return state


def _expand(cpus: str) -> list[int]:
    """'0-15' or '0-3,8' to a list of CPU numbers."""
    out = []
    for part in cpus.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


# Clock event reasons that mean the GPU ran below its clocks for power or heat (NVML bit masks)
SLOWDOWN_REASONS = {"sw_power_cap": pynvml.nvmlClocksEventReasonSwPowerCap,
                    "sw_thermal": pynvml.nvmlClocksEventReasonSwThermalSlowdown,
                    "hw_slowdown": pynvml.nvmlClocksEventReasonHwSlowdown,
                    "hw_thermal": pynvml.nvmlClocksEventReasonHwThermalSlowdown,
                    "hw_power_brake": pynvml.nvmlClocksEventReasonHwPowerBrakeSlowdown}


def event_reasons(h) -> int:
    try:
        return int(pynvml.nvmlDeviceGetCurrentClocksEventReasons(h))
    except pynvml.NVMLError:
        return 0


def power_cap_s(h) -> float | None:
    """Cumulative time the GPU was held below its clocks by the power limit (seconds since driver load)."""
    try:
        return pynvml.nvmlDeviceGetViolationStatus(h, pynvml.NVML_PERF_POLICY_POWER).violationTime / 1e9
    except pynvml.NVMLError:
        return None


def wait_cool(target_c: float, max_s: float, index: int = 0, poll_s: float = 2.0) -> dict:
    """Wait until the GPU is at or below target_c, for at most max_s seconds; returns start and end temperature."""
    h = _handle(index)
    t0 = time.monotonic()
    start = temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
    while temp > target_c and time.monotonic() - t0 < max_s:
        time.sleep(poll_s)
        temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
    return {"start_c": start, "end_c": temp, "waited_s": round(time.monotonic() - t0, 1), "target_c": target_c}


def power_w(h) -> float:
    """Instantaneous board power (NVML field POWER_INSTANT). nvmlDeviceGetPowerUsage is a 1 s average on this GPU,
    which flattens the short spikes of a demo request; fall back to it on drivers without the field."""
    try:
        v = pynvml.nvmlDeviceGetFieldValues(h, [pynvml.NVML_FI_DEV_POWER_INSTANT])[0]
        if v.nvmlReturn == pynvml.NVML_SUCCESS:
            return v.value.uiVal / 1000
    except (pynvml.NVMLError, AttributeError):
        pass
    return pynvml.nvmlDeviceGetPowerUsage(h) / 1000


def energy_mj(h) -> int | None:
    """The GPU's cumulative energy counter (millijoules since driver load): exact energy between two readings,
    however short the spikes in between."""
    try:
        return int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
    except pynvml.NVMLError:
        return None


def snapshot(index: int = 0) -> dict:
    h = _handle(index)
    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
    snap = {"name": pynvml.nvmlDeviceGetName(h), "driver": pynvml.nvmlSystemGetDriverVersion(),
            "mem_total_mib": round(mem.total / MIB), "mem_used_mib": round(mem.used / MIB),
            "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
            "power_w": power_w(h), "power_avg_w": pynvml.nvmlDeviceGetPowerUsage(h) / 1000,
            "temp_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
            "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
            "power_profile": power_profile(), "platform_profile": platform_profile(),
            "power_cap_s": power_cap_s(h), "cpu": cpu_state()}
    return snap


class Poller:
    """Background thread: used memory, SM clock, temperature and instantaneous power every `interval` seconds."""

    def __init__(self, interval: float = 0.2, index: int = 0) -> None:
        self.interval, self.h = interval, _handle(index)
        self.samples: list[tuple[float, float, int, int, float]] = []   # t, mem_mib, sm_mhz, temp_c, power_w
        self.reasons: list[int] = []                                     # clock event reasons, one per sample
        self.marks: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.baseline_mib = pynvml.nvmlDeviceGetMemoryInfo(self.h).used / MIB

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append((time.monotonic(), pynvml.nvmlDeviceGetMemoryInfo(self.h).used / MIB,
                                 pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM),
                                 pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU),
                                 power_w(self.h)))
            self.reasons.append(event_reasons(self.h))
            self._stop.wait(self.interval)

    def __enter__(self) -> "Poller":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def mark(self, name: str) -> None:
        self.marks[name] = time.monotonic()

    def peak_mib(self, since: float | None = None) -> float | None:
        """Peak used memory above baseline from monotonic time `since` on (None: whole run)."""
        mem = [s[1] for s in list(self.samples) if since is None or s[0] >= since]
        return round(max(mem) - self.baseline_mib) if mem else None

    def window(self, t0: float, t1: float | None = None) -> dict:
        """Power, clock, temperature and memory between monotonic times t0 and t1 (now if None)."""
        t1 = time.monotonic() if t1 is None else t1
        w = [x for x in list(self.samples) if t0 <= x[0] <= t1]
        if not w:
            return {"n_samples": 0}
        pw = [x[4] for x in w]
        return {"n_samples": len(w), "power_w_max": round(max(pw), 1), "power_w_mean": round(sum(pw) / len(pw), 1),
                "sm_clock_mhz_max": max(x[2] for x in w), "temp_c_max": max(x[3] for x in w),
                "vram_peak_mib": round(max(x[1] for x in w) - self.baseline_mib)}

    def trace(self, t0: float, t1: float | None = None, pad: float = 1.0) -> list[dict]:
        """Samples from `pad` seconds before t0 to `pad` after t1, times relative to t0 (for a chart)."""
        t1 = time.monotonic() if t1 is None else t1
        return [{"t_s": round(x[0] - t0, 2), "power_w": round(x[4], 1), "vram_mib": round(x[1] - self.baseline_mib),
                 "sm_clock_mhz": x[2]} for x in list(self.samples) if t0 - pad <= x[0] <= t1 + pad]

    def summary(self) -> dict:
        """Memory above baseline: after load (at the 'loaded' mark) and peak; clock/temp/power ranges."""
        if not self.samples:
            return {"vram_baseline_mib": round(self.baseline_mib)}
        mem = [s[1] for s in self.samples]
        loaded_t = self.marks.get("loaded")
        after_load = [s[1] for s in self.samples if loaded_t and s[0] >= loaded_t]
        gen = [s for s in self.samples if loaded_t and s[0] >= loaded_t] or self.samples
        return {"vram_baseline_mib": round(self.baseline_mib),
                "vram_loaded_mib": round((after_load[0] if after_load else mem[-1]) - self.baseline_mib),
                "vram_peak_mib": round(max(mem) - self.baseline_mib),
                "vram_gen_peak_mib": round(max(after_load) - self.baseline_mib) if after_load else None,
                "sm_clock_mhz_min": min(s[2] for s in gen), "sm_clock_mhz_max": max(s[2] for s in gen),
                "temp_c_max": max(s[3] for s in gen), "power_w_max": round(max(s[4] for s in gen), 1),
                "n_samples": len(self.samples), "slowdown_share": self.slowdown_share()}

    def slowdown_share(self) -> dict:
        """Share of samples in which each power or thermal clock event reason was active."""
        n = len(self.reasons) or 1
        return {k: round(sum(1 for r in self.reasons if r & bit) / n, 3) for k, bit in SLOWDOWN_REASONS.items()}

from __future__ import annotations

import os
import logging
import shutil
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil

MODES = ("AUTO", "LOW", "MAX", "CUSTOM")
GIB = 1024 ** 3
log = logging.getLogger("eva.resources")
# A busy GPU may be EVA's own server in a different process/VM.
# Use measured *free bytes* with a small hysteretic reserve, not GPU load.
VRAM_ENTER = .25
VRAM_EXIT = .50
VRAM_SAMPLES = 2
RAM_ENTER = .50
RAM_EXIT = 1.0
_MEMORY_REASONS = frozenset({"gpu_memory_headroom_low", "host_ram_headroom_low", "eva_ram_limit_reached"})


@dataclass
class Budget:
    cpu_target: int = 70
    gpu_target: int = 75
    ram_limit_gib: float = 10.
    vram_target: int = 72
    inference_workers: int = 2
    experiment_workers: int = 1
    observe_interval: float = 12.
    web_interval: float = 150.
    storage_limit_mib: int = 512
    think_interval: float = 6.
    token_budget: int = 1024


_LIMITS = {
    "cpu_target": (5, 100), "gpu_target": (5, 100), "ram_limit_gib": (.25, 1024),
    "vram_target": (1, 100), "inference_workers": (1, 6), "experiment_workers": (1, 4),
    "observe_interval": (1, 600), "web_interval": (45, 86400),
    "storage_limit_mib": (16, 102400), "think_interval": (.15, 600), "token_budget": (128, 8192),
}


def sanitize_budget(values):
    """Saved settings with wrong types/missing keys must degrade to
    defaults per-field, never raise and take startup down with them."""
    defaults = asdict(Budget())
    if not isinstance(values, dict):
        return defaults
    out = {}
    for key, default in defaults.items():
        value = values.get(key, default)
        low, high = _LIMITS[key]
        if type(value) is bool or type(value) not in (int, float):
            value = default
        elif type(default) is int and type(value) is not int:
            value = int(value) if float(value).is_integer() else default
        if not low <= value <= high:
            value = min(max(value, low), high) if type(value) in (int, float) else default
        out[key] = value
    return out


class Resources:
    def __init__(self, store):
        self.store = store
        self.nvml = None
        self.per_gpu = []
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.per_gpu = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        except (ImportError, OSError, RuntimeError):
            pass
        except Exception:
            self.nvml = None
        self._vram_low = False
        self._vram_count = 0
        self._ram_low = False
        self._transition = None
        self._transitions = []
        self._control_signature = None
        self.process = psutil.Process()
        self.telemetry = self.sample()

    def close(self):
        if self.nvml:
            self.nvml.nvmlShutdown()

    def configure(self, mode, custom=None):
        if mode not in MODES:
            raise ValueError("計算資源モードが無効です")
        saved = self.store.get("resource_settings", "current", {})
        if not isinstance(saved, dict):
            saved = {}
        if custom is not None:
            if not isinstance(custom, dict):
                raise ValueError("計算資源設定はオブジェクトである必要があります")
            unknown = set(custom) - set(asdict(Budget()))
            if unknown:
                raise ValueError(f"不明な計算資源設定: {sorted(unknown)}")
            values = {**asdict(Budget()), **custom}
        else:
            values = sanitize_budget(saved.get("custom"))
        for key, (low, high) in _LIMITS.items():
            value = values[key]
            if type(value) not in (float, int) or not low <= value <= high:
                raise ValueError(f"計算資源設定の範囲外: {key}")
            if type(getattr(Budget(), key)) is int and type(value) is not int:
                raise ValueError(f"整数が必要な計算資源設定: {key}")
        self.store.put("resource_settings", "current", {"mode": mode, "custom": values})
        return self.budget()

    @property
    def mode(self):
        saved = self.store.get("resource_settings", "current", {})
        mode = saved.get("mode", "AUTO") if isinstance(saved, dict) else "AUTO"
        if mode not in MODES:
            log.warning("resource_settings mode %r is invalid; using AUTO", mode)
            return "AUTO"
        return mode

    def sample(self):
        ram = psutil.virtual_memory()
        gpus = []
        for handle in self.per_gpu:
            try:
                mem = self.nvml.nvmlDeviceGetMemoryInfo(handle)
                name = self.nvml.nvmlDeviceGetName(handle)
                gpus.append({"name": name.decode() if isinstance(name, bytes) else name,
                    "total_gib": mem.total / GIB, "free_gib": mem.free / GIB, "used_gib": mem.used / GIB,
                    "load": None})
            except self.nvml.NVMLError:
                continue
            try:
                gpus[-1]["load"] = self.nvml.nvmlDeviceGetUtilizationRates(handle).gpu
            except self.nvml.NVMLError:
                pass  # utilization may be unavailable even though memory telemetry works
        self.telemetry = {
            "cpu": psutil.cpu_percent(), "logical_cores": os.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
            "ram_used_gib": (ram.total - ram.available) / GIB, "ram_total_gib": ram.total / GIB,
            "ram_free_gib": ram.available / GIB, "eva_rss_gib": self.process.memory_info().rss / GIB,
            "disk_free_gib": shutil.disk_usage(self.store.path.parent).free / GIB,
            "gpus": gpus, "database_mib": self.store.size() / 1024**2,
        }
        self._sample_capacity()
        self.control()
        return self.telemetry

    def _sample_capacity(self):
        # Count fresh samples only, never UI reads, router reads or scheduler polls.
        t = self.telemetry
        free = [g["free_gib"] for g in t["gpus"] if g.get("free_gib") is not None]
        if not free:
            self._vram_count = 0
            # If a GPU was previously measured low, missing telemetry is not recovery.
        else:
            margin = max(free)  # do not mark all GPUs scarce if a viable device is free
            if (self._vram_low and margin >= VRAM_EXIT) or (not self._vram_low and margin <= VRAM_ENTER):
                self._vram_count += 1
                if self._vram_count >= VRAM_SAMPLES:
                    self._vram_low = not self._vram_low
                    self._vram_count = 0
            else:
                self._vram_count = 0
        free_ram = t["ram_free_gib"]
        self._ram_low = free_ram < RAM_EXIT if self._ram_low else free_ram <= RAM_ENTER

    def configured_budget(self):
        mode = self.mode
        if mode == "CUSTOM":
            saved = self.store.get("resource_settings", "current", {})
            budget = Budget(**sanitize_budget(
                saved.get("custom") if isinstance(saved, dict) else None))
        elif mode == "LOW":
            budget = Budget(42, 38, 4, 48, 1, 1, 40, 400, 256, 23, 448)
        elif mode == "MAX":
            budget = Budget(87, 90, max(3, min(20, self.telemetry["ram_total_gib"] - 5)),
                            86, 3, 2, 4, 80, 1024, 2, 1800)
        else:
            budget = Budget()
        return budget

    def _reasons(self, budget):
        t=self.telemetry
        reasons=[]
        if self._ram_low:
            reasons.append("host_ram_headroom_low")
        if t["eva_rss_gib"] >= budget.ram_limit_gib:
            reasons.append("eva_ram_limit_reached")
        if self._vram_low:
            reasons.append("gpu_memory_headroom_low")
        if t["cpu"] >= 98:
            reasons.append("host_cpu_saturated")
        elif t["cpu"] >= budget.cpu_target:
            reasons.append("host_cpu_above_target")
        return reasons

    def memory_limited(self):
        """Whether the latest sample requires a generation ceiling, not just scheduling."""
        return bool(_MEMORY_REASONS.intersection(self._reasons(self.configured_budget())))

    def budget(self):
        configured=self.configured_budget()
        reasons=self._reasons(configured)
        if reasons:
            configured.inference_workers = 1
            configured.experiment_workers = 1
            configured.think_interval *= 2
            configured.observe_interval *= 2
        # Don't squeeze a request based on utilization alone. On measured low
        # memory a fixed local backend retains its identity and has a bounded
        # foreground ceiling; backend/context packing still owns the wire value.
        if _MEMORY_REASONS.intersection(reasons):
            configured.token_budget = min(configured.token_budget,2048)
        return configured

    def pressure(self, budget=None):
        reasons=self._reasons(budget or self.configured_budget())
        if set(reasons)-{"host_cpu_above_target"}:
            return 1.
        if reasons:
            return .8
        return min(.74,self.telemetry["cpu"]/100)

    def control(self):
        configured=self.configured_budget()
        effective=self.budget()
        reasons=self._reasons(configured)
        signature=(self.mode,asdict(configured),tuple(reasons))
        if signature != self._control_signature:
            self._control_signature=signature
            self._transition={"at":datetime.now(timezone.utc).isoformat(),
                              "state":"protected" if self.pressure(configured)>=.98 else "adjusted" if reasons else "normal",
                              "reasons":reasons}
            self._transitions=[*self._transitions[-11:],self._transition]
            log.info("resource_control mode=%s reasons=%s configured=%s effective=%s",
                     self.mode,reasons,asdict(configured),asdict(effective))
        return {"mode":self.mode,"configured":asdict(configured),"effective":asdict(effective),
                "reasons":reasons,"background_blocked":self.pressure(configured)>=.98,
                "last_transition":self._transition,"recent_transitions":self._transitions,
                "conditions":{"gpu_load":"telemetry_only","gpu_target":"advisory_not_hardware_limit",
                              "vram_target":"model_fit_target_not_hardware_limit",
                              "vram_enter_gib":VRAM_ENTER,"vram_recover_gib":VRAM_EXIT,"vram_samples":VRAM_SAMPLES,
                              "vram_devices":"all_measured_low_to_enter; any_measured_recovered_to_exit",
                              "ram_enter_gib":RAM_ENTER,"ram_recover_gib":RAM_EXIT,
                              "cpu_pause_pct":98,"eva_rss_pause_gib":configured.ram_limit_gib}}

    def vram_available_gib(self):
        return max((min(gpu["free_gib"], gpu["total_gib"] * self.budget().vram_target / 100)
                    for gpu in self.telemetry["gpus"]), default=None)

    def storage_available(self, reserve_bytes=0):
        return (self.telemetry["disk_free_gib"] * 1024 ** 3 > .15 * 1024 ** 3 + reserve_bytes
                and self.store.size() + reserve_bytes < self.budget().storage_limit_mib * 1024 ** 2)

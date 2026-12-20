"""Hardware discovery, CUDA telemetry, synchronized timing, and NVML sampling."""

from __future__ import annotations

import os
import platform
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional

import numpy as np
import psutil

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import pynvml

    PYNVML_AVAILABLE = True
except ImportError:
    pynvml = None  # type: ignore[assignment]
    PYNVML_AVAILABLE = False


@dataclass
class HardwareInfo:
    """Snapshot of CPU, RAM, OS, CUDA, and GPU capabilities."""

    os_name: str
    python_version: str
    cpu_count_logical: int
    cpu_count_physical: Optional[int]
    ram_total_gb: float
    torch_version: Optional[str]
    cuda_available: bool
    cuda_version: Optional[str]
    cudnn_version: Optional[str]
    gpu_name: Optional[str]
    gpu_compute_capability: Optional[str]
    gpu_vram_total_mb: Optional[float]
    gpu_driver_version: Optional[str]
    nvml_available: bool
    xgboost_cuda_available: bool
    cudf_available: bool
    platform_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_xgboost_cuda() -> bool:
    """Probe whether XGBoost can initialize and execute a tiny CUDA booster."""
    try:
        import xgboost as xgb

        X = np.random.default_rng(0).normal(size=(64, 4)).astype(np.float32)
        y = np.random.default_rng(0).normal(size=(64,)).astype(np.float32)
        dtrain = xgb.DMatrix(X, label=y)
        xgb.train(
            {"tree_method": "hist", "device": "cuda", "max_depth": 2},
            dtrain,
            num_boost_round=1,
        )
        return True
    except Exception:
        return False


def check_cudf_available() -> bool:
    """Check whether NVIDIA RAPIDS cuDF is importable in the current environment."""
    try:
        import cudf  # noqa: F401

        return True
    except Exception:
        return False


def get_hardware_info(probe_xgb_cuda: bool = True) -> HardwareInfo:
    """Collect detailed system, PyTorch, CUDA, NVML, XGBoost, and cuDF metadata."""
    vm = psutil.virtual_memory()
    torch_ver = torch.__version__ if TORCH_AVAILABLE else None
    cuda_avail = bool(TORCH_AVAILABLE and torch.cuda.is_available())
    cuda_ver = None
    cudnn_ver = None
    gpu_name = None
    compute_cap = None
    vram_total_mb = None
    driver_ver = None
    nvml_ok = False

    if cuda_avail:
        cuda_ver = torch.version.cuda
        if torch.backends.cudnn.is_available():
            cudnn_ver = str(torch.backends.cudnn.version())
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        compute_cap = f"{props.major}.{props.minor}"
        vram_total_mb = round(props.total_memory / (1024 ** 2), 1)

    if PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            if gpu_name is None:
                raw_name = pynvml.nvmlDeviceGetName(handle)
                gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            if vram_total_mb is None:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_total_mb = round(mem.total / (1024 ** 2), 1)
            drv = pynvml.nvmlSystemGetDriverVersion()
            driver_ver = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
            nvml_ok = True
        except Exception:
            nvml_ok = False
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    xgb_cuda = check_xgboost_cuda() if probe_xgb_cuda and (cuda_avail or nvml_ok) else False
    cudf_ok = check_cudf_available()

    notes_parts = []
    if platform.system() == "Windows" and not cudf_ok:
        notes_parts.append(
            "Native RAPIDS cuDF requires Linux/WSL2; using Pandas + PyTorch CUDA tensor kernels locally."
        )
    if not cuda_avail:
        notes_parts.append(
            "PyTorch CUDA unavailable in this environment; GPU benchmarks use Google Colab notebook."
        )
    if vram_total_mb is not None and vram_total_mb <= 2500:
        notes_parts.append(
            f"Detected {vram_total_mb:.0f} MiB VRAM GPU — batch sizes and benchmark scales are tuned accordingly."
        )

    return HardwareInfo(
        os_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        cpu_count_logical=os.cpu_count() or 1,
        cpu_count_physical=psutil.cpu_count(logical=False),
        ram_total_gb=round(vm.total / (1024 ** 3), 2),
        torch_version=torch_ver,
        cuda_available=cuda_avail,
        cuda_version=cuda_ver,
        cudnn_version=cudnn_ver,
        gpu_name=gpu_name,
        gpu_compute_capability=compute_cap,
        gpu_vram_total_mb=vram_total_mb,
        gpu_driver_version=driver_ver,
        nvml_available=nvml_ok,
        xgboost_cuda_available=xgb_cuda,
        cudf_available=cudf_ok,
        platform_notes=" ".join(notes_parts),
    )


def cuda_sync() -> None:
    """Synchronize CUDA stream so GPU kernel timing reflects true completion."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.synchronize()


def get_ram_usage_mb() -> float:
    """Return current process RSS memory usage in MiB."""
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 ** 2), 2)


def get_gpu_memory_mb() -> Dict[str, Optional[float]]:
    """Return current PyTorch CUDA allocated/reserved and NVML used memory in MiB."""
    result: Dict[str, Optional[float]] = {
        "torch_allocated_mb": None,
        "torch_reserved_mb": None,
        "torch_peak_allocated_mb": None,
        "nvml_used_mb": None,
    }
    if TORCH_AVAILABLE and torch.cuda.is_available():
        result["torch_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
        result["torch_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2)
        result["torch_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2)
    if PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            result["nvml_used_mb"] = round(info.used / (1024 ** 2), 2)
        except Exception:
            pass
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    return result


@dataclass
class NVMLTrace:
    """Time-series telemetry collected from NVML during a benchmark workload."""

    timestamps_s: List[float] = field(default_factory=list)
    gpu_util_pct: List[float] = field(default_factory=list)
    mem_util_pct: List[float] = field(default_factory=list)
    vram_used_mb: List[float] = field(default_factory=list)

    @property
    def mean_gpu_util(self) -> Optional[float]:
        return round(float(np.mean(self.gpu_util_pct)), 2) if self.gpu_util_pct else None

    @property
    def peak_gpu_util(self) -> Optional[float]:
        return round(float(np.max(self.gpu_util_pct)), 2) if self.gpu_util_pct else None

    @property
    def peak_vram_mb(self) -> Optional[float]:
        return round(float(np.max(self.vram_used_mb)), 2) if self.vram_used_mb else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamps_s": self.timestamps_s,
            "gpu_util_pct": self.gpu_util_pct,
            "mem_util_pct": self.mem_util_pct,
            "vram_used_mb": self.vram_used_mb,
            "mean_gpu_util": self.mean_gpu_util,
            "peak_gpu_util": self.peak_gpu_util,
            "peak_vram_mb": self.peak_vram_mb,
        }


class NVMLMonitor:
    """Background daemon thread polling NVIDIA GPU utilization and VRAM via NVML."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.05):
        self.device_index = device_index
        self.interval_s = interval_s
        self.trace = NVMLTrace()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active = False

    def __enter__(self) -> "NVMLMonitor":
        if not PYNVML_AVAILABLE:
            return self
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._start_t = time.perf_counter()
            self._active = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        except Exception:
            self._active = False
        return self

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                elapsed = time.perf_counter() - self._start_t
                self.trace.timestamps_s.append(round(elapsed, 4))
                self.trace.gpu_util_pct.append(float(util.gpu))
                self.trace.mem_util_pct.append(float(util.memory))
                self.trace.vram_used_mb.append(round(mem.used / (1024 ** 2), 2))
            except Exception:
                break
            time.sleep(self.interval_s)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._active:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


@contextmanager
def synchronized_timer(use_cuda: bool = False) -> Generator[Dict[str, float], None, None]:
    """Context manager measuring wall-clock duration with optional CUDA sync barriers."""
    if use_cuda:
        cuda_sync()
    t0 = time.perf_counter()
    box: Dict[str, float] = {"elapsed_s": 0.0}
    try:
        yield box
    finally:
        if use_cuda:
            cuda_sync()
        box["elapsed_s"] = time.perf_counter() - t0


def time_callable(
    fn: Callable[[], Any],
    warmup: int = 1,
    repeats: int = 3,
    use_cuda: bool = False,
) -> Dict[str, Any]:
    """Execute a callable with warmup and repeated synchronized timings."""
    for _ in range(max(0, warmup)):
        fn()
        if use_cuda:
            cuda_sync()

    durations: List[float] = []
    last_out: Any = None
    ram_before = get_ram_usage_mb()
    peak_vram_torch: Optional[float] = None

    if use_cuda and TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    with NVMLMonitor(interval_s=0.05) as monitor:
        for _ in range(max(1, repeats)):
            with synchronized_timer(use_cuda=use_cuda) as t:
                last_out = fn()
            durations.append(t["elapsed_s"])

    ram_after = get_ram_usage_mb()
    if use_cuda and TORCH_AVAILABLE and torch.cuda.is_available():
        peak_vram_torch = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2)

    return {
        "mean_s": round(float(np.mean(durations)), 6),
        "std_s": round(float(np.std(durations)), 6),
        "min_s": round(float(np.min(durations)), 6),
        "max_s": round(float(np.max(durations)), 6),
        "runs_s": [round(float(x), 6) for x in durations],
        "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
        "peak_vram_torch_mb": peak_vram_torch,
        "nvml_mean_util_pct": monitor.trace.mean_gpu_util,
        "nvml_peak_util_pct": monitor.trace.peak_gpu_util,
        "nvml_peak_vram_mb": monitor.trace.peak_vram_mb,
        "nvml_trace": monitor.trace.to_dict(),
        "output": last_out,
    }


def set_global_seed(seed: int = 42) -> None:
    """Seed NumPy and PyTorch (CPU + CUDA) for reproducible experiments."""
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

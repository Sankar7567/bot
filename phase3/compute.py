"""Hardware detection, non-oversubscribing compute planning, and telemetry.

Designed for Kaggle multi-GPU/multi-CPU sessions (e.g., 2x Tesla T4, 30 GiB RAM,
57.6 GiB disk) while remaining safe and backwards-compatible on local machines.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GIB = 1024**3
MIB = 1024**2


def _read_first_int(paths: tuple[Path, ...]) -> int | None:
    for path in paths:
        try:
            raw = path.read_text(encoding="ascii").strip()
        except OSError:
            continue
        if not raw or raw == "max":
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if 0 < value < 1 << 60:
            return value
    return None


def detect_cpu_count() -> int:
    """Return effective CPU count respecting affinity and container cgroup quota."""
    host_cpus = os.cpu_count() or 1
    try:
        affinity_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity_cpus = host_cpus
    effective = max(1, min(host_cpus, affinity_cpus))

    # cgroup v2: "<quota> <period>"
    cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
    try:
        parts = cgroup_v2.read_text(encoding="ascii").strip().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                effective = min(effective, max(1, quota // period))
    except (OSError, ValueError):
        pass

    # cgroup v1
    quota = _read_first_int((Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),))
    period = _read_first_int((Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),))
    if quota and period and quota > 0 and period > 0:
        effective = min(effective, max(1, quota // period))

    return max(1, effective)


def detect_memory_bytes() -> tuple[int, int]:
    """Return (effective_total_bytes, available_bytes)."""
    total = 0
    available = 0
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        total = int(vm.total)
        available = int(vm.available)
    except Exception:
        try:
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1]) * 1024
            total = info.get("MemTotal", 0)
            available = info.get("MemAvailable", info.get("MemFree", total))
        except OSError:
            total = 4 * GIB
            available = 2 * GIB

    cgroup_limit = _read_first_int((
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ))
    cgroup_usage = _read_first_int((
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ))
    if cgroup_limit is not None and (total == 0 or cgroup_limit < total):
        total = cgroup_limit
        if cgroup_usage is not None:
            available = max(0, min(available, cgroup_limit - cgroup_usage))
    return max(total, MIB), max(available, 0)


@dataclass(frozen=True)
class GPUDevice:
    index: int
    name: str
    memory_total_mib: int
    memory_free_mib: int
    utilization_gpu_pct: float = 0.0
    utilization_mem_pct: float = 0.0


def detect_gpus() -> list[GPUDevice]:
    """Probe NVIDIA GPUs via nvidia-smi without importing heavy CUDA runtimes."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,utilization.memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    devices: list[GPUDevice] = []
    for raw_line in proc.stdout.splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) < 6:
            continue
        try:
            devices.append(
                GPUDevice(
                    index=int(parts[0]),
                    name=parts[1],
                    memory_total_mib=int(float(parts[2])),
                    memory_free_mib=int(float(parts[3])),
                    utilization_gpu_pct=float(parts[4]) if parts[4] not in {"", "[N/A]", "N/A"} else 0.0,
                    utilization_mem_pct=float(parts[5]) if parts[5] not in {"", "[N/A]", "N/A"} else 0.0,
                )
            )
        except ValueError:
            continue
    return devices


def detect_xgboost_cuda() -> bool:
    """Return True if the installed xgboost binary was compiled with CUDA support."""
    try:
        import xgboost as xgb  # type: ignore

        info = xgb.build_info()
        return bool(info.get("USE_CUDA", False))
    except Exception:
        return False


def detect_kaggle_environment() -> bool:
    return bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or Path("/kaggle/working").is_dir()
    )


@dataclass(frozen=True)
class HardwareProfile:
    cpu_count: int
    total_ram_bytes: int
    available_ram_bytes: int
    disk_free_bytes: int
    gpus: tuple[GPUDevice, ...]
    xgboost_cuda: bool
    is_kaggle: bool

    @property
    def total_ram_gib(self) -> float:
        return self.total_ram_bytes / GIB

    @property
    def available_ram_gib(self) -> float:
        return self.available_ram_bytes / GIB

    @property
    def disk_free_gib(self) -> float:
        return self.disk_free_bytes / GIB

    @property
    def usable_gpu_indices(self) -> tuple[int, ...]:
        if not self.xgboost_cuda or not self.gpus:
            return ()
        return tuple(device.index for device in self.gpus)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_count": self.cpu_count,
            "total_ram_gib": round(self.total_ram_gib, 2),
            "available_ram_gib": round(self.available_ram_gib, 2),
            "disk_free_gib": round(self.disk_free_gib, 2),
            "gpu_count": len(self.gpus),
            "gpus": [asdict(device) for device in self.gpus],
            "xgboost_cuda": self.xgboost_cuda,
            "usable_gpu_indices": list(self.usable_gpu_indices),
            "is_kaggle": self.is_kaggle,
        }


def detect_hardware(root: Path | None = None) -> HardwareProfile:
    target = Path(root).resolve() if root is not None else Path.cwd()
    if not target.exists():
        target = Path.cwd()
    total_ram, avail_ram = detect_memory_bytes()
    disk_free = shutil.disk_usage(target).free
    return HardwareProfile(
        cpu_count=detect_cpu_count(),
        total_ram_bytes=total_ram,
        available_ram_bytes=avail_ram,
        disk_free_bytes=disk_free,
        gpus=tuple(detect_gpus()),
        xgboost_cuda=detect_xgboost_cuda(),
        is_kaggle=detect_kaggle_environment(),
    )


@dataclass(frozen=True)
class ComputePlan:
    """Coordinated execution plan to maximize throughput without oversubscription."""

    phase1_download_concurrency: int
    phase1_convert_workers: int
    phase2_workers: int
    phase3_cache_workers: int
    phase3_cpu_workers: int
    phase3_gpu_indices: tuple[int, ...]
    phase3_total_workers: int
    threads_per_worker: int
    estimator_n_jobs: int
    eval_batch_size: int
    ram_cache_bars: bool
    ram_cache_max_symbols: int
    ram_cache_train: bool
    cleanup_fragments: bool
    memory_budget_bytes: int
    hardware: HardwareProfile

    @classmethod
    def from_hardware(
        cls,
        hw: HardwareProfile,
        *,
        memory_limit_gib: float | None = None,
        phase1_concurrency: int | None = None,
        phase2_workers: int | None = None,
        phase3_workers: int | None = None,
        gpu_indices: tuple[int, ...] | None = None,
        cleanup_fragments: bool | None = None,
        ram_cache: bool = True,
    ) -> "ComputePlan":
        cpus = max(1, hw.cpu_count)
        effective_ram_bytes = hw.total_ram_bytes
        if memory_limit_gib is not None and memory_limit_gib > 0:
            effective_ram_bytes = min(effective_ram_bytes, int(memory_limit_gib * GIB))
        effective_ram_gib = effective_ram_bytes / GIB

        # Leave ~10% OS/kernel/notebook buffer for memory guard.
        memory_budget_bytes = int(effective_ram_bytes * 0.90)
        budget_gib = memory_budget_bytes / GIB

        # Phase 1: I/O-bound downloads + CPU-bound ZIP->Parquet conversions.
        p1_dl = phase1_concurrency if phase1_concurrency is not None else min(12, max(4, cpus * 2))
        p1_dl = max(1, min(16, int(p1_dl)))
        p1_conv = max(1, min(cpus, int(max(1.0, budget_gib // 1.0))))

        # Phase 2: ~762 MiB peak RSS observed per symbol worker.
        if phase2_workers is not None:
            p2_w = max(1, int(phase2_workers))
        else:
            p2_w = max(1, min(cpus, int(max(1.0, budget_gib // 1.5))))

        # Phase 3 cache build: ~1.5-2.0 GiB safe allocation per symbol worker.
        p3_cache_w = max(1, min(cpus, int(max(1.0, budget_gib // 2.0))))

        # Phase 3 GPUs: one XGBoost worker per GPU (zero VRAM/SM contention).
        if gpu_indices is not None:
            usable_gpus = tuple(gpu_indices)
        else:
            usable_gpus = hw.usable_gpu_indices
        gpu_worker_count = len(usable_gpus)

        # Phase 3 worker memory estimate: each active fold worker uses ~2.5-3.5 GiB
        # (evaluation batch + SQLite cache + minute bar cache slice + model).
        # Reserve ~2.0 GiB shared headroom for coordinator + OS.
        worker_ram_gib = 3.5 if effective_ram_gib >= 16.0 else 2.5
        max_workers_by_ram = max(1, int(max(worker_ram_gib, budget_gib - 2.0) // worker_ram_gib))

        # Total concurrent Phase 3 (candidate, fold) workers:
        # On 2x T4 + 4 vCPU + 30 GiB RAM (Kaggle):
        #   - 2 GPU slots for XGBoost (cuda:0, cuda:1)
        #   - 2 CPU slots for RandomForest / baseline / simulation
        #   -> total_workers = 4 (all 4 vCPUs + both T4s busy, ~16 GiB RAM peak!)
        if phase3_workers is not None:
            total_w = max(1, int(phase3_workers))
        else:
            # Allow GPU workers + remaining CPU slots up to RAM budget.
            # On Kaggle with 2 GPUs and 4 CPUs, cpu_workers = max(1, 4 - 2) = 2 -> total = 4.
            # On a 12-core local CPU box with 14 GiB RAM, bounded by RAM budget.
            desired_total = max(cpus, gpu_worker_count + max(1, cpus // 2))
            if hw.is_kaggle and gpu_worker_count > 0:
                desired_total = max(cpus, gpu_worker_count + 1)
            total_w = max(1, min(desired_total, max_workers_by_ram))

        # Guarantee at least 1 CPU worker slot so RF/baseline never starve.
        if gpu_worker_count >= total_w and gpu_worker_count > 0:
            cpu_workers = 1 if (gpu_worker_count + 1) <= max_workers_by_ram else 0
            total_w = gpu_worker_count + cpu_workers
        else:
            cpu_workers = max(1, total_w - gpu_worker_count)

        # Thread coordination: prevent nested BLAS/OpenMP oversubscription.
        threads_per_worker = max(1, cpus // max(1, total_w))
        estimator_n_jobs = max(1, threads_per_worker)

        # Larger prediction batch sizes dramatically improve GPU & Parquet throughput.
        if usable_gpus and effective_ram_gib >= 16.0:
            eval_batch_size = 250_000
        elif effective_ram_gib >= 16.0:
            eval_batch_size = 150_000
        elif effective_ram_gib >= 10.0:
            eval_batch_size = 100_000
        else:
            eval_batch_size = 50_000

        # In-RAM caching for compact NumPy minute bars (~1.1 GiB for all 545 symbols)
        # and training folds (~27 MiB each).
        use_ram_cache = bool(ram_cache and effective_ram_gib >= 6.0)
        ram_cache_max_symbols = 4096 if effective_ram_gib >= 16.0 else 1024

        # On Kaggle (57.6 GiB disk), delete redundant per-symbol fragments once
        # the merged fold parquet + marker JSON are atomically committed.
        do_cleanup = hw.is_kaggle if cleanup_fragments is None else bool(cleanup_fragments)

        return cls(
            phase1_download_concurrency=p1_dl,
            phase1_convert_workers=p1_conv,
            phase2_workers=p2_w,
            phase3_cache_workers=p3_cache_w,
            phase3_cpu_workers=cpu_workers,
            phase3_gpu_indices=usable_gpus,
            phase3_total_workers=total_w,
            threads_per_worker=threads_per_worker,
            estimator_n_jobs=estimator_n_jobs,
            eval_batch_size=eval_batch_size,
            ram_cache_bars=use_ram_cache,
            ram_cache_max_symbols=ram_cache_max_symbols,
            ram_cache_train=use_ram_cache,
            cleanup_fragments=do_cleanup,
            memory_budget_bytes=memory_budget_bytes,
            hardware=hw,
        )

    @classmethod
    def single_worker(cls, hw: HardwareProfile | None = None) -> "ComputePlan":
        profile = hw or detect_hardware()
        return cls(
            phase1_download_concurrency=2,
            phase1_convert_workers=1,
            phase2_workers=1,
            phase3_cache_workers=1,
            phase3_cpu_workers=1,
            phase3_gpu_indices=(),
            phase3_total_workers=1,
            threads_per_worker=1,
            estimator_n_jobs=1,
            eval_batch_size=50_000,
            ram_cache_bars=True,
            ram_cache_max_symbols=1024,
            ram_cache_train=False,
            cleanup_fragments=False,
            memory_budget_bytes=int(profile.total_ram_bytes * 0.90),
            hardware=profile,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase1_download_concurrency": self.phase1_download_concurrency,
            "phase1_convert_workers": self.phase1_convert_workers,
            "phase2_workers": self.phase2_workers,
            "phase3_cache_workers": self.phase3_cache_workers,
            "phase3_cpu_workers": self.phase3_cpu_workers,
            "phase3_gpu_indices": list(self.phase3_gpu_indices),
            "phase3_total_workers": self.phase3_total_workers,
            "threads_per_worker": self.threads_per_worker,
            "estimator_n_jobs": self.estimator_n_jobs,
            "eval_batch_size": self.eval_batch_size,
            "ram_cache_bars": self.ram_cache_bars,
            "ram_cache_max_symbols": self.ram_cache_max_symbols,
            "ram_cache_train": self.ram_cache_train,
            "cleanup_fragments": self.cleanup_fragments,
            "memory_budget_gib": round(self.memory_budget_bytes / GIB, 2),
            "hardware": self.hardware.to_dict(),
        }


def build_worker_env(
    *,
    num_threads: int,
    cuda_visible_devices: str | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return an environment dictionary with coordinated BLAS/OpenMP/CUDA settings."""
    env = dict(os.environ if base_env is None else base_env)
    threads = str(max(1, int(num_threads)))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[name] = threads
    env["PYTHONUNBUFFERED"] = "1"
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    return env


def apply_thread_env(num_threads: int, *, cuda_visible_devices: str | None = None) -> None:
    updated = build_worker_env(
        num_threads=num_threads,
        cuda_visible_devices=cuda_visible_devices,
        base_env=dict(os.environ),
    )
    os.environ.update(updated)


@dataclass
class ResourceTelemetry:
    """Lightweight background hardware telemetry sampler (CPU, GPU, RAM, disk)."""

    output_path: Path
    root: Path
    interval_seconds: float = 5.0
    label: str = "pipeline"
    _stop: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _samples: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _started: float = field(default=0.0, init=False, repr=False)

    def _sample(self) -> dict[str, Any]:
        cpu_pct = 0.0
        ram_used = 0
        ram_total = 0
        try:
            import psutil  # type: ignore

            cpu_pct = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            ram_total = int(vm.total)
            ram_used = int(vm.total - vm.available)
        except Exception:
            ram_total, avail = detect_memory_bytes()
            ram_used = max(0, ram_total - avail)

        cgroup_usage = _read_first_int((
            Path("/sys/fs/cgroup/memory.current"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ))
        cgroup_limit = _read_first_int((
            Path("/sys/fs/cgroup/memory.max"),
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        ))
        if cgroup_usage is not None:
            ram_used = cgroup_usage
        if cgroup_limit is not None:
            ram_total = cgroup_limit

        disk_free = shutil.disk_usage(self.root).free if self.root.exists() else 0
        gpus = detect_gpus()
        return {
            "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_s": round(time.monotonic() - self._started, 2),
            "label": self.label,
            "cpu_pct": round(cpu_pct, 1),
            "ram_used_gib": round(ram_used / GIB, 3),
            "ram_total_gib": round(ram_total / GIB, 3),
            "disk_free_gib": round(disk_free / GIB, 2),
            "gpus": [
                {
                    "index": g.index,
                    "util_pct": round(g.utilization_gpu_pct, 1),
                    "mem_used_mib": max(0, g.memory_total_mib - g.memory_free_mib),
                    "mem_total_mib": g.memory_total_mib,
                }
                for g in gpus
            ],
        }

    def _run(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        # Prime psutil CPU counter so the first real sample is meaningful.
        try:
            import psutil  # type: ignore

            psutil.cpu_percent(interval=None)
        except Exception:
            pass
        while not self._stop.is_set():
            sample = self._sample()
            with self._lock:
                self._samples.append(sample)
            try:
                with self.output_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(sample) + "\n")
            except OSError:
                pass
            self._stop.wait(self.interval_seconds)

    def start(self) -> "ResourceTelemetry":
        self._started = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="resource-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds + 2.0)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {"samples": 0, "label": self.label}
        cpus = [s["cpu_pct"] for s in samples]
        rams = [s["ram_used_gib"] for s in samples]
        disks = [s["disk_free_gib"] for s in samples]
        gpu_ids = sorted({g["index"] for s in samples for g in s["gpus"]})
        gpu_summary: dict[str, Any] = {}
        for gid in gpu_ids:
            utils = [g["util_pct"] for s in samples for g in s["gpus"] if g["index"] == gid]
            mems = [g["mem_used_mib"] for s in samples for g in s["gpus"] if g["index"] == gid]
            if utils:
                gpu_summary[f"gpu_{gid}"] = {
                    "avg_util_pct": round(sum(utils) / len(utils), 2),
                    "peak_util_pct": round(max(utils), 2),
                    "avg_mem_used_mib": round(sum(mems) / len(mems), 1),
                    "peak_mem_used_mib": round(max(mems), 1),
                }
        return {
            "label": self.label,
            "samples": len(samples),
            "duration_seconds": round(samples[-1]["elapsed_s"], 2),
            "avg_cpu_pct": round(sum(cpus) / len(cpus), 2),
            "peak_cpu_pct": round(max(cpus), 2),
            "avg_ram_gib": round(sum(rams) / len(rams), 3),
            "peak_ram_gib": round(max(rams), 3),
            "ram_total_gib": samples[-1]["ram_total_gib"],
            "min_disk_free_gib": round(min(disks), 2),
            "gpus": gpu_summary,
            "telemetry_jsonl": str(self.output_path),
        }

    def __enter__(self) -> "ResourceTelemetry":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

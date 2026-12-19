#!/usr/bin/env python3
"""Run the Binance research pipeline in Kaggle with a memory guard.

This orchestrates the repository's existing Phase 1, Phase 2, and Phase 3
commands. It does not alter the research gates or send exchange orders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError as exc:  # pragma: no cover - dependency is listed in requirements.txt
    raise SystemExit("Missing psutil. Install project dependencies with: pip install -r requirements.txt") from exc


GIB = 1024**3
PHASE3_TERMINAL_STATUSES = {
    "ACCEPTED",
    "INTERRUPTED",
    "NOT_ACCEPTED_DEVELOPMENT_THRESHOLD_NOT_MET",
    "NOT_ACCEPTED_BUDGET_EXHAUSTED",
    "NOT_ACCEPTED_HOLDOUT_THRESHOLD_NOT_MET",
    "NOT_ACCEPTED_HOLDOUT_CONSUMED",
    "NOT_ACCEPTED_HOLDOUT_CONSUMED_CONFIGURATION_CHANGED",
    "NOT_ACCEPTED_HOLDOUT_CONSUMED_INCOMPLETE",
}


def _json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _process_tree_rss(pid: int) -> int:
    try:
        process = psutil.Process(pid)
        processes = [process, *process.children(recursive=True)]
    except (psutil.Error, OSError):
        return 0
    total = 0
    for item in processes:
        try:
            total += item.memory_info().rss
        except (psutil.Error, OSError):
            continue
    return total


def _cgroup_value(paths: tuple[Path, ...]) -> int | None:
    for path in paths:
        try:
            raw = path.read_text(encoding="ascii").strip()
        except OSError:
            continue
        if raw == "max":
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if 0 < value < 1 << 60:
            return value
    return None


def _container_memory_limit() -> int | None:
    return _cgroup_value((
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ))


def _container_memory_usage() -> int | None:
    return _cgroup_value((
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ))


def _notebook_and_stage_rss(stage_pid: int) -> int:
    # Include the Kaggle notebook kernel as well as the current pipeline stage.
    # Cgroup usage is preferred because it accounts for every process in the
    # notebook container and is the closest measurement to the actual limit.
    cgroup_usage = _container_memory_usage()
    if cgroup_usage is not None:
        return cgroup_usage

    total = _process_tree_rss(stage_pid)
    try:
        process = psutil.Process(os.getpid())
        while process.pid != 1:
            total += process.memory_info().rss
            parent = process.parent()
            if parent is None:
                break
            process = parent
    except (psutil.Error, OSError):
        pass
    return total


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _atomic_copy(source: Path, target: Path) -> None:
    temporary = target.with_name(target.name + ".tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _promote_accepted_model(root: Path, export_dir: Path, config_path: Path) -> bool:
    config = _json(config_path)
    summary_path = root / "reports/phase3/summary.json"
    summary = _json(summary_path)

    def clear_exports() -> None:
        for name in (
            "phase3_accepted_model.joblib",
            "phase3_model_bundle.zip",
            "frozen_development_candidate.json",
            "summary.json",
            "phase3_config.json",
            "acceptance.json",
            "SHA256SUMS.txt",
            "phase3_accepted_model.joblib.tmp",
            "frozen_development_candidate.json.tmp",
            "summary.json.tmp",
            "phase3_config.json.tmp",
            "acceptance.json.tmp",
            "SHA256SUMS.txt.tmp",
            "phase3_model_bundle.zip.tmp",
        ):
            (export_dir / name).unlink(missing_ok=True)

    if config is None or summary is None:
        clear_exports()
        print(f"No complete Phase 3 summary found at {summary_path}; no model was exported.", flush=True)
        return False

    acceptance = config.get("acceptance", {})
    development_roi = summary.get("development_average_daily_net_roi")
    holdout_roi = summary.get("holdout_average_daily_net_roi")
    development_gate = acceptance.get("development_average_daily_net_roi_min")
    holdout_gate = acceptance.get("holdout_average_daily_net_roi_min")
    valid = (
        summary.get("status") == "ACCEPTED"
        and summary.get("development_passed") is True
        and summary.get("holdout_passed") is True
        and summary.get("holdout_status") == "consumed_once_complete"
        and isinstance(summary.get("holdout_metrics"), dict)
        and summary["holdout_metrics"].get("status") == "complete"
        and isinstance(summary.get("candidate"), dict)
        and summary["candidate"].get("family") in {"xgboost", "random_forest"}
        and isinstance(development_roi, (int, float))
        and isinstance(holdout_roi, (int, float))
        and isinstance(development_gate, (int, float))
        and isinstance(holdout_gate, (int, float))
        and development_roi >= development_gate
        and holdout_roi >= holdout_gate
    )
    if not valid:
        clear_exports()
        print(
            "Phase 3 has not passed both configured gates; no downloadable model was exported. "
            f"Current status: {summary.get('status', 'unknown')}.",
            flush=True,
        )
        return False

    search_state = _json(root / "reports/phase3/search_status.json") or {}
    current_config_digest = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()
    if search_state.get("config_sha256") != current_config_digest or search_state.get("status") != "ACCEPTED":
        clear_exports()
        print("Acceptance summary does not match the current search configuration; no model was exported.", flush=True)
        return False

    frozen = summary.get("frozen_model")
    if not isinstance(frozen, dict):
        raise RuntimeError("Accepted summary is missing frozen_model metadata")
    artifact_path = _resolve(root, config["paths"]["model_directory"]) / "frozen_development_candidate.joblib"
    freeze_path = artifact_path.with_suffix(".json")
    freeze = _json(freeze_path)
    if not artifact_path.is_file() or freeze is None:
        raise RuntimeError("Accepted summary references a frozen model, but its artifact or metadata is missing")

    actual_digest = _sha256(artifact_path)
    expected_digest = frozen.get("artifact_sha256")
    holdout_digest = summary["holdout_metrics"].get("candidate_sha256")
    if actual_digest != expected_digest or freeze.get("artifact_sha256") != actual_digest or holdout_digest != actual_digest:
        raise RuntimeError("Frozen model SHA-256 does not match the development freeze and holdout record")

    export_dir.mkdir(parents=True, exist_ok=True)
    model_target = export_dir / "phase3_accepted_model.joblib"
    _atomic_copy(artifact_path, model_target)
    freeze_target = export_dir / "frozen_development_candidate.json"
    _atomic_copy(freeze_path, freeze_target)
    summary_target = export_dir / "summary.json"
    _atomic_copy(summary_path, summary_target)
    config_target = export_dir / "phase3_config.json"
    _atomic_copy(config_path, config_target)

    manifest = {
        "status": "ACCEPTED",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_file": model_target.name,
        "model_sha256": actual_digest,
        "candidate": summary.get("candidate"),
        "development_average_daily_net_roi": development_roi,
        "development_threshold": development_gate,
        "holdout_average_daily_net_roi": holdout_roi,
        "holdout_threshold": holdout_gate,
        "holdout_status": summary.get("holdout_status"),
    }
    manifest_path = export_dir / "acceptance.json"
    manifest_temp = manifest_path.with_name(manifest_path.name + ".tmp")
    manifest_temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(manifest_temp, manifest_path)

    checksum_names = [
        model_target.name,
        freeze_target.name,
        summary_target.name,
        config_target.name,
        manifest_path.name,
    ]
    checksum_path = export_dir / "SHA256SUMS.txt"
    checksum_temp = checksum_path.with_name(checksum_path.name + ".tmp")
    checksum_temp.write_text(
        "".join(f"{_sha256(export_dir / name)}  {name}\n" for name in checksum_names),
        encoding="utf-8",
    )
    os.replace(checksum_temp, checksum_path)
    zip_path = export_dir / "phase3_model_bundle.zip"
    temporary_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in [*checksum_names, "SHA256SUMS.txt"]:
            bundle.write(export_dir / name, arcname=name)
    temporary_zip.replace(zip_path)
    print(
        "Both acceptance gates passed. Downloadable files are ready in "
        f"{export_dir}: {model_target.name} and {zip_path.name}.",
        flush=True,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return True


class KaggleRunner:
    def __init__(self, root: Path, memory_limit_gib: float, max_runtime_hours: float | None):
        self.root = root
        configured_limit = int(memory_limit_gib * GIB)
        detected_limit = _container_memory_limit()
        self.effective_limit_bytes = min(configured_limit, detected_limit) if detected_limit else configured_limit
        self.limit_bytes = int(self.effective_limit_bytes * 0.90)
        self.max_runtime_seconds = max_runtime_hours * 3600 if max_runtime_hours else None
        self.started = time.monotonic()
        self.child: subprocess.Popen[bytes] | None = None
        self.stop_event = threading.Event()
        self.stop_reason: str | None = None
        self._old_handlers: dict[int, Any] = {}

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.stop_reason = f"received {signal.Signals(signum).name}"
        self.stop_event.set()
        if self.child and self.child.poll() is None:
            try:
                os.killpg(self.child.pid, signum)
            except ProcessLookupError:
                pass

    def install_signal_handlers(self) -> None:
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._old_handlers[signum] = signal.signal(signum, self._handle_signal)

    def restore_signal_handlers(self) -> None:
        for signum, handler in self._old_handlers.items():
            signal.signal(signum, handler)

    def run(self, command: list[str], stage: str) -> tuple[int, str | None]:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # The current research config intentionally keeps estimators single-job
        # for bounded, reproducible memory use. These also prevent BLAS oversubscription.
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[name] = "1"

        print(
            f"\n[{datetime.now(timezone.utc).isoformat()}] Starting {stage}: {' '.join(command)}\n"
            f"Memory guard: stop at 90% of {self.effective_limit_bytes / GIB:.2f} GiB "
            f"({self.limit_bytes / GIB:.2f} GiB RSS/container use).",
            flush=True,
        )
        self.child = subprocess.Popen(command, cwd=self.root, env=env, start_new_session=True)
        reason: str | None = None
        grace_deadline: float | None = None
        while self.child.poll() is None:
            now = time.monotonic()
            if self.stop_event.is_set():
                reason = self.stop_reason or "stop requested"
            elif self.max_runtime_seconds is not None and now - self.started >= self.max_runtime_seconds:
                reason = "notebook runtime guard reached"
            elif _notebook_and_stage_rss(self.child.pid) >= self.limit_bytes:
                reason = f"memory guard reached 90% of the effective {self.effective_limit_bytes / GIB:.2f} GiB limit"

            if reason and grace_deadline is None:
                print(f"{reason}; sending SIGTERM so the current stage can checkpoint.", file=sys.stderr, flush=True)
                try:
                    os.killpg(self.child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                grace_deadline = now + 180
            elif grace_deadline is not None and now >= grace_deadline and self.child.poll() is None:
                print("Checkpoint grace period expired; sending SIGKILL to stop further memory growth.", file=sys.stderr, flush=True)
                try:
                    os.killpg(self.child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                grace_deadline = now + 30

            if self.child.poll() is None:
                time.sleep(1)

        return int(self.child.returncode or 0), reason


def _phase_command(args: argparse.Namespace, root: Path, phase: str) -> list[str]:
    python = sys.executable
    if phase == "phase1":
        return [python, "-u", "phase1_binance.py", "acquire", "--root", str(root), "--concurrency", str(args.phase1_concurrency)]
    if phase == "phase2":
        return [python, "-u", "phase2_prepare.py", "run", "--root", str(root)]
    return [
        python,
        "-u",
        "phase3_research.py",
        "search-until-accepted",
        "--root",
        str(root),
        "--config",
        str(root / "phase3_config.json"),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="Cloned project directory")
    parser.add_argument("--phase", choices=("all", "phase1", "phase2", "phase3"), default="all")
    parser.add_argument("--phase1-concurrency", type=int, default=2, help="Binance archive download concurrency")
    parser.add_argument("--memory-limit-gib", type=float, default=20.0, help="Stop a child stage at 90%% of this RSS limit")
    parser.add_argument("--max-runtime-hours", type=float, default=None, help="Optional graceful stop deadline for the full run")
    parser.add_argument("--export-dir", type=Path, default=Path("/kaggle/working/phase3_download"))
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if not (root / "phase1_binance.py").is_file() or not (root / "phase3_config.json").is_file():
        parser.error(f"{root} does not look like the bot project root")
    if args.phase1_concurrency < 1 or args.phase1_concurrency > 16:
        parser.error("--phase1-concurrency must be between 1 and 16")
    if args.memory_limit_gib <= 0 or (args.max_runtime_hours is not None and args.max_runtime_hours <= 0):
        parser.error("memory limit and optional runtime must be positive")

    phases = ("phase1", "phase2", "phase3") if args.phase == "all" else (args.phase,)
    runner = KaggleRunner(root, args.memory_limit_gib, args.max_runtime_hours)
    runner.install_signal_handlers()
    try:
        for phase in phases:
            command = _phase_command(args, root, phase)
            return_code, stop_reason = runner.run(command, phase)
            if stop_reason:
                print(
                    f"Run stopped safely during {phase}: {stop_reason}. Durable project checkpoints remain under {root / 'reports'}.",
                    flush=True,
                )
                if phase == "phase3":
                    _promote_accepted_model(root, args.export_dir.resolve(), root / "phase3_config.json")
                return 0

            if phase != "phase3" and return_code != 0:
                print(f"{phase} stopped with exit code {return_code}; later phases were not started.", file=sys.stderr, flush=True)
                return return_code

            if phase == "phase3":
                _promote_accepted_model(root, args.export_dir.resolve(), root / "phase3_config.json")
                state = _json(root / "reports/phase3/search_status.json") or {}
                summary = _json(root / "reports/phase3/summary.json") or {}
                status = summary.get("status") or state.get("status", "unknown")
                if status in PHASE3_TERMINAL_STATUSES:
                    return 0
                if return_code != 0:
                    print(f"Phase 3 stopped with exit code {return_code}; status={status}.", file=sys.stderr, flush=True)
                    return return_code
                return 0

        return 0
    finally:
        runner.restore_signal_handlers()


if __name__ == "__main__":
    raise SystemExit(main())

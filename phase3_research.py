#!/usr/bin/env python3
"""Single-command local Phase 3 model research; never sends exchange orders."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phase2_prepare import FEATURE_COLUMNS, iter_development_partitions
from phase3.compute import ComputePlan, detect_hardware
from phase3.config import IncompleteConfiguration, load_config, validate_config
from phase3.experiments import ExperimentStore
from phase3.interrupts import GracefulTermination, install_termination_handlers, requested_signal
from phase3.labels import build_excursion_labels
from phase3.models import ModelBundle, _dependencies
from phase3.runner import Phase2NotReady, RetryableResearchError, ensure_phase2_complete, run_research


def _resolve(root: Path, path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else root / path


def _status_path(root: Path, config: dict[str, Any]) -> Path:
    return _resolve(root, config.get("paths", {}).get("output_directory", "reports/phase3")) / "configuration_status.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _config_status(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    missing = validate_config(config, require_complete=False)
    payload = {
        "status": "configuration_incomplete" if missing else "configuration_complete",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "missing_required_settings": missing,
        "holdout_accessed": False,
        "note": "Fill required strategy, execution-cost, leverage, and exchange-rule settings before running research." if missing else "Configuration values passed Phase 3 validation.",
    }
    _write_json(_status_path(root, config), payload)
    return payload


def _command_config(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    root = Path(args.root).resolve()
    config = load_config(_resolve(root, args.config))
    return root, config


def config_check(args: argparse.Namespace) -> int:
    root, config = _command_config(args)
    try:
        payload = _config_status(root, config)
    except ValueError as exc:
        payload = {"status": "configuration_invalid", "error": str(exc), "holdout_accessed": False}
        _write_json(_status_path(root, config), payload)
        print(json.dumps(payload, indent=2))
        return 2
    print(json.dumps(payload, indent=2))
    return 2 if payload["missing_required_settings"] else 0


def _build_compute_plan(args: argparse.Namespace, root: Path) -> ComputePlan | None:
    auto = bool(getattr(args, "auto_hardware", False))
    workers = getattr(args, "workers", None)
    gpus_arg = getattr(args, "gpus", None)
    cleanup = getattr(args, "cleanup_fragments", None)
    no_ram_cache = bool(getattr(args, "no_ram_cache", False))
    mem_limit = getattr(args, "memory_limit_gib", None)
    if not auto and workers is None and gpus_arg is None and not cleanup and not no_ram_cache:
        return None
    hw = detect_hardware(root)
    gpu_indices: tuple[int, ...] | None = None
    if gpus_arg is not None:
        raw = str(gpus_arg).strip().lower()
        if raw in {"", "none", "cpu"}:
            gpu_indices = ()
        elif raw == "auto":
            gpu_indices = None
        else:
            gpu_indices = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    return ComputePlan.from_hardware(
        hw,
        memory_limit_gib=mem_limit,
        phase3_workers=workers,
        gpu_indices=gpu_indices,
        cleanup_fragments=True if cleanup else None,
        ram_cache=not no_ram_cache,
    )


def run_command(args: argparse.Namespace) -> int:
    root, config = _command_config(args)
    try:
        status = _config_status(root, config)
    except ValueError as exc:
        payload = {"status": "configuration_invalid", "error": str(exc), "holdout_accessed": False}
        _write_json(_status_path(root, config), payload)
        print(json.dumps(payload, indent=2))
        return 2
    if status["missing_required_settings"]:
        print(json.dumps(status, indent=2))
        return 2
    compute_plan = _build_compute_plan(args, root)
    if compute_plan is not None:
        output_dir = _resolve(root, config["paths"]["output_directory"])
        _write_json(output_dir / "compute_plan.json", compute_plan.to_dict())
    try:
        result = run_research(root, config, compute_plan=compute_plan)
    except Phase2NotReady as exc:
        payload = {"status": "NOT_READY_PHASE2", "error": str(exc), "holdout_accessed": False}
        _write_json(_status_path(root, config), payload)
        print(json.dumps(payload, indent=2))
        return 3
    except IncompleteConfiguration as exc:
        payload = {"status": "configuration_incomplete", "missing_required_settings": exc.missing, "holdout_accessed": False}
        _write_json(_status_path(root, config), payload)
        print(json.dumps(payload, indent=2))
        return 2
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("status") == "ACCEPTED" else 1


def _random_search_candidates(seed: int) -> list[dict[str, Any]]:
    """Generate a reproducible CPU-sized batch; only model parameters vary."""
    rng = random.Random(seed)
    xgboost_candidates = []
    for _ in range(2):
        xgboost_candidates.append({
            "family": "xgboost",
            "n_estimators": rng.choice([60, 90, 120, 160, 220]),
            "max_depth": rng.randint(2, 7),
            "learning_rate": round(math.exp(rng.uniform(math.log(0.01), math.log(0.2))), 6),
            "subsample": round(rng.uniform(0.65, 1.0), 4),
            "colsample_bytree": round(rng.uniform(0.55, 1.0), 4),
            "reg_lambda": round(math.exp(rng.uniform(math.log(0.1), math.log(20.0))), 5),
        })
    forest_candidates = []
    for _ in range(2):
        forest_candidates.append({
            "family": "random_forest",
            "n_estimators": rng.choice([48, 64, 96, 128, 192]),
            "max_depth": rng.choice([3, 4, 6, 8, 10, None]),
            "min_samples_leaf": rng.choice([5, 10, 25, 50, 100, 150]),
        })
    # Keep the baseline in each comparison batch, but never accept it as the
    # final search candidate; the stop criterion requires XGBoost or RF.
    return [*xgboost_candidates, *forest_candidates, {"family": "baseline"}]


def _development_search_action(result: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Choose whether to continue development search, block, or leave the search loop."""
    if result.get("status") not in {
        "NOT_ACCEPTED_DEVELOPMENT_THRESHOLD_NOT_MET",
        "NOT_ACCEPTED_BUDGET_EXHAUSTED",
    }:
        return "stop", []
    completed_ml = [
        item for item in result.get("candidate_results", [])
        if item.get("status") == "complete" and item.get("family") in {"xgboost", "random_forest"}
    ]
    return ("continue", completed_ml) if completed_ml else ("blocked", [])


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str, sort_keys=True) + "\n")
        handle.flush()


def search_until_accepted(args: argparse.Namespace) -> int:
    """Search development folds without a trial/time cap; test November once."""
    install_termination_handlers()
    root, config = _command_config(args)
    try:
        config_status = _config_status(root, config)
    except ValueError as exc:
        payload = {"status": "configuration_invalid", "error": str(exc), "holdout_accessed": False}
        _write_json(_status_path(root, config), payload)
        print(json.dumps(payload, indent=2))
        return 2
    if config_status["missing_required_settings"]:
        print(json.dumps(config_status, indent=2))
        return 2
    try:
        phase2 = ensure_phase2_complete(root)
    except (Phase2NotReady, FileNotFoundError, ValueError) as exc:
        payload = {"status": "NOT_READY_PHASE2", "error": str(exc), "holdout_accessed": False}
        _write_json(_status_path(root, config), payload)
        print(json.dumps(payload, indent=2))
        return 3
    try:
        _dependencies()
    except (ImportError, RuntimeError) as exc:
        payload = {
            "status": "NOT_READY_DEPENDENCIES",
            "error": str(exc),
            "install_command": ".venv/bin/python -m pip install -r requirements.txt",
            "holdout_accessed": False,
        }
        _write_json(_status_path(root, config), payload)
        print(json.dumps(payload, indent=2))
        return 5

    output_dir = _resolve(root, config["paths"]["output_directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    compute_plan = _build_compute_plan(args, root)
    if compute_plan is not None:
        _write_json(output_dir / "compute_plan.json", compute_plan.to_dict())
        print(
            "Compute plan: "
            f"cpus={compute_plan.hardware.cpu_count}, "
            f"gpus={list(compute_plan.phase3_gpu_indices)} (xgb_cuda={compute_plan.hardware.xgboost_cuda}), "
            f"phase3_workers={compute_plan.phase3_total_workers} (cpu_slots={compute_plan.phase3_cpu_workers}), "
            f"threads_per_worker={compute_plan.threads_per_worker}, "
            f"eval_batch_size={compute_plan.eval_batch_size}, "
            f"cleanup_fragments={compute_plan.cleanup_fragments}",
            flush=True,
        )
    lock_path = output_dir / "continuous_search.lock"
    lock_handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another continuous search holds {lock_path}", file=sys.stderr)
            return 4
        except ImportError:
            print("Continuous search locking requires fcntl on this local Linux/macOS runner", file=sys.stderr)
            return 4

        state_path = output_dir / "search_status.json"
        progress_path = output_dir / "search_progress.jsonl"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
        config_digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
        same_config = state.get("config_sha256") in (None, config_digest)
        if state.get("status") == "ACCEPTED" and same_config:
            print(json.dumps(state, indent=2))
            return 0
        iteration = int(state.get("next_iteration", 0)) if same_config else 0
        # Older versions advanced the counter even when every candidate had
        # failed before producing metrics. Retry that same candidate batch
        # after the underlying issue is fixed instead of skipping to a random
        # batch on the next launch.
        if same_config and state.get("status") == "BLOCKED_CANDIDATES_FAILED":
            last_iteration = state.get("last_iteration") or {}
            iteration = int(last_iteration.get("iteration", iteration))
        if same_config and state.get("status") == "INTERRUPTED":
            for stale_key in ("termination_signal", "interrupted_at_utc", "error", "finished_at_utc"):
                state.pop(stale_key, None)
        state = {
            **state,
            "status": "SEARCHING",
            "config_sha256": config_digest,
            "started_at_utc": state.get("started_at_utc", datetime.now(timezone.utc).isoformat()),
            "next_iteration": iteration,
            "acceptance_thresholds": config["acceptance"],
            "holdout_policy": "November is opened once, only after a development-passing ML candidate is frozen.",
            "stop_policy": "Stops on acceptance, a terminal blocker/consumed holdout, or a handled stop signal; durable folds and symbol caches resume on restart.",
        }
        _write_json(state_path, state)

        def record_runtime_progress(update: dict[str, Any]) -> None:
            state.update(update)
            state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            if state.get("current_fold"):
                fold = state["current_fold"]
                state["checkpoint_location"] = str(
                    output_dir / "cache" / f"development-{fold}-{config['data']['timeframe']}-h{config['strategy']['prediction_horizon_bars']}.progress.json"
                )
            _write_json(state_path, state)

        # A consumed test cannot be reused to retry candidates. Report the
        # stored result and require a fresh unseen period for another search.
        db_path = _resolve(root, config["paths"]["experiment_database"])
        if db_path.is_file():
            with ExperimentStore(db_path) as store:
                holdout_state = store.holdout_state()
            if holdout_state and holdout_state.get("status") != "consuming":
                prior_summary = output_dir / "summary.json"
                old_summary = json.loads(prior_summary.read_text(encoding="utf-8")) if prior_summary.is_file() else None
                payload = old_summary if same_config and old_summary is not None else {
                    "status": "NOT_ACCEPTED_HOLDOUT_CONSUMED_CONFIGURATION_CHANGED" if not same_config else "NOT_ACCEPTED_HOLDOUT_CONSUMED",
                    "holdout_status": holdout_state["status"],
                    "previous_summary": old_summary,
                    "note": "Use a fresh unseen holdout period for another independent acceptance test.",
                }
                state.update({"status": payload.get("status", "NOT_ACCEPTED_HOLDOUT_CONSUMED"), "holdout_status": holdout_state["status"], "finished_at_utc": datetime.now(timezone.utc).isoformat()})
                _write_json(state_path, state)
                print(json.dumps(payload, indent=2, default=str))
                return 0 if payload.get("status") == "ACCEPTED" else 1

        try:
            while True:
                iteration_seed = int(config["resources"]["random_seed"]) + iteration * 104_729
                batch = config["model_candidates"] if iteration == 0 else _random_search_candidates(iteration_seed)
                batch_config = copy.deepcopy(config)
                batch_config["model_candidates"] = batch
                batch_config["resources"]["max_trials"] = len(batch)
                state.update({"status": "SEARCHING", "current_iteration": iteration, "next_iteration": iteration, "recovery_attempt": 0})
                _write_json(state_path, state)
                started = datetime.now(timezone.utc).isoformat()
                print(
                    f"[{started}] Search iteration {iteration + 1} started with {len(batch)} candidates; "
                    "development data only until the 30% gate passes.",
                    flush=True,
                )
                recovery_attempt = 0
                while True:
                    try:
                        result = run_research(
                            root,
                            batch_config,
                            ignore_runtime_budget=True,
                            require_ml_candidate=True,
                            progress_callback=record_runtime_progress,
                            search_iteration=iteration,
                            compute_plan=compute_plan,
                        )
                        break
                    except RetryableResearchError as exc:
                        recovery_attempt += 1
                        original_error = f"{type(exc).__name__}: {exc}"
                        recovery = {
                            "status": "RECOVERING", "iteration": iteration,
                            "attempt": recovery_attempt, "error": original_error,
                            "recovery_applied": "retry from durable symbol, fold, and candidate checkpoints",
                            "at_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        _append_jsonl(progress_path, recovery)
                        if recovery_attempt > 3:
                            state.update({
                                "status": "BLOCKED_RECOVERY_LIMIT", "error": original_error,
                                "recovery_attempts": recovery_attempt - 1,
                                "last_recovery": recovery,
                                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                            })
                            _write_json(state_path, state)
                            print(json.dumps(state, indent=2, default=str), file=sys.stderr, flush=True)
                            return 1
                        delay = (10, 30, 90)[recovery_attempt - 1]
                        state.update({
                            "status": "RECOVERING", "recovery_attempt": recovery_attempt,
                            "last_error": original_error, "last_recovery": recovery,
                            "resume_after_seconds": delay,
                        })
                        _write_json(state_path, state)
                        print(
                            f"Transient research failure ({original_error}); preserving checkpoints and retrying in {delay}s "
                            f"(attempt {recovery_attempt}/3).",
                            file=sys.stderr, flush=True,
                        )
                        time.sleep(delay)
                record = {
                    "iteration": iteration,
                    "started_at_utc": started,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "seed": iteration_seed,
                    "candidate_count": len(batch),
                    "candidates": batch,
                    "status": result.get("status"),
                    "development_average_daily_net_roi": result.get("development_average_daily_net_roi"),
                    "holdout_average_daily_net_roi": result.get("holdout_average_daily_net_roi"),
                    "holdout_status": result.get("holdout_status"),
                    "candidate_failures": [
                        {
                            "candidate_index": candidate_result.get("candidate_index"),
                            "family": candidate_result.get("family"),
                            "fold_failures": [
                                {
                                    "fold_month": fold.get("fold_month"),
                                    "reason": fold.get("reason"),
                                }
                                for fold in candidate_result.get("fold_metrics", [])
                                if fold.get("status") == "failed"
                            ],
                        }
                        for candidate_result in result.get("candidate_results", [])
                        if candidate_result.get("status") == "failed"
                    ],
                }
                _append_jsonl(progress_path, record)
                print(json.dumps(record, default=str), flush=True)
                iteration += 1
                state.update({"next_iteration": iteration, "last_iteration": record})

                development_action, completed_ml = _development_search_action(result)
                if development_action in {"continue", "blocked"}:
                    if development_action == "blocked":
                        state.update({
                            "status": "BLOCKED_CANDIDATES_FAILED",
                            "next_iteration": record["iteration"],
                            "last_iteration": record,
                            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                            "error": "Every ML candidate failed before completing a development fold; no ROI was measured.",
                        })
                        _write_json(state_path, state)
                        print(
                            "No ML candidate completed a development fold; "
                            "no ROI was measured. Fix the reported fold error and rerun; "
                            "the same candidate batch will be retried.",
                            file=sys.stderr,
                            flush=True,
                        )
                        return 1
                    state["status"] = "SEARCHING"
                    _write_json(state_path, state)
                    continue

                if result.get("status") == "NOT_ACCEPTED_HOLDOUT_THRESHOLD_NOT_MET":
                    print(
                        "The frozen candidate passed development but failed the one-use November holdout. "
                        "Stopping without tuning against or retrying the same test data; a fresh unseen test period is required.",
                        file=sys.stderr,
                        flush=True,
                    )

                state.update({
                    "status": result.get("status", "STOPPED"),
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "final_summary": str(output_dir / "summary.json"),
                })
                _write_json(state_path, state)
                return 0 if result.get("status") == "ACCEPTED" else 1
        except GracefulTermination as exc:
            signum = requested_signal() or signal.SIGTERM
            return_code = 130 if signum == signal.SIGINT else 128 + signum
            state.update({
                "status": "INTERRUPTED",
                "next_iteration": iteration,
                "current_iteration": iteration,
                "termination_signal": signal.Signals(signum).name,
                "checkpoint_location": state.get("checkpoint_location", str(output_dir / "cache")),
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
                "note": "Completed symbols, folds, and candidates are retained. Restart the persistent service or rerun the search command to resume.",
            })
            _write_json(state_path, state)
            _append_jsonl(progress_path, {
                "status": "INTERRUPTED", "iteration": iteration,
                "signal": signal.Signals(signum).name,
                "checkpoint_location": state["checkpoint_location"],
                "at_utc": state["finished_at_utc"],
            })
            print(
                f"Search interrupted by {signal.Signals(signum).name}; durable checkpoints are saved at {state['checkpoint_location']}.",
                file=sys.stderr, flush=True,
            )
            return return_code
        except KeyboardInterrupt:
            state.update({
                "status": "INTERRUPTED", "next_iteration": iteration,
                "current_iteration": iteration,
                "termination_signal": "SIGINT",
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "note": "Completed fold checkpoints are retained. Rerun the same command to resume.",
            })
            _write_json(state_path, state)
            _append_jsonl(progress_path, {"status": "INTERRUPTED", "iteration": iteration, "signal": "SIGINT", "at_utc": state["finished_at_utc"]})
            return 130
    finally:
        lock_handle.close()


def status_command(args: argparse.Namespace) -> int:
    root, config = _command_config(args)
    output = _resolve(root, config.get("paths", {}).get("output_directory", "reports/phase3"))
    result: dict[str, Any] = {"phase2": "not_ready", "phase3_summary": None, "configuration": None, "holdout_latch": None}
    try:
        phase2 = ensure_phase2_complete(root)
        result["phase2"] = {"status": phase2.get("status"), "pending": phase2.get("pending_source_partitions"), "failed": phase2.get("failed_source_partitions")}
    except (Phase2NotReady, FileNotFoundError, ValueError) as exc:
        result["phase2"] = {"status": "not_ready", "reason": str(exc)}
    summary_path = output / "summary.json"
    config_path = output / "configuration_status.json"
    if summary_path.is_file():
        result["phase3_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    if config_path.is_file():
        result["configuration"] = json.loads(config_path.read_text(encoding="utf-8"))
    search_status_path = output / "search_status.json"
    if search_status_path.is_file():
        search_state = json.loads(search_status_path.read_text(encoding="utf-8"))
        current_config_digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
        configuration_matches = search_state.get("config_sha256") in (None, current_config_digest)
        search_state["configuration_matches_current_config"] = configuration_matches
        if not configuration_matches:
            search_state["next_run_iteration"] = 0
            search_state["stale_state_note"] = (
                "The current config changed since this recorded search. A new run starts from the configured candidate batch."
            )
        result["continuous_search"] = search_state
    db_path = _resolve(root, config.get("paths", {}).get("experiment_database", "reports/phase3/experiments.sqlite"))
    if db_path.is_file():
        with ExperimentStore(db_path) as store:
            result["holdout_latch"] = store.holdout_state()
    print(json.dumps(result, indent=2, default=str))
    return 0


def _round_trip_cost(config: dict[str, Any]) -> float:
    minutes_per_bar = 1 if config["data"]["timeframe"] == "1m" else 15
    horizon_minutes = int(config["strategy"]["prediction_horizon_bars"]) * minutes_per_bar
    costs = config["costs"]
    per_side = float(costs["taker_fee_rate_per_side"]) + float(costs["slippage_bps_per_side"]) / 10_000
    funding = abs(float(costs["funding_rate_per_8h_assumption"])) * horizon_minutes / 480
    return 2 * per_side + funding


def smoke_test(args: argparse.Namespace) -> int:
    root, config = _command_config(args)
    status = _config_status(root, config)
    if status["missing_required_settings"]:
        print(json.dumps(status, indent=2))
        return 2
    try:
        phase2 = ensure_phase2_complete(root)
    except Phase2NotReady as exc:
        payload = {"status": "NOT_RUN_PHASE2_NOT_READY", "reason": str(exc), "holdout_accessed": False}
        _write_json(_resolve(root, config["paths"]["output_directory"]) / "smoke_test.json", payload)
        print(json.dumps(payload, indent=2))
        return 3

    dataset = "features_1m" if config["data"]["timeframe"] == "1m" else "features_15m"
    required_families = ("xgboost", "random_forest", "baseline")
    candidates = {family: next(item for item in config["model_candidates"] if item["family"] == family) for family in required_families}
    started = datetime.now(timezone.utc).isoformat()
    output_dir = _resolve(root, config["paths"]["output_directory"])
    result: dict[str, Any] = {"status": "failed", "started_at_utc": started, "split": "DEVELOPMENT", "holdout_accessed": False, "phase2_summary_status": phase2.get("status")}
    try:
        chosen: tuple[str, pd.DataFrame] | None = None
        for frame in iter_development_partitions(dataset, root=root):
            if frame.empty:
                continue
            if config["data"]["timeframe"] == "1m" and "is_valid_source_record" in frame:
                frame = frame.loc[frame["is_valid_source_record"].fillna(False).astype(bool)].copy()
            elif config["data"]["timeframe"] == "15m" and {"is_complete", "is_valid_ohlcv"}.issubset(frame.columns):
                frame = frame.loc[frame["is_complete"].fillna(False).astype(bool) & frame["is_valid_ohlcv"].fillna(False).astype(bool)].copy()
            if frame.empty:
                continue
            label = build_excursion_labels(
                frame,
                horizon_bars=int(config["strategy"]["prediction_horizon_bars"]),
                interval_ms=60_000 if config["data"]["timeframe"] == "1m" else 900_000,
                minimum_directional_return=float(config["strategy"]["minimum_directional_return"]),
                round_trip_cost_fraction=_round_trip_cost(config),
            )
            if len(label) >= 100 and label["target_direction"].ne(0).sum() >= 4:
                chosen = (str(label["symbol"].iloc[0]), label)
                break
        if chosen is None:
            raise RuntimeError("No complete June–October development partition had enough labeled examples for a smoke fit")
        symbol, labeled = chosen
        labeled = labeled.sort_values("open_time_ms", kind="stable").reset_index(drop=True)
        split_index = int(len(labeled) * 0.8)
        validation_start = int(labeled.loc[split_index, "open_time_ms"])
        train = labeled.iloc[:split_index].loc[labeled.iloc[:split_index]["label_end_time_ms"] < validation_start].copy()
        validation = labeled.iloc[split_index:].copy()
        maximum_rows = int(config["resources"]["max_rows_per_fold"])
        if len(train) > maximum_rows:
            train = train.iloc[np.linspace(0, len(train) - 1, maximum_rows, dtype=np.int64)]
        model_results: dict[str, Any] = {}
        for family, candidate in candidates.items():
            params = {key: value for key, value in candidate.items() if key != "family"}
            model = ModelBundle(family=family, params={**params, "random_state": config["resources"]["random_seed"]}).fit(train)
            predictions = model.predict(validation, opportunity_threshold=float(config["strategy"]["opportunity_probability_threshold"]))
            model_results[family] = {
                "training_rows": len(train), "validation_rows": len(validation),
                "predictions": len(predictions), "predicted_opportunities": int(predictions["direction"].ne(0).sum()),
                "all_probabilities_finite": bool(np.isfinite(predictions["opportunity_probability"]).all()),
            }
        result.update({"status": "passed", "symbol": symbol, "partition_rows": len(labeled), "models": model_results})
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(output_dir / "smoke_test.json", result)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["status"] == "passed" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, handler, help_text in (
        ("run", run_command, "Run finite development research, freeze, and one holdout evaluation"),
        ("search-until-accepted", search_until_accepted, "Search development trials without a trial/time cap; evaluate November once"),
        ("config-check", config_check, "Validate settings without loading market data"),
        ("status", status_command, "Show Phase 2, Phase 3, and holdout-latch status"),
        ("smoke-test", smoke_test, "Fit and predict on one prepared development partition only"),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("--root", default=".", help="Project root (default: current directory)")
        sub.add_argument("--config", default="phase3_config.json", help="Editable Phase 3 JSON configuration")
        if name in {"run", "search-until-accepted"}:
            sub.add_argument("--auto-hardware", action="store_true", help="Auto-detect CPUs, GPUs, and RAM for parallel execution")
            sub.add_argument("--workers", type=int, default=None, help="Override total concurrent Phase 3 (candidate, fold) workers")
            sub.add_argument("--gpus", default=None, help="GPU indices for XGBoost (e.g. 'auto', '0,1', or 'cpu')")
            sub.add_argument("--memory-limit-gib", type=float, default=None, help="Optional RAM budget cap in GiB")
            sub.add_argument("--cleanup-fragments", action="store_true", help="Delete redundant symbol fragments after merged fold parquet commit")
            sub.add_argument("--no-ram-cache", action="store_true", help="Disable in-memory caching of compact bar/train arrays")
        sub.set_defaults(handler=handler)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"phase3: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

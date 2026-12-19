"""Spawn-safe worker entry points for parallel Phase 3 execution.

Keeping worker functions in a lightweight top-level module guarantees clean
pickling under ``multiprocessing.get_context('spawn')`` on Linux/Kaggle CUDA
runtimes without risking fork-after-CUDA or fork-after-OpenMP deadlocks.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .compute import apply_thread_env
from .interrupts import install_termination_handlers


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temp, path)


def build_symbol_fragment_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Process one symbol's complete partition sequence into train/eval Parquet fragments."""
    apply_thread_env(int(task.get("num_threads", 1)))
    from phase3.runner import _labeled_symbols, _utc_ms
    from phase3.walkforward import chronological_training_mask, chronological_validation_mask
    from phase2_prepare import FEATURE_COLUMNS

    root = Path(task["root"])
    config = task["config"]
    split = str(task["split"])
    symbol = str(task["symbol"])
    fold_month = task["fold_month"]
    fingerprint = str(task["fingerprint"])
    stride = int(task["stride"])
    fold_start_ms = task["fold_start_ms"]
    fold_end_ms = task["fold_end_ms"]
    horizon_ms = int(task["horizon_ms"])
    dev_end_ms = int(task["dev_end_ms"])
    holdout_end_ms = int(task["holdout_end_ms"])
    holdout_start_ms = int(task["holdout_start_ms"])
    source_partitions = int(task["source_partitions"])
    train_path = Path(task["train_path"])
    eval_path = Path(task["eval_path"])
    marker_path = Path(task["marker_path"])

    train_temp = Path(str(train_path) + ".tmp")
    eval_temp = Path(str(eval_path) + ".tmp")
    train_temp.unlink(missing_ok=True)
    eval_temp.unlink(missing_ok=True)

    train_writer: pq.ParquetWriter | None = None
    eval_writer: pq.ParquetWriter | None = None
    train_rows = 0
    eval_rows = 0
    labeled_rows = 0
    train_seen = 0
    eval_cols = [*FEATURE_COLUMNS, "symbol", "open_time_ms", "close_time_ms", "feature_time_utc"]
    offset = int.from_bytes(hashlib.sha256(symbol.encode()).digest()[:4], "big") % stride

    started = time.perf_counter()
    try:
        for _sym, labeled in _labeled_symbols(root, config, split, symbols=[symbol]):
            labeled_rows += len(labeled)
            times = pd.to_numeric(labeled["open_time_ms"], errors="coerce")
            label_end = pd.to_numeric(labeled["label_end_time_ms"], errors="coerce")
            if split == "DEVELOPMENT":
                end_limit = fold_start_ms if fold_month else dev_end_ms
                train_mask = chronological_training_mask(times, label_end, int(end_limit))
                train = labeled.loc[train_mask]
                if not train.empty:
                    positions = np.arange(len(train), dtype=np.int64)
                    selected = ((train_seen + positions - offset) % stride) == 0
                    train_seen += len(train)
                    chosen_idx = np.flatnonzero(selected)
                    if len(chosen_idx):
                        train_sel = train.iloc[chosen_idx]
                        train_rows += len(train_sel)
                        table = pa.Table.from_pandas(train_sel, preserve_index=False)
                        if train_writer is None:
                            train_writer = pq.ParquetWriter(train_temp, table.schema, compression="zstd")
                        train_writer.write_table(table, row_group_size=50_000)
                if fold_month and fold_end_ms is not None:
                    val_mask = chronological_validation_mask(
                        times, label_end,
                        validation_start_ms=fold_start_ms,
                        validation_end_ms=fold_end_ms,
                    ) & (times < fold_end_ms - horizon_ms)
                    val = labeled.loc[val_mask, eval_cols]
                    if not val.empty:
                        eval_rows += len(val)
                        table = pa.Table.from_pandas(val, preserve_index=False)
                        if eval_writer is None:
                            eval_writer = pq.ParquetWriter(eval_temp, table.schema, compression="zstd")
                        eval_writer.write_table(table, row_group_size=50_000)
            else:
                val_mask = chronological_validation_mask(
                    times, label_end,
                    validation_start_ms=holdout_start_ms,
                    validation_end_ms=holdout_end_ms,
                ) & (times < holdout_end_ms - horizon_ms)
                val = labeled.loc[val_mask, eval_cols]
                if not val.empty:
                    eval_rows += len(val)
                    table = pa.Table.from_pandas(val, preserve_index=False)
                    if eval_writer is None:
                        eval_writer = pq.ParquetWriter(eval_temp, table.schema, compression="zstd")
                    eval_writer.write_table(table, row_group_size=50_000)

        if train_writer is not None:
            train_writer.close()
            train_writer = None
            os.replace(train_temp, train_path)
        else:
            train_path.unlink(missing_ok=True)
        if eval_writer is not None:
            eval_writer.close()
            eval_writer = None
            os.replace(eval_temp, eval_path)
        else:
            eval_path.unlink(missing_ok=True)

        saved = {
            "status": "complete",
            "fingerprint": fingerprint,
            "symbol": symbol,
            "training_rows": train_rows,
            "evaluation_rows": eval_rows,
            "labeled_rows_seen": labeled_rows,
            "source_partitions": source_partitions,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        _write_json_atomic(marker_path, saved)
        return saved
    except Exception:
        if train_writer is not None:
            train_writer.close()
        if eval_writer is not None:
            eval_writer.close()
        train_temp.unlink(missing_ok=True)
        eval_temp.unlink(missing_ok=True)
        raise


def run_trial_fold_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one independent development (candidate, fold) job in an isolated process.

    Never writes to the shared ExperimentStore SQLite database; writes durable
    per-trial CSV artifacts atomically and returns metrics to the coordinator.
    """
    install_termination_handlers()
    num_threads = int(task.get("num_threads", 1))
    gpu_id = task.get("gpu_id")
    cuda_vis = str(gpu_id) if gpu_id is not None else None
    apply_thread_env(num_threads, cuda_visible_devices=cuda_vis)

    from phase3.models import ModelBundle
    from phase3.runner import (
        MinuteBarCache,
        _evaluate_portfolio,
        _fold_bounds,
        _signals_for_model,
    )

    root = Path(task["root"])
    config = task["config"]
    candidate = task["candidate"]
    candidate_index = int(task["candidate_index"])
    fold_month = str(task["fold_month"])
    trial_id = str(task["trial_id"])
    train_path = Path(task["train_path"])
    eval_path = Path(task["eval_path"])
    cache_info = task["cache_info"]
    trial_dir = Path(task["trial_dir"])
    batch_size = int(task.get("eval_batch_size", 50_000))
    ram_cache_max_symbols = int(task.get("ram_cache_max_symbols", 1024))
    estimator_n_jobs = int(task.get("estimator_n_jobs", 1))

    family = str(candidate["family"])
    params = {key: value for key, value in candidate.items() if key != "family"}
    # Inside a worker with CUDA_VISIBLE_DEVICES=<gpu_id>, the assigned GPU is always device 0.
    device = "cuda:0" if (gpu_id is not None and family == "xgboost") else "cpu"
    worker_started = time.perf_counter()

    try:
        t0 = time.perf_counter()
        training = pd.read_parquet(train_path)
        if training.empty:
            raise ValueError(f"No development training rows remain before {fold_month}")
        t_load = time.perf_counter() - t0

        t1 = time.perf_counter()
        model = ModelBundle(
            family=family,
            params={**params, "random_state": config["resources"]["random_seed"]},
            device=device,
            n_jobs=1 if device.startswith("cuda") else estimator_n_jobs,
        ).fit(training)
        t_fit = time.perf_counter() - t1

        t2 = time.perf_counter()
        with _signals_for_model(model, eval_path, config, batch_size=batch_size) as signals:
            t_predict = time.perf_counter() - t2
            signal_count = len(signals)
            t3 = time.perf_counter()
            period_start, period_end = _fold_bounds(fold_month)
            bar_cache = MinuteBarCache(root, split="DEVELOPMENT", cache_limit=ram_cache_max_symbols)
            metrics, trades, audit, curve = _evaluate_portfolio(
                root,
                config,
                signals,
                split="DEVELOPMENT",
                start_utc=period_start,
                end_utc=period_end,
                bar_cache=bar_cache,
            )
            t_sim = time.perf_counter() - t3

        metrics.update({
            "fold_month": fold_month,
            "model_family": family,
            "params": params,
            "training_rows": len(training),
            "evaluation_rows": cache_info["evaluation_rows"],
            "training_stride": cache_info["training_stride"],
            "status": "complete",
            "compute": {
                "device": device,
                "physical_gpu_id": gpu_id,
                "estimator_n_jobs": 1 if device.startswith("cuda") else estimator_n_jobs,
                "num_threads": num_threads,
                "eval_batch_size": batch_size,
                "signal_count": signal_count,
                "load_seconds": round(t_load, 3),
                "fit_seconds": round(t_fit, 3),
                "predict_seconds": round(t_predict, 3),
                "simulate_seconds": round(t_sim, 3),
                "total_seconds": round(time.perf_counter() - worker_started, 3),
            },
        })

        trial_dir.mkdir(parents=True, exist_ok=True)
        for name, df in (("trades.csv", trades), ("risk_audit.csv", audit), ("daily_equity.csv", curve)):
            target = trial_dir / name
            temp = Path(str(target) + ".tmp")
            df.to_csv(temp, index=False)
            os.replace(temp, target)

        return {
            "status": "complete",
            "candidate_index": candidate_index,
            "fold_month": fold_month,
            "trial_id": trial_id,
            "trial_dir": str(trial_dir),
            "metrics": metrics,
            "gpu_id": gpu_id,
            "elapsed_seconds": round(time.perf_counter() - worker_started, 3),
        }
    except Exception as exc:
        return {
            "status": "failed",
            "candidate_index": candidate_index,
            "fold_month": fold_month,
            "trial_id": trial_id,
            "trial_dir": str(trial_dir),
            "gpu_id": gpu_id,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "error_formatted": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": round(time.perf_counter() - worker_started, 3),
        }

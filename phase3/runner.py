from __future__ import annotations

import hashlib
import json
import os
import resource
import sqlite3
import sys
import tempfile
import time
import errno
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from phase2_prepare import (
    FEATURE_COLUMNS,
    iter_development_partitions,
    iter_holdout_partitions,
    source_path_for,
    standardize_1m,
)

from .config import DEV_END, DEV_START, HOLDOUT_END, HOLDOUT_START, validate_config
from .experiments import ExperimentStore, HoldoutAlreadyConsumed
from .interrupts import GracefulTermination, check_termination
from .labels import build_excursion_labels
from .metrics import calculate_performance
from .models import ModelBundle
from .reporting import write_reports
from .risk import IndependentRiskEngine
from .simulation import DryRunSimulator, ExecutionCosts, OnePositionPortfolio
from .walkforward import chronological_training_mask, chronological_validation_mask, generate_expanding_folds


class Phase2NotReady(RuntimeError):
    pass


class ResourceBudgetExceeded(RuntimeError):
    pass


class RetryableResearchError(RuntimeError):
    """A transient local I/O or lock failure safe to retry from checkpoints."""


def _retryable_error(exc: Exception) -> bool:
    if isinstance(exc, RetryableResearchError):
        return True
    if isinstance(exc, OSError):
        return exc.errno in {
            errno.EINTR, errno.EAGAIN, errno.ESTALE, errno.ETIMEDOUT,
            errno.ECONNRESET, errno.ECONNABORTED,
        }
    return isinstance(exc, sqlite3.OperationalError) and any(
        text in str(exc).lower() for text in ("database is locked", "database is busy")
    )


_PROCESS_STARTED = time.monotonic()


def _current_rss_bytes() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value * (1024 if sys.platform != "darwin" else 1))


def _progress(message: str) -> None:
    """Print flushed progress with elapsed time and current resident memory."""
    elapsed = time.monotonic() - _PROCESS_STARTED
    rss_mb = _current_rss_bytes() / (1024 * 1024)
    print(
        f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] "
        f"elapsed={elapsed:.1f}s rss={rss_mb:.0f}MiB {message}",
        flush=True,
    )


def _utc_ms(value: Any) -> int:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return int(stamp.timestamp() * 1000)


def ensure_phase2_complete(root: Path) -> dict[str, Any]:
    report_dir = root / "reports/phase2"
    summary_path = report_dir / "summary.json"
    dev_manifest = report_dir / "development_manifest.csv"
    holdout_manifest = report_dir / "holdout_manifest.csv"
    if not summary_path.is_file() or not dev_manifest.is_file() or not holdout_manifest.is_file():
        raise Phase2NotReady("Phase 2 is still running or its final manifests are not present")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary.get("pending_source_partitions", 1)) or int(summary.get("failed_source_partitions", 1)):
        raise Phase2NotReady("Phase 2 summary still reports pending or failed partitions")
    for path in (dev_manifest, holdout_manifest):
        manifest = pd.read_csv(path, keep_default_na=False)
        if manifest["status"].isin(["pending", "failed"]).any():
            raise Phase2NotReady(f"Phase 2 manifest has pending or failed rows: {path}")
    return summary


def _interval_ms(timeframe: str) -> int:
    if timeframe == "1m":
        return 60_000
    if timeframe == "15m":
        return 900_000
    raise ValueError("Only prepared 1m and 15m features are supported")


def _dataset_name(timeframe: str) -> str:
    return "features_1m" if timeframe == "1m" else "features_15m"


def _round_trip_cost_fraction(config: dict[str, Any]) -> float:
    costs = config["costs"]
    horizon_minutes = int(config["strategy"]["prediction_horizon_bars"]) * (_interval_ms(config["data"]["timeframe"]) // 60_000)
    per_side = float(costs["taker_fee_rate_per_side"]) + float(costs["slippage_bps_per_side"]) / 10_000.0
    funding = abs(float(costs["funding_rate_per_8h_assumption"])) * horizon_minutes / (8 * 60)
    return 2 * per_side + funding


def _execution_cost_assumptions(config: dict[str, Any]) -> dict[str, Any]:
    costs = config["costs"]
    return {
        "taker_fee_rate_per_side": float(costs["taker_fee_rate_per_side"]),
        "slippage_bps_per_side": float(costs["slippage_bps_per_side"]),
        "funding_rate_per_8h_assumption": float(costs["funding_rate_per_8h_assumption"]),
        "funding_data_available": bool(costs.get("historical_funding_data_available", False)),
        "funding_model": "configured 8h rate prorated linearly by elapsed holding minutes",
        "note": "Execution costs are explicit configuration assumptions; Phase 2 contains no historical funding-rate series.",
    }


def _symbol_groups(
    root: Path,
    split: str,
    timeframe: str,
    *,
    horizon_bars: int,
    symbols: list[str] | None = None,
    on_partition=None,
    on_symbol_complete=None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield labeled-ready chunks while retaining only one horizon of prior bars.

    Partition manifests are sorted by symbol and month. Keeping a small trailing
    overlap preserves forward labels across month boundaries without retaining
    every monthly partition for an entire symbol.
    """
    iterator = iter_development_partitions if split == "DEVELOPMENT" else iter_holdout_partitions
    current_symbol: str | None = None
    carry = pd.DataFrame()
    partitions_read = 0
    last_progress = time.monotonic()
    for frame in iterator(_dataset_name(timeframe), root=root, symbols=symbols):
        check_termination()
        partitions_read += 1
        symbol = str(frame["symbol"].iloc[0]) if not frame.empty else ""
        month = "unknown"
        if not frame.empty and "open_time_ms" in frame:
            month = pd.to_datetime(int(frame["open_time_ms"].min()), unit="ms", utc=True).strftime("%Y-%m")
        if on_partition is not None:
            on_partition(symbol, month, partitions_read)
        now = time.monotonic()
        if partitions_read % 25 == 0 or now - last_progress >= 30:
            _progress(f"Reading {split} {timeframe} feature partitions: {partitions_read:,} this pass; current={symbol or 'empty'}")
            last_progress = now
        if not symbol:
            continue
        if current_symbol is not None and symbol != current_symbol:
            if on_symbol_complete is not None:
                on_symbol_complete(current_symbol)
            carry = pd.DataFrame()
        current_symbol = symbol
        if timeframe == "1m" and "is_valid_source_record" in frame:
            frame = frame.loc[frame["is_valid_source_record"].fillna(False).astype(bool)].copy()
        elif timeframe == "15m" and {"is_complete", "is_valid_ohlcv"}.issubset(frame.columns):
            valid = frame["is_complete"].fillna(False).astype(bool) & frame["is_valid_ohlcv"].fillna(False).astype(bool)
            frame = frame.loc[valid].copy()
        combined = pd.concat([carry, frame], ignore_index=True) if not carry.empty else frame.reset_index(drop=True)
        if not combined.empty:
            combined = combined.sort_values("open_time_ms", kind="stable").reset_index(drop=True)
            if len(combined) > horizon_bars:
                yield symbol, combined
            carry = combined.iloc[-horizon_bars:].copy()
        check_termination()
    if current_symbol is not None and on_symbol_complete is not None:
        on_symbol_complete(current_symbol)


def _labeled_symbols(
    root: Path,
    config: dict[str, Any],
    split: str,
    *,
    symbols: list[str] | None = None,
    on_partition=None,
    on_symbol_complete=None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    timeframe = config["data"]["timeframe"]
    for symbol, frame in _symbol_groups(
        root, split, timeframe,
        horizon_bars=int(config["strategy"]["prediction_horizon_bars"]),
        symbols=symbols, on_partition=on_partition,
        on_symbol_complete=on_symbol_complete,
    ):
        check_termination()
        labeled = build_excursion_labels(
            frame,
            horizon_bars=int(config["strategy"]["prediction_horizon_bars"]),
            interval_ms=_interval_ms(timeframe),
            minimum_directional_return=float(config["strategy"]["minimum_directional_return"]),
            round_trip_cost_fraction=_round_trip_cost_fraction(config),
        )
        if not labeled.empty:
            yield symbol, labeled


def _feature_manifest_rows(root: Path, split: str, timeframe: str) -> pd.DataFrame:
    name = "development_manifest.csv" if split == "DEVELOPMENT" else "holdout_manifest.csv"
    path = root / "reports/phase2" / name
    frame = pd.read_csv(path, keep_default_na=False)
    return frame.loc[(frame["dataset"] == _dataset_name(timeframe)) & (frame["status"] == "complete")].copy()


def _cache_fingerprint(root: Path, config: dict[str, Any], key: str) -> str:
    manifest = root / "reports/phase2/development_manifest.csv"
    holdout = root / "reports/phase2/holdout_manifest.csv"
    cache_config = json.loads(json.dumps(config))
    cache_config.pop("model_candidates", None)
    cache_config.get("resources", {}).pop("max_trials", None)
    cache_config.get("resources", {}).pop("max_runtime_seconds", None)
    payload = {
        "key": key,
        "config": cache_config,
        "development_manifest_mtime": manifest.stat().st_mtime_ns if manifest.exists() else None,
        "holdout_manifest_mtime": holdout.stat().st_mtime_ns if key.startswith("holdout") and holdout.exists() else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.unlink(missing_ok=True)
    frame.to_parquet(temp, index=False, compression="zstd", engine="pyarrow")
    os.replace(temp, path)


def build_fold_cache(
    root: Path,
    config: dict[str, Any],
    *,
    fold_month: str | None,
    split: str = "DEVELOPMENT",
    candidate: dict[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build a fold cache incrementally and resume from completed symbols."""
    timeframe = config["data"]["timeframe"]
    output_dir = Path(config["paths"]["output_directory"])
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{split.lower()}-{fold_month or 'final'}-{timeframe}-h{config['strategy']['prediction_horizon_bars']}"
    fingerprint = _cache_fingerprint(root, config, key)
    train_path = cache_dir / f"{key}-train.parquet"
    validation_path = cache_dir / f"{key}-evaluation.parquet"
    marker_path = cache_dir / f"{key}.json"
    progress_path = cache_dir / f"{key}.progress.json"
    if train_path.is_file() and validation_path.is_file() and marker_path.is_file():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if marker.get("fingerprint") == fingerprint:
                return train_path, validation_path, marker
        except (OSError, ValueError):
            pass

    manifest = _feature_manifest_rows(root, split, timeframe)
    max_rows = int(config["resources"]["max_rows_per_fold"])
    if split == "DEVELOPMENT" and fold_month:
        fold_start_ms = _utc_ms(f"{fold_month}-01T00:00:00Z")
        month_rows = manifest.loc[manifest["month"] < fold_month, "rows"].astype("int64")
        expected_train_rows = int(month_rows.sum())
    elif split == "DEVELOPMENT":
        fold_start_ms = None
        expected_train_rows = int(manifest["rows"].astype("int64").sum())
    else:
        fold_start_ms = None
        expected_train_rows = 0
    stride = max(1, int(np.ceil(expected_train_rows / max_rows))) if expected_train_rows else 1
    max_evaluation_rows = int(config["resources"]["max_validation_rows_per_fold"])
    horizon_ms = int(config["strategy"]["prediction_horizon_bars"]) * _interval_ms(timeframe)
    dev_end_ms = _utc_ms(DEV_END)
    holdout_end_ms = _utc_ms(HOLDOUT_END)
    fold_end_ms = None
    if fold_month:
        fold_start = pd.Timestamp(f"{fold_month}-01T00:00:00Z")
        fold_end_ms = _utc_ms(fold_start + pd.offsets.MonthBegin(1))

    symbol_values = sorted(set(manifest["symbol"].astype(str))) if "symbol" in manifest else []
    symbol_partitions = manifest.groupby("symbol").size().to_dict() if "symbol" in manifest else {}
    fragments_dir = cache_dir / f"{key}-symbols"
    fragments_dir.mkdir(parents=True, exist_ok=True)

    def fragment_paths(symbol: str) -> tuple[Path, Path, Path]:
        token = hashlib.sha256(symbol.encode("utf-8")).hexdigest()
        return (
            fragments_dir / f"{token}-train.parquet",
            fragments_dir / f"{token}-evaluation.parquet",
            fragments_dir / f"{token}.json",
        )

    completed: set[str] = set()
    symbol_meta: dict[str, dict[str, Any]] = {}
    for symbol in symbol_values:
        train_fragment, eval_fragment, symbol_marker = fragment_paths(symbol)
        try:
            saved = json.loads(symbol_marker.read_text(encoding="utf-8"))
            if saved.get("fingerprint") == fingerprint:
                if (int(saved.get("training_rows", 0)) == 0 or train_fragment.is_file()) and (
                    int(saved.get("evaluation_rows", 0)) == 0 or eval_fragment.is_file()
                ):
                    completed.add(symbol)
                    symbol_meta[symbol] = saved
        except (OSError, ValueError):
            continue

    # A symbol cache is committed only after both data files are complete.
    # A killed in-progress symbol is recomputed; completed symbols are skipped.
    incomplete_symbols = [symbol for symbol in symbol_values if symbol not in completed]
    partitions_total = int(len(manifest))
    completed_partition_count = sum(int(symbol_partitions.get(symbol, 0)) for symbol in completed)
    state: dict[str, Any] = {
        "status": "building_symbol_cache", "cache_key": key, "fingerprint": fingerprint,
        "split": split, "fold_month": fold_month, "candidate": candidate,
        "partitions_total": partitions_total, "partitions_completed": completed_partition_count,
        "symbols_total": len(symbol_values), "symbols_completed": len(completed),
        "completed_symbols": sorted(completed), "checkpoint": str(progress_path),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _status_file(progress_path, state)

    training_chunks: list[pd.DataFrame] = []
    evaluation_temp = Path(str(validation_path) + ".tmp")
    training_temp = Path(str(train_path) + ".tmp")
    evaluation_temp.unlink(missing_ok=True)
    training_temp.unlink(missing_ok=True)
    evaluation_writer: pq.ParquetWriter | None = None
    evaluation_rows = 0
    all_rows = 0
    active_symbol: str | None = None
    active_train_path: Path | None = None
    active_eval_path: Path | None = None
    active_marker_path: Path | None = None
    active_train_temp: Path | None = None
    active_eval_temp: Path | None = None
    active_train_writer: pq.ParquetWriter | None = None
    active_eval_writer: pq.ParquetWriter | None = None
    active_train_rows = 0
    active_eval_rows = 0
    active_labeled_rows = 0
    active_train_seen = 0
    started_clock = time.monotonic()

    def start_symbol(symbol: str) -> None:
        nonlocal active_symbol, active_train_path, active_eval_path, active_marker_path
        nonlocal active_train_temp, active_eval_temp, active_train_writer, active_eval_writer
        nonlocal active_train_rows, active_eval_rows, active_labeled_rows, active_train_seen
        active_symbol = symbol
        active_train_path, active_eval_path, active_marker_path = fragment_paths(symbol)
        active_train_temp = Path(str(active_train_path) + ".tmp")
        active_eval_temp = Path(str(active_eval_path) + ".tmp")
        active_train_temp.unlink(missing_ok=True)
        active_eval_temp.unlink(missing_ok=True)
        active_train_writer = None
        active_eval_writer = None
        active_train_rows = active_eval_rows = active_labeled_rows = active_train_seen = 0

    def write_symbol_frame(kind: str, frame: pd.DataFrame) -> None:
        nonlocal active_train_writer, active_eval_writer
        if frame.empty:
            return
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if kind == "train":
            if active_train_writer is None:
                active_train_writer = pq.ParquetWriter(active_train_temp, table.schema, compression="zstd")
            active_train_writer.write_table(table, row_group_size=50_000)
        else:
            if active_eval_writer is None:
                active_eval_writer = pq.ParquetWriter(active_eval_temp, table.schema, compression="zstd")
            active_eval_writer.write_table(table, row_group_size=50_000)

    def finish_symbol(symbol: str) -> None:
        nonlocal active_symbol, active_train_writer, active_eval_writer
        nonlocal active_train_path, active_eval_path, active_marker_path
        nonlocal active_train_temp, active_eval_temp, active_train_rows, active_eval_rows, active_labeled_rows
        if active_symbol is None:
            start_symbol(symbol)
        if active_symbol != symbol:
            raise RuntimeError(f"Feature partitions changed symbol without closing {active_symbol}")
        if active_train_writer is not None:
            active_train_writer.close()
            os.replace(active_train_temp, active_train_path)
        else:
            active_train_path.unlink(missing_ok=True)
        if active_eval_writer is not None:
            active_eval_writer.close()
            os.replace(active_eval_temp, active_eval_path)
        else:
            active_eval_path.unlink(missing_ok=True)
        saved = {
            "status": "complete", "fingerprint": fingerprint, "symbol": symbol,
            "training_rows": active_train_rows, "evaluation_rows": active_eval_rows,
            "labeled_rows_seen": active_labeled_rows,
            "source_partitions": int(symbol_partitions.get(symbol, 0)),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _status_file(active_marker_path, saved)
        completed.add(symbol)
        symbol_meta[symbol] = saved
        state.update({
            "status": "building_symbol_cache", "symbols_completed": len(completed),
            "completed_symbols": sorted(completed),
            "partitions_completed": sum(int(symbol_partitions.get(item, 0)) for item in completed),
            "current_symbol": None, "last_completed_symbol": symbol,
            "elapsed_seconds": round(time.monotonic() - started_clock, 1),
        })
        _status_file(progress_path, state)
        active_symbol = None
        active_train_writer = active_eval_writer = None
        check_termination()

    partition_read_in_pass = 0
    active_partition_read = 0

    def on_partition(symbol: str, month: str, partition_index: int) -> None:
        nonlocal partition_read_in_pass, active_partition_read
        check_termination()
        partition_read_in_pass = partition_index
        if symbol != active_symbol:
            active_partition_read = 0
        active_partition_read += 1
        state.update({
            "status": "building_symbol_cache", "current_symbol": symbol,
            "current_partition_month": month,
            "partitions_read": completed_partition_count + partition_read_in_pass,
            "partitions_completed": sum(int(symbol_partitions.get(item, 0)) for item in completed),
            "partitions_total": partitions_total,
            "symbols_completed": len(completed), "completed_symbols": sorted(completed),
            "current_symbol_partitions_read": active_partition_read,
            "candidate": candidate, "fold_month": fold_month,
            "elapsed_seconds": round(time.monotonic() - started_clock, 1),
            "rss_bytes": _current_rss_bytes(), "checkpoint": str(progress_path),
        })
        _status_file(progress_path, state)
        if partition_index % 25 == 0 or partition_index == 1:
            _progress(
                f"Cache {split} fold={fold_month or 'final'} candidate={candidate or 'n/a'}: "
                f"partitions={completed_partition_count + partition_index:,}/{partitions_total:,} read, "
                f"symbols={len(completed):,}/{len(symbol_values):,} complete, "
                f"checkpoint={progress_path}"
            )

    def on_symbol_complete(symbol: str) -> None:
        finish_symbol(symbol)

    def append_evaluation(frame: pd.DataFrame) -> None:
        nonlocal evaluation_writer, evaluation_rows
        if frame.empty:
            return
        next_total = evaluation_rows + len(frame)
        if next_total > max_evaluation_rows:
            raise ResourceBudgetExceeded(
                f"Fold evaluation rows exceed resources.max_validation_rows_per_fold={max_evaluation_rows}"
            )
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if evaluation_writer is None:
            evaluation_writer = pq.ParquetWriter(evaluation_temp, table.schema, compression="zstd")
        evaluation_writer.write_table(table, row_group_size=50_000)
        evaluation_rows = next_total

    try:
        # Stream each partition with a horizon overlap and write one durable
        # fragment per completed symbol. The local cache never holds all symbols.
        for symbol, labeled in _labeled_symbols(
            root, config, split, symbols=incomplete_symbols,
            on_partition=on_partition, on_symbol_complete=on_symbol_complete,
        ):
            check_termination()
            if active_symbol is None:
                start_symbol(symbol)
            elif active_symbol != symbol:
                finish_symbol(active_symbol)
                start_symbol(symbol)
            all_rows += len(labeled)
            active_labeled_rows += len(labeled)
            times = pd.to_numeric(labeled["open_time_ms"], errors="coerce")
            label_end = pd.to_numeric(labeled["label_end_time_ms"], errors="coerce")
            if split == "DEVELOPMENT":
                end_limit = fold_start_ms if fold_month else dev_end_ms
                train_mask = chronological_training_mask(times, label_end, int(end_limit))
                train = labeled.loc[train_mask].copy()
                if not train.empty:
                    offset = int.from_bytes(hashlib.sha256(symbol.encode()).digest()[:4], "big") % stride
                    positions = np.arange(len(train), dtype=np.int64)
                    selected = ((active_train_seen + positions - offset) % stride) == 0
                    active_train_seen += len(train)
                    train = train.iloc[np.flatnonzero(selected)]
                    active_train_rows += len(train)
                    write_symbol_frame("train", train)
                if fold_month and fold_end_ms is not None:
                    val_mask = chronological_validation_mask(
                        times, label_end,
                        validation_start_ms=fold_start_ms,
                        validation_end_ms=fold_end_ms,
                    ) & (times < fold_end_ms - horizon_ms)
                    val = labeled.loc[val_mask, [*FEATURE_COLUMNS, "symbol", "open_time_ms", "close_time_ms", "feature_time_utc"]]
                    active_eval_rows += len(val)
                    write_symbol_frame("evaluation", val)
            else:
                start_ms = _utc_ms(HOLDOUT_START)
                val_mask = chronological_validation_mask(
                    times, label_end,
                    validation_start_ms=start_ms,
                    validation_end_ms=holdout_end_ms,
                ) & (times < holdout_end_ms - horizon_ms)
                val = labeled.loc[val_mask, [*FEATURE_COLUMNS, "symbol", "open_time_ms", "close_time_ms", "feature_time_utc"]]
                active_eval_rows += len(val)
                write_symbol_frame("evaluation", val)
            check_termination()
        # The generator closes the final symbol, including a symbol with no
        # usable labels. Tests and alternate iterators may omit callbacks.
        if active_symbol is not None:
            finish_symbol(active_symbol)

        training_chunks = []
        evaluation_temp.unlink(missing_ok=True)
        evaluation_writer = None
        evaluation_rows = 0
        for symbol in symbol_values or sorted(completed):
            if symbol not in completed:
                continue
            train_fragment, eval_fragment, _ = fragment_paths(symbol)
            saved = symbol_meta[symbol]
            if int(saved.get("training_rows", 0)) and train_fragment.is_file():
                training_chunks.append(pd.read_parquet(train_fragment))
            if int(saved.get("evaluation_rows", 0)) and eval_fragment.is_file():
                parquet = pq.ParquetFile(eval_fragment)
                for batch in parquet.iter_batches(batch_size=50_000):
                    append_evaluation(batch.to_pandas())

        training = pd.concat(training_chunks, ignore_index=True) if training_chunks else pd.DataFrame()
        if not training.empty:
            training = training.sort_values(["open_time_ms", "symbol"], kind="stable").reset_index(drop=True)
            if len(training) > max_rows:
                positions = np.linspace(0, len(training) - 1, max_rows, dtype=np.int64)
                training = training.iloc[positions].reset_index(drop=True)
        _atomic_parquet(training, train_path)
        if evaluation_writer is not None:
            evaluation_writer.close()
            os.replace(evaluation_temp, validation_path)
        else:
            empty_evaluation = pd.DataFrame(columns=[*FEATURE_COLUMNS, "symbol", "open_time_ms", "close_time_ms", "feature_time_utc"])
            _atomic_parquet(empty_evaluation, validation_path)
        marker = {
            "fingerprint": fingerprint, "split": split, "fold_month": fold_month,
            "timeframe": timeframe, "training_rows": len(training), "evaluation_rows": evaluation_rows,
            "labeled_rows_seen": all_rows + sum(int(item.get("labeled_rows_seen", 0)) for item in symbol_meta.values() if item.get("symbol") in completed and item.get("symbol") not in incomplete_symbols),
            "training_stride": stride, "partitions_completed": partitions_total,
            "symbols_completed": len(completed), "checkpoint": str(progress_path),
        }
        _status_file(marker_path, marker)
        state.update({
            "status": "complete", "training_rows": len(training), "evaluation_rows": evaluation_rows,
            "symbols_completed": len(completed), "partitions_completed": partitions_total,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        _status_file(progress_path, state)
        return train_path, validation_path, marker
    except GracefulTermination:
        state.update({"status": "interrupted", "interrupted_at_utc": datetime.now(timezone.utc).isoformat()})
        _status_file(progress_path, state)
        if active_train_writer is not None:
            active_train_writer.close()
        if active_eval_writer is not None:
            active_eval_writer.close()
        if active_train_temp is not None:
            active_train_temp.unlink(missing_ok=True)
        if active_eval_temp is not None:
            active_eval_temp.unlink(missing_ok=True)
        if evaluation_writer is not None:
            evaluation_writer.close()
        evaluation_temp.unlink(missing_ok=True)
        training_temp.unlink(missing_ok=True)
        raise
    except Exception:
        state.update({"status": "failed", "failed_at_utc": datetime.now(timezone.utc).isoformat()})
        _status_file(progress_path, state)
        if active_train_writer is not None:
            active_train_writer.close()
        if active_eval_writer is not None:
            active_eval_writer.close()
        if active_train_temp is not None:
            active_train_temp.unlink(missing_ok=True)
        if active_eval_temp is not None:
            active_eval_temp.unlink(missing_ok=True)
        if evaluation_writer is not None:
            evaluation_writer.close()
        evaluation_temp.unlink(missing_ok=True)
        training_temp.unlink(missing_ok=True)
        raise


class SQLiteSignalStream:
    """Disk-backed signal store with the exact chronological portfolio ordering."""

    def __init__(self, path: Path):
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=OFF")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute(
            "CREATE TABLE signals ("
            "signal_time_ms INTEGER NOT NULL, symbol TEXT NOT NULL, direction INTEGER NOT NULL, "
            "opportunity_probability REAL NOT NULL, proposed_adverse_fraction REAL NOT NULL, "
            "proposed_favorable_fraction REAL NOT NULL)"
        )
        self.count = 0

    def add_many(self, rows: Iterable[tuple[int, str, int, float, float, float]]) -> None:
        batch = list(rows)
        if batch:
            self.connection.executemany(
                "INSERT INTO signals VALUES(?,?,?,?,?,?)", batch,
            )
            self.count += len(batch)

    def finish(self) -> None:
        self.connection.execute(
            "CREATE INDEX signals_in_portfolio_order ON signals "
            "(signal_time_ms ASC, opportunity_probability DESC, symbol ASC)"
        )
        self.connection.commit()

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[dict[str, Any]]:
        cursor = self.connection.execute(
            "SELECT signal_time_ms, symbol, direction, opportunity_probability, "
            "proposed_adverse_fraction, proposed_favorable_fraction "
            "FROM signals ORDER BY signal_time_ms ASC, opportunity_probability DESC, symbol ASC"
        )
        for row in cursor:
            signal_time_ms = int(row[0])
            yield {
                "signal_time_ms": signal_time_ms,
                "close_time_ms": signal_time_ms,
                "symbol": row[1],
                "direction": int(row[2]),
                "opportunity_probability": float(row[3]),
                "proposed_adverse_fraction": float(row[4]),
                "proposed_favorable_fraction": float(row[5]),
            }

    def close(self) -> None:
        self.connection.close()
        self.path.unlink(missing_ok=True)

    def __enter__(self) -> "SQLiteSignalStream":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _signals_for_model(model: ModelBundle, validation_path: Path, config: dict[str, Any]) -> SQLiteSignalStream:
    threshold = float(config["strategy"]["opportunity_probability_threshold"])
    maximum = int(config["resources"].get("max_signals_per_fold", 25_000_000))
    descriptor, signal_path_text = tempfile.mkstemp(
        prefix="phase3-signals-", suffix=".sqlite", dir=validation_path.parent,
    )
    os.close(descriptor)
    signal_stream = SQLiteSignalStream(Path(signal_path_text))
    predicted_rows = 0
    parquet = pq.ParquetFile(validation_path)
    columns = [*FEATURE_COLUMNS, "symbol", "open_time_ms", "close_time_ms", "feature_time_utc"]
    try:
        for batch in parquet.iter_batches(batch_size=50_000, columns=columns):
            check_termination()
            frame = batch.to_pandas()
            predictions = model.predict(frame, opportunity_threshold=threshold)
            predicted_rows += len(frame)
            active = predictions["direction"].ne(0).to_numpy()
            if active.any():
                selected = frame.loc[active, ["symbol", "close_time_ms"]].reset_index(drop=True)
                predicted = predictions.loc[active].reset_index(drop=True)
                rows = (
                    (int(close_time_ms), str(symbol), int(direction), float(probability), float(adverse), float(favorable))
                    for symbol, close_time_ms, direction, probability, adverse, favorable in zip(
                        selected["symbol"], selected["close_time_ms"], predicted["direction"],
                        predicted["opportunity_probability"], predicted["proposed_adverse_fraction"],
                        predicted["proposed_favorable_fraction"],
                    )
                )
                signal_stream.add_many(rows)
                if len(signal_stream) > maximum:
                    raise ResourceBudgetExceeded(
                        f"Fold generated more than resources.max_signals_per_fold={maximum}"
                    )
            if predicted_rows % 1_000_000 < 50_000:
                _progress(
                    f"Predicted {predicted_rows:,}/{parquet.metadata.num_rows:,} validation rows; "
                    f"stored {len(signal_stream):,} eligible signals on disk."
                )
        signal_stream.finish()
        return signal_stream
    except Exception:
        signal_stream.close()
        raise


def _make_simulator(config: dict[str, Any]) -> DryRunSimulator:
    costs = config["costs"]
    risk = config["risk"]
    strategy = config["strategy"]
    engine = IndependentRiskEngine(
        planned_risk_fraction=float(risk["planned_risk_fraction"]),
        taker_fee_rate_per_side=float(costs["taker_fee_rate_per_side"]),
        slippage_bps_per_side=float(costs["slippage_bps_per_side"]),
        funding_rate_per_8h_assumption=float(costs["funding_rate_per_8h_assumption"]),
        minimum_risk_budget_utilization=float(risk["minimum_risk_budget_utilization"]),
        liquidation_safety_buffer_fraction=float(risk["liquidation_safety_buffer_fraction"]),
        minimum_reward_to_risk=float(strategy["minimum_reward_to_risk"]),
        maximum_reward_to_risk=float(strategy["maximum_reward_to_risk"]),
        minimum_stop_fraction=float(strategy["minimum_stop_fraction"]),
        maximum_stop_fraction=float(strategy["maximum_stop_fraction"]),
    )
    return DryRunSimulator(
        risk_engine=engine,
        costs=ExecutionCosts(
            taker_fee_rate_per_side=float(costs["taker_fee_rate_per_side"]),
            slippage_bps_per_side=float(costs["slippage_bps_per_side"]),
            funding_rate_per_8h_assumption=float(costs["funding_rate_per_8h_assumption"]),
        ),
        requested_leverage=float(risk["requested_leverage"]),
        market_rules_by_symbol=config["market_rules_by_symbol"],
        strategy=strategy,
    )


def _minute_bar_provider(root: Path, *, split: str):
    # A chronological stream interleaves many symbols at each minute. Keeping
    # only a handful of month partitions causes every signal to reread and
    # standardize its symbol's full month. Cache compact OHLCV partitions for
    # the current universe and use binary search to extract each short window.
    cache: OrderedDict[tuple[str, str], tuple[pd.DataFrame, np.ndarray]] = OrderedDict()
    cache_limit = 1024

    def provide(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        start = pd.to_datetime(start_ms, unit="ms", utc=True)
        end = pd.to_datetime(end_ms, unit="ms", utc=True)
        months = pd.period_range(start=start.strftime("%Y-%m"), end=(end - pd.Timedelta(milliseconds=1)).strftime("%Y-%m"), freq="M")
        frames: list[pd.DataFrame] = []
        for period in months:
            month = str(period)
            allowed = month in {"2026-06", "2026-07", "2026-08", "2026-09", "2026-10"} if split == "DEVELOPMENT" else month == "2026-11"
            if not allowed:
                continue
            key = (symbol, month)
            if key not in cache:
                source = source_path_for(root, symbol, month)
                if not source.is_file():
                    continue
                raw = pq.ParquetFile(source).read().to_pandas()
                standardized, _quality = standardize_1m(raw, symbol)
                valid = standardized.loc[
                    standardized["is_valid_source_record"],
                    ["open_time_ms", "close_time_ms", "open", "high", "low", "close"],
                ].copy()
                times = valid["open_time_ms"].to_numpy(dtype="int64", copy=False)
                cache[key] = (valid, times)
                if len(cache) > cache_limit:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            if key in cache:
                frame, times = cache[key]
                first = int(np.searchsorted(times, start_ms - 60_000, side="left"))
                last = int(np.searchsorted(times, end_ms, side="right"))
                if last > first:
                    frames.append(frame.iloc[first:last])
        if not frames:
            return pd.DataFrame()
        if len(frames) == 1:
            return frames[0].reset_index(drop=True)
        return pd.concat(frames, ignore_index=True)

    return provide


def _evaluate_portfolio(
    root: Path,
    config: dict[str, Any],
    signals: pd.DataFrame | SQLiteSignalStream,
    *,
    split: str,
    start_utc: str,
    end_utc: str,
    progress_callback=None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timeframe_minutes = _interval_ms(config["data"]["timeframe"]) // 60_000
    horizon = int(config["strategy"]["prediction_horizon_bars"]) * timeframe_minutes
    portfolio = OnePositionPortfolio(
        _make_simulator(config),
        initial_equity=float(config["data"]["initial_equity"]),
        max_open_positions=int(config["portfolio"]["max_open_positions"]),
    )
    def report_simulation_progress(progress: dict[str, Any]) -> None:
        processed = int(progress["signals_processed"])
        total = progress.get("signals_total")
        total_text = f"/{int(total):,}" if total is not None else ""
        _progress(
            f"{split} portfolio simulation: {processed:,}{total_text} signals processed; "
            f"{int(progress['trades_completed']):,} trades completed; "
            f"{float(progress['signals_per_second']):,.0f} signals/s."
        )
        if progress_callback is not None:
            progress_callback({
                "current_phase": f"{split.lower()}_simulation",
                "simulation_signals_processed": processed,
                "simulation_signals_total": total,
                "simulation_trades_completed": int(progress["trades_completed"]),
                "simulation_elapsed_seconds": float(progress["elapsed_seconds"]),
                "simulation_complete": bool(progress.get("complete", False)),
            })

    trades, audit, marks = portfolio.run(
        signals,
        _minute_bar_provider(root, split=split),
        execution_horizon_minutes=horizon,
        period_start_utc=start_utc,
        period_end_exclusive_utc=end_utc,
        progress_callback=report_simulation_progress,
    )
    check_termination()
    summary, curve = calculate_performance(
        trades, marks,
        initial_equity=float(config["data"]["initial_equity"]),
        period_start_utc=start_utc,
        period_end_exclusive_utc=end_utc,
    )
    summary["signals_seen"] = int(len(signals))
    summary["risk_approved_trades"] = int(trades["risk_approved"].sum()) if not trades.empty else 0
    if audit.empty:
        summary["risk_rejected_signals"] = 0
    else:
        approved = audit["approved"].fillna(False).astype(bool)
        signal_counts = pd.to_numeric(
            audit.get("signal_count", pd.Series(1, index=audit.index)), errors="coerce",
        ).fillna(1)
        summary["risk_rejected_signals"] = int(signal_counts.loc[~approved].sum())
    return summary, trades, audit, curve


def _fold_bounds(month: str) -> tuple[str, str]:
    start = pd.Timestamp(f"{month}-01T00:00:00Z")
    end = start + pd.offsets.MonthBegin(1)
    return start.isoformat(), end.isoformat()


def _trial_id(config: dict[str, Any], candidate: dict[str, Any], fold_month: str) -> str:
    trial_config = json.loads(json.dumps(config))
    trial_config.pop("model_candidates", None)
    trial_config.get("resources", {}).pop("max_trials", None)
    trial_config.get("resources", {}).pop("max_runtime_seconds", None)
    payload = {"phase3_version": "phase3-v1", "candidate": candidate, "fold": fold_month, "config": trial_config}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _read_trial_files(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def read_or_empty(name: str) -> pd.DataFrame:
        file_path = path / name
        if not file_path.is_file():
            return pd.DataFrame()
        try:
            return pd.read_csv(file_path)
        except pd.errors.EmptyDataError:
            # A valid completed fold can have no trades/audit rows. Pandas
            # writes such a frame as a zero-byte CSV, which is a valid empty
            # artifact and must not invalidate the durable fold checkpoint.
            return pd.DataFrame()

    trades = read_or_empty("trades.csv")
    audit = read_or_empty("risk_audit.csv")
    curve = read_or_empty("daily_equity.csv")
    return trades, audit, curve


def _run_trial_fold(
    root: Path,
    config: dict[str, Any],
    store: ExperimentStore,
    candidate: dict[str, Any],
    fold_month: str,
    progress_callback=None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    family = str(candidate["family"])
    params = {key: value for key, value in candidate.items() if key != "family"}
    trial_id = _trial_id(config, candidate, fold_month)
    output_dir = Path(config["paths"]["output_directory"])
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    trial_dir = output_dir / "trials" / trial_id
    existing = store.trial(trial_id)
    if existing and existing["status"] == "complete" and (trial_dir / "trades.csv").is_file():
        trades, audit, curve = _read_trial_files(trial_dir)
        return existing["metrics"], trades, audit, curve, trial_id

    store.start_trial(trial_id, family, params, fold_month)
    try:
        _progress(f"{family} fold {fold_month}: building or reusing the development-only feature cache.")
        train_path, evaluation_path, cache_info = build_fold_cache(
            root, config, fold_month=fold_month, split="DEVELOPMENT", candidate=candidate,
        )
        training = pd.read_parquet(train_path)
        if training.empty:
            raise ValueError(f"No development training rows remain before {fold_month}")
        _progress(f"{family} fold {fold_month}: fitting on {len(training):,} earlier development rows.")
        model = ModelBundle(family=family, params={**params, "random_state": config["resources"]["random_seed"]}).fit(training)
        check_termination()
        _progress(f"{family} fold {fold_month}: model fit complete; predicting the later development fold.")
        with _signals_for_model(model, evaluation_path, config) as signals:
            _progress(f"{family} fold {fold_month}: prediction complete; {len(signals):,} signals; simulating execution.")
            period_start, period_end = _fold_bounds(fold_month)
            metrics, trades, audit, curve = _evaluate_portfolio(
                root, config, signals, split="DEVELOPMENT",
                start_utc=period_start, end_utc=period_end,
                progress_callback=progress_callback,
            )
        metrics.update({
            "fold_month": fold_month, "model_family": family, "params": params,
            "training_rows": len(training), "evaluation_rows": cache_info["evaluation_rows"],
            "training_stride": cache_info["training_stride"], "status": "complete",
        })
        _progress(
            f"{family} fold {fold_month}: simulation complete; "
            f"average daily net ROI={float(metrics.get('average_daily_net_roi', 0.0)):.2%}, "
            f"trades={int(metrics.get('trade_count', 0))}."
        )
        trial_dir.mkdir(parents=True, exist_ok=True)
        trades.to_csv(trial_dir / "trades.csv", index=False)
        audit.to_csv(trial_dir / "risk_audit.csv", index=False)
        curve.to_csv(trial_dir / "daily_equity.csv", index=False)
        store.finish_trial(trial_id, metrics, str(trial_dir))
        return metrics, trades, audit, curve, trial_id
    except Exception as exc:
        store.fail_trial(trial_id, f"{type(exc).__name__}: {exc}")
        if _retryable_error(exc):
            raise RetryableResearchError(f"Transient failure in trial {trial_id}: {type(exc).__name__}: {exc}") from exc
        raise


def _fit_frozen_model(root: Path, config: dict[str, Any], candidate: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("scikit-learn joblib dependency is required to save model artifacts") from exc
    train_path, _unused, cache_info = build_fold_cache(
        root, config, fold_month=None, split="DEVELOPMENT", candidate=candidate,
    )
    artifact_dir = Path(config["paths"]["model_directory"])
    artifact_dir = artifact_dir if artifact_dir.is_absolute() else root / artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "frozen_development_candidate.joblib"
    freeze_path = artifact_dir / "frozen_development_candidate.json"
    params = {key: value for key, value in candidate.items() if key != "family"}
    if freeze_path.is_file() and model_path.is_file():
        try:
            previous = json.loads(freeze_path.read_text(encoding="utf-8"))
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if (
                previous.get("candidate") == candidate
                and previous.get("training_cache_fingerprint") == cache_info["fingerprint"]
                and previous.get("artifact_sha256") == digest
            ):
                _progress("Reusing the already frozen development model for the same candidate and training cache.")
                return model_path, previous
        except (OSError, ValueError):
            pass
    training = pd.read_parquet(train_path)
    model = ModelBundle(
        family=str(candidate["family"]),
        params={**params, "random_state": config["resources"]["random_seed"]},
    ).fit(training)
    check_termination()
    temp = Path(str(model_path) + ".tmp")
    joblib.dump(model, temp)
    os.replace(temp, model_path)
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    freeze = {
        "status": "frozen_before_holdout_access",
        "model_family": candidate["family"], "params": params, "candidate": candidate,
        "training_rows": len(training), "training_stride": cache_info["training_stride"],
        "training_cache_fingerprint": cache_info["fingerprint"],
        "feature_columns": list(FEATURE_COLUMNS), "artifact_path": str(model_path),
        "artifact_sha256": digest, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_bounds_utc": [DEV_START, DEV_END],
        "holdout_bounds_utc": [HOLDOUT_START, HOLDOUT_END],
    }
    temp_freeze = Path(str(freeze_path) + ".tmp")
    temp_freeze.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_freeze, freeze_path)
    return model_path, freeze


def _development_trial_summary(fold_metrics: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    completed = [metric for metric in fold_metrics if metric.get("status") == "complete"]
    days = sum(int(metric.get("days_in_period", 0)) for metric in completed)
    weighted_roi = (
        sum(float(metric.get("average_daily_net_roi", 0.0)) * int(metric.get("days_in_period", 0)) for metric in completed) / days
        if days else None
    )
    return {
        "average_daily_net_roi": weighted_roi,
        "maximum_drawdown": max((float(metric.get("maximum_drawdown", 0.0)) for metric in completed), default=None),
        "trade_count": sum(int(metric.get("trade_count", 0)) for metric in completed),
        "fold_count_complete": len(completed),
        "days_evaluated": days,
        "passes_development_threshold": bool(days and len(completed) == len(fold_metrics) and weighted_roi >= threshold),
    }


def _fold_start_month(month: str) -> str:
    return month


def _status_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temp, path)


def run_research(
    root: Path,
    config: dict[str, Any],
    *,
    ignore_runtime_budget: bool = False,
    require_ml_candidate: bool = False,
    progress_callback=None,
    search_iteration: int | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    validate_config(config)
    phase2_summary = ensure_phase2_complete(root)
    output_dir = Path(config["paths"]["output_directory"])
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    started_wall = datetime.now(timezone.utc)
    started_clock = time.perf_counter()
    started_cpu = time.process_time()
    initial_rss = _peak_rss_bytes()

    store_path = Path(config["paths"]["experiment_database"])
    store_path = store_path if store_path.is_absolute() else root / store_path
    with ExperimentStore(store_path) as store:
        previous_holdout = store.holdout_state()
        if previous_holdout:
            if previous_holdout["status"] == "complete" and summary_path.is_file():
                return json.loads(summary_path.read_text(encoding="utf-8"))
            if previous_holdout["status"] != "consuming":
                payload = {
                    "status": "NOT_ACCEPTED_HOLDOUT_CONSUMED_INCOMPLETE",
                    "holdout_status": previous_holdout["status"],
                    "holdout_consumed_at_utc": previous_holdout["consumed_at_utc"],
                    "note": "November cannot be accessed again; use a fresh unseen period for another independent acceptance attempt.",
                }
                _status_file(summary_path, payload)
                return payload
            _progress("Resuming the same frozen candidate's interrupted one-use holdout evaluation.")

        candidates = config["model_candidates"][: int(config["resources"]["max_trials"])]
        folds = [fold.validation_month for fold in generate_expanding_folds(
            config["walk_forward"]["validation_months"],
            horizon_bars=int(config["strategy"]["prediction_horizon_bars"]),
            interval_ms=_interval_ms(config["data"]["timeframe"]),
            development_start_utc=DEV_START,
            development_end_utc=DEV_END,
        )]
        candidate_results: list[dict[str, Any]] = []
        best_outputs: dict[str, tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
        budget_exhausted = False
        max_runtime = None if ignore_runtime_budget else int(config["resources"]["max_runtime_seconds"])
        _progress(
            f"Development search started: {len(candidates)} candidates, {len(folds)} walk-forward folds; "
            f"development gate={float(config['acceptance']['development_average_daily_net_roi_min']):.0%} average daily net ROI, "
            f"planned risk={float(config['risk']['planned_risk_fraction']):.0%} per trade."
        )
        for candidate_index, candidate in enumerate(candidates, start=1):
            _progress(
                f"Candidate {candidate_index}/{len(candidates)}: {candidate.get('family')} "
                f"{json.dumps({key: value for key, value in candidate.items() if key != 'family'}, sort_keys=True)}"
            )
            if progress_callback is not None:
                progress_callback({
                    "current_candidate_index": candidate_index,
                    "current_candidate": candidate,
                    "current_fold": None,
                    "current_phase": "candidate_started",
                })
            fold_metrics: list[dict[str, Any]] = []
            candidate_trades: list[pd.DataFrame] = []
            candidate_audit: list[pd.DataFrame] = []
            candidate_curves: list[pd.DataFrame] = []
            failed = False
            for fold_month in folds:
                check_termination()
                _progress(f"Candidate {candidate_index}/{len(candidates)}: starting development validation fold {fold_month}.")
                if progress_callback is not None:
                    progress_callback({
                        "current_candidate_index": candidate_index,
                        "current_candidate": candidate,
                        "current_fold": fold_month,
                        "current_phase": "fold_started",
                    })
                if max_runtime is not None and time.perf_counter() - started_clock >= max_runtime:
                    budget_exhausted = True
                    break
                try:
                    metrics, trades, audit, curve, _trial_id_value = _run_trial_fold(
                        root, config, store, candidate, fold_month,
                        progress_callback=progress_callback,
                    )
                    fold_metrics.append(metrics)
                    if progress_callback is not None:
                        progress_callback({
                            "current_candidate_index": candidate_index,
                            "current_candidate": candidate,
                            "current_fold": fold_month,
                            "current_phase": "fold_complete",
                            "last_completed_fold": fold_month,
                        })
                    _progress(
                        f"Candidate {candidate_index}/{len(candidates)}, fold {fold_month} complete: "
                        f"average daily net ROI={float(metrics.get('average_daily_net_roi', 0.0)):.2%}, "
                        f"trades={int(metrics.get('trade_count', 0))}."
                    )
                    candidate_trades.append(trades.assign(split="DEVELOPMENT", fold_month=fold_month))
                    candidate_audit.append(audit.assign(split="DEVELOPMENT", fold_month=fold_month) if not audit.empty else audit)
                    candidate_curves.append(curve.assign(fold_month=fold_month))
                    if max_runtime is not None and time.perf_counter() - started_clock >= max_runtime:
                        budget_exhausted = True
                        break
                except GracefulTermination:
                    raise
                except RetryableResearchError:
                    raise
                except ResourceBudgetExceeded as exc:
                    failed = True
                    budget_exhausted = True
                    _progress(
                        f"Candidate {candidate_index}/{len(candidates)}, fold {fold_month} failed: "
                        f"resource budget exceeded: {exc}"
                    )
                    fold_metrics.append({"fold_month": fold_month, "status": "failed", "reason": f"resource_budget_exceeded: {exc}"})
                    break
                except Exception as exc:
                    if _retryable_error(exc):
                        raise RetryableResearchError(
                            f"Transient failure in candidate {candidate_index}, fold {fold_month}: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    failed = True
                    _progress(
                        f"Candidate {candidate_index}/{len(candidates)}, fold {fold_month} failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    fold_metrics.append({"fold_month": fold_month, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})
            trial_summary = _development_trial_summary(
                fold_metrics,
                float(config["acceptance"]["development_average_daily_net_roi_min"]),
            )
            result = {
                "candidate_index": candidate_index, "family": candidate.get("family"),
                "params": {key: value for key, value in candidate.items() if key != "family"},
                "fold_metrics": fold_metrics, **trial_summary,
                "status": "failed" if failed else "complete",
            }
            candidate_results.append(result)
            checkpoint_path = output_dir / "candidate_checkpoint.json"
            _status_file(checkpoint_path, {
                "status": "candidate_complete", "iteration": search_iteration,
                "candidate_index": candidate_index, "candidate": candidate,
                "result": result, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "experiment_database": str(store_path),
            })
            if progress_callback is not None:
                progress_callback({
                    "current_candidate_index": candidate_index,
                    "current_candidate": candidate,
                    "current_fold": None,
                    "current_phase": "candidate_complete",
                    "last_completed_candidate_index": candidate_index,
                    "candidate_checkpoint": str(checkpoint_path),
                })
            if not failed and trial_summary["passes_development_threshold"]:
                best_outputs[json.dumps(candidate, sort_keys=True)] = (
                    fold_metrics,
                    pd.concat(candidate_trades, ignore_index=True) if candidate_trades else pd.DataFrame(),
                    pd.concat(candidate_audit, ignore_index=True) if candidate_audit else pd.DataFrame(),
                    pd.concat(candidate_curves, ignore_index=True) if candidate_curves else pd.DataFrame(),
                )
            if budget_exhausted:
                break

        passing = [
            item for item in candidate_results
            if item.get("passes_development_threshold")
            and item["status"] == "complete"
            and (not require_ml_candidate or item.get("family") in {"xgboost", "random_forest"})
        ]
        if budget_exhausted or not passing:
            status = "NOT_ACCEPTED_BUDGET_EXHAUSTED" if budget_exhausted else "NOT_ACCEPTED_DEVELOPMENT_THRESHOLD_NOT_MET"
            completed_candidates = [
                item for item in candidate_results
                if item.get("fold_count_complete", 0) > 0
            ]
            report_candidate = max(completed_candidates, key=lambda item: item.get("average_daily_net_roi", float("-inf")), default=None)
            report_folds: list[dict[str, Any]] = []
            report_trades: list[pd.DataFrame] = []
            report_audit: list[pd.DataFrame] = []
            report_curves: list[pd.DataFrame] = []
            if report_candidate:
                report_config = candidates[int(report_candidate["candidate_index"]) - 1]
                for fold_metric in report_candidate.get("fold_metrics", []):
                    month = fold_metric.get("fold_month")
                    if fold_metric.get("status") != "complete" or not month:
                        continue
                    report_folds.append(fold_metric)
                    trial_dir = output_dir / "trials" / _trial_id(config, report_config, month)
                    trades, audit, curve = _read_trial_files(trial_dir)
                    if not trades.empty:
                        report_trades.append(trades.assign(split="DEVELOPMENT", fold_month=month))
                    if not audit.empty:
                        report_audit.append(audit.assign(split="DEVELOPMENT", fold_month=month))
                    if not curve.empty:
                        report_curves.append(curve.assign(fold_month=month))
            payload = {
                "status": status, "holdout_status": "not_accessed",
                "development_threshold": float(config["acceptance"]["development_average_daily_net_roi_min"]), "candidate_results": candidate_results,
                "best_development_candidate": report_candidate,
                "execution_cost_assumptions": _execution_cost_assumptions(config),
                "phase2_summary_status": phase2_summary.get("status"),
                "note": "The independent November holdout was not opened because development failed acceptance or the configured development budget was exhausted.",
            }
            run_resources = _resource_report(started_wall, started_clock, started_cpu, initial_rss)
            _status_file(summary_path, payload)
            (output_dir / "candidate_results.json").write_text(json.dumps(candidate_results, indent=2, default=str) + "\n", encoding="utf-8")
            fold_curves = pd.concat(report_curves, ignore_index=True) if report_curves else pd.DataFrame()
            write_reports(
                output_dir,
                summary=payload,
                development_folds=report_folds,
                holdout_summary={"status": "not_accessed"},
                trades=pd.concat(report_trades, ignore_index=True) if report_trades else pd.DataFrame(),
                risk_audit=pd.concat(report_audit, ignore_index=True) if report_audit else pd.DataFrame(),
                equity_curve=_combined_development_curve(fold_curves),
                run_resources=run_resources,
                config=config,
            )
            return payload

        best = sorted(passing, key=lambda item: (-item["average_daily_net_roi"], item["candidate_index"]))[0]
        candidate = candidates[best["candidate_index"] - 1]
        _progress(
            f"Development gate passed: frozen {candidate.get('family')} candidate at "
            f"{float(best['average_daily_net_roi']):.2%} average daily net ROI. Preparing one-use holdout evaluation."
        )
        dev_folds, dev_trades, dev_audit, dev_curve = best_outputs[json.dumps(candidate, sort_keys=True)]
        holdout_manifest = _feature_manifest_rows(root, "HOLDOUT", config["data"]["timeframe"])
        holdout_manifest_rows = int(holdout_manifest["rows"].astype("int64").sum())
        max_validation_rows = int(config["resources"]["max_validation_rows_per_fold"])
        if holdout_manifest_rows > max_validation_rows:
            payload = {
                "status": "NOT_ACCEPTED_HOLDOUT_RESOURCE_BUDGET_EXCEEDED",
                "holdout_status": "not_accessed",
                "development_average_daily_net_roi": best["average_daily_net_roi"],
                "development_threshold": float(config["acceptance"]["development_average_daily_net_roi_min"]),
                "development_passed": True,
                "candidate": best,
                "candidate_results": candidate_results,
                "holdout_manifest_rows": holdout_manifest_rows,
                "max_validation_rows_per_fold": max_validation_rows,
                "execution_cost_assumptions": _execution_cost_assumptions(config),
                "note": "November feature rows exceed the configured validation-row budget. The holdout data was not opened; raise the explicit resource budget and rerun development before its one-use evaluation.",
            }
            run_resources = _resource_report(started_wall, started_clock, started_cpu, initial_rss)
            _status_file(summary_path, payload)
            (output_dir / "candidate_results.json").write_text(json.dumps(candidate_results, indent=2, default=str) + "\n", encoding="utf-8")
            write_reports(
                output_dir,
                summary=payload,
                development_folds=dev_folds,
                holdout_summary={"status": "not_accessed"},
                trades=dev_trades,
                risk_audit=dev_audit,
                equity_curve=_combined_development_curve(dev_curve),
                run_resources=run_resources,
                config=config,
            )
            return payload
        model_path, freeze = _fit_frozen_model(root, config, candidate)
        model_bytes = model_path.read_bytes()
        holdout_progress_path = output_dir / "holdout_progress.json"
        digest = hashlib.sha256(model_bytes).hexdigest()
        latch = store.holdout_state()
        if latch is None:
            _status_file(holdout_progress_path, {
                "status": "frozen_candidate_ready", "candidate": best,
                "candidate_sha256": digest, "model_path": str(model_path),
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            store.consume_holdout_once(model_bytes)
        elif latch["status"] == "consuming" and latch["candidate_sha256"] == digest:
            _progress("Reusing the existing one-use holdout latch for the same frozen candidate.")
        else:
            raise HoldoutAlreadyConsumed(
                f"November holdout is already marked {latch['status']} for another candidate or completed run"
            )
        _status_file(holdout_progress_path, {
            "status": "consuming", "candidate": best, "candidate_sha256": digest,
            "model_path": str(model_path), "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(holdout_progress_path),
        })
        try:
            _progress("Opening the independent November holdout once for the frozen development candidate.")
            _train_unused, holdout_path, holdout_cache = build_fold_cache(
                root, config, fold_month=None, split="HOLDOUT", candidate=candidate,
            )
            import joblib
            model = joblib.load(model_path)
            with _signals_for_model(model, holdout_path, config) as holdout_signals:
                holdout_metrics, holdout_trades, holdout_audit, holdout_curve = _evaluate_portfolio(
                    root, config, holdout_signals, split="HOLDOUT",
                    start_utc=HOLDOUT_START, end_utc=HOLDOUT_END,
                    progress_callback=progress_callback,
                )
            _progress(
                f"Independent holdout complete: average daily net ROI="
                f"{float(holdout_metrics.get('average_daily_net_roi', 0.0)):.2%}, "
                f"gate={float(config['acceptance']['holdout_average_daily_net_roi_min']):.0%}."
            )
            holdout_metrics.update({"status": "complete", "candidate_sha256": freeze["artifact_sha256"], "evaluation_rows": holdout_cache["evaluation_rows"]})
            store.finish_holdout(status="complete", metrics=holdout_metrics)
            _status_file(holdout_progress_path, {
                "status": "complete", "candidate": best, "candidate_sha256": digest,
                "model_path": str(model_path), "evaluation_rows": holdout_cache["evaluation_rows"],
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            })
        except Exception as exc:
            if isinstance(exc, GracefulTermination):
                _status_file(holdout_progress_path, {
                    "status": "interrupted", "candidate": best, "candidate_sha256": digest,
                    "model_path": str(model_path), "interrupted_at_utc": datetime.now(timezone.utc).isoformat(),
                })
                raise
            store.finish_holdout(status="failed", metrics={"error": f"{type(exc).__name__}: {exc}"})
            payload = {
                "status": "NOT_ACCEPTED_HOLDOUT_CONSUMED_ERROR", "holdout_status": "failed",
                "candidate": best, "frozen_model": freeze,
                "execution_cost_assumptions": _execution_cost_assumptions(config),
                "error": f"{type(exc).__name__}: {exc}",
            }
            run_resources = _resource_report(started_wall, started_clock, started_cpu, initial_rss)
            _status_file(summary_path, payload)
            (output_dir / "candidate_results.json").write_text(json.dumps(candidate_results, indent=2, default=str) + "\n", encoding="utf-8")
            write_reports(
                output_dir,
                summary=payload,
                development_folds=dev_folds,
                holdout_summary={"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                trades=dev_trades,
                risk_audit=dev_audit,
                equity_curve=_combined_development_curve(dev_curve),
                run_resources=run_resources,
                config=config,
            )
            return payload

        accepted = holdout_metrics["average_daily_net_roi"] >= float(config["acceptance"]["holdout_average_daily_net_roi_min"])
        final_status = "ACCEPTED" if accepted else "NOT_ACCEPTED_HOLDOUT_THRESHOLD_NOT_MET"
        all_trades = pd.concat([dev_trades, holdout_trades.assign(split="HOLDOUT")], ignore_index=True)
        all_audit = pd.concat([dev_audit, holdout_audit.assign(split="HOLDOUT")], ignore_index=True)
        development_roi = best["average_daily_net_roi"]
        payload = {
            "status": final_status,
            "development_average_daily_net_roi": development_roi,
            "development_threshold": float(config["acceptance"]["development_average_daily_net_roi_min"]),
            "holdout_average_daily_net_roi": holdout_metrics["average_daily_net_roi"],
            "holdout_threshold": float(config["acceptance"]["holdout_average_daily_net_roi_min"]),
            "development_passed": True,
            "holdout_passed": accepted,
            "holdout_status": "consumed_once_complete",
            "candidate": best,
            "candidate_results": candidate_results,
            "execution_cost_assumptions": _execution_cost_assumptions(config),
            "frozen_model": freeze,
            "holdout_metrics": holdout_metrics,
            "phase2_summary_status": phase2_summary.get("status"),
        }
        run_resources = _resource_report(started_wall, started_clock, started_cpu, initial_rss)
        dev_daily = _combined_development_curve(dev_curve)
        write_reports(
            output_dir,
            summary=payload,
            development_folds=dev_folds,
            holdout_summary=holdout_metrics,
            trades=all_trades,
            risk_audit=all_audit,
            equity_curve=dev_daily,
            run_resources=run_resources,
            config=config,
        )
        holdout_curve.to_csv(output_dir / "holdout_daily_equity.csv", index=False)
        (output_dir / "candidate_results.json").write_text(json.dumps(candidate_results, indent=2, default=str) + "\n", encoding="utf-8")
        return payload


def _combined_development_curve(curves: pd.DataFrame) -> pd.DataFrame:
    if curves.empty:
        return pd.DataFrame(columns=["date_utc", "equity", "daily_net_roi"])
    rows = curves.sort_values(["fold_month", "date_utc"], kind="stable").to_dict("records")
    equity = None
    combined: list[dict[str, Any]] = []
    for row in rows:
        roi = float(row.get("daily_net_roi", 0.0))
        if equity is None:
            equity = float(row.get("equity", 0.0)) / (1 + roi) if (1 + roi) else float(row.get("equity", 0.0))
        equity *= 1 + roi
        combined.append({"date_utc": row["date_utc"], "equity": equity, "daily_net_roi": roi, "fold_month": row["fold_month"]})
    return pd.DataFrame(combined)


def _peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if os.sys.platform == "darwin" else usage * 1024)


def _resource_report(started_wall: datetime, started_clock: float, started_cpu: float, initial_rss: int) -> dict[str, Any]:
    return {
        "started_at_utc": started_wall.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started_clock, 3),
        "cpu_seconds": round(time.process_time() - started_cpu, 3),
        "peak_rss_bytes": _peak_rss_bytes(),
        "rss_at_start_bytes": initial_rss,
    }

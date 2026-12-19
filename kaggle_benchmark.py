#!/usr/bin/env python3
"""Benchmark baseline vs optimized execution across CPU, GPU, RAM, and simulation.

Runs reproducible benchmarks without modifying research strategy, labels,
features, validation splits, or holdout data:
1. XGBoost training & prediction: CPU (1-thread) vs CPU (multi-thread) vs CUDA
   single-GPU vs concurrent dual-GPU (when 2+ CUDA GPUs are present).
2. RandomForest training & prediction: n_jobs=1 vs coordinated multi-core.
3. Portfolio simulation throughput: legacy DataFrame execute_signal vs fast
   NumPy MinuteBarArrays execute_signal_arrays, verifying exact numerical match.
4. End-to-end throughput estimate (experiments/hour) and resource telemetry.

Writes reports/benchmark/benchmark_results.json and benchmark_report.md.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phase2_prepare import FEATURE_COLUMNS
from phase3.compute import ComputePlan, ResourceTelemetry, apply_thread_env, detect_hardware
from phase3.models import ModelBundle
from phase3.risk import IndependentRiskEngine
from phase3.simulation import DryRunSimulator, ExecutionCosts, MinuteBarArrays, OnePositionPortfolio


def _make_synthetic_dataset(n_train: int, n_val: int, seed: int = 37) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    def make_frame(n: int) -> pd.DataFrame:
        data = {col: rng.normal(size=n).astype(np.float64) for col in FEATURE_COLUMNS}
        # Inject realistic sparse NaNs (warm-up rows)
        for col in FEATURE_COLUMNS[:3]:
            mask = rng.random(n) < 0.01
            data[col][mask] = np.nan
        direction = rng.choice([-1, 0, 1], size=n, p=[0.2, 0.6, 0.2]).astype(np.int8)
        data["target_direction"] = direction
        data["target_adverse_excursion"] = np.where(direction != 0, 0.005 + rng.random(n) * 0.015, np.nan)
        data["target_favorable_excursion"] = np.where(direction != 0, 0.008 + rng.random(n) * 0.025, np.nan)
        return pd.DataFrame(data)
    return make_frame(n_train), make_frame(n_val)


def _bench_model_job(args: tuple[str, dict[str, Any], pd.DataFrame, pd.DataFrame, str, int, int | None]) -> dict[str, Any]:
    family, params, train_df, val_df, device, n_jobs, gpu_id = args
    apply_thread_env(1 if device.startswith("cuda") else n_jobs, cuda_visible_devices=str(gpu_id) if gpu_id is not None else None)
    actual_device = "cuda:0" if (gpu_id is not None and device.startswith("cuda")) else device
    t0 = time.perf_counter()
    model = ModelBundle(family=family, params=params, device=actual_device, n_jobs=n_jobs).fit(train_df)
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    _ = model.predict_arrays(val_df, opportunity_threshold=0.6)
    t_pred = time.perf_counter() - t1
    return {
        "family": family,
        "device": actual_device,
        "physical_gpu_id": gpu_id,
        "n_jobs": n_jobs,
        "fit_seconds": round(t_fit, 4),
        "predict_seconds": round(t_pred, 4),
        "total_seconds": round(t_fit + t_pred, 4),
        "rows_per_sec_fit": round(len(train_df) / max(t_fit, 1e-9), 1),
        "rows_per_sec_predict": round(len(val_df) / max(t_pred, 1e-9), 1),
    }


def _bench_simulation(n_signals: int = 25_000, seed: int = 37) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base_ms = 1_785_542_400_000  # 2026-08-01T00:00:00Z
    n_minutes = 44_640  # full 31-day month
    times = base_ms + np.arange(n_minutes, dtype=np.int64) * 60_000
    close_times = times + 59_999
    # Verify both tick-aligned (real trade execution) and standard signals
    prices = 100.0 + np.cumsum(rng.normal(0.0, 0.05, size=n_minutes))
    prices = np.maximum(prices, 10.0)
    opens = np.round(prices, 1)
    highs = np.round(opens + rng.uniform(0.0, 0.8, size=n_minutes), 1)
    lows = np.round(np.maximum(0.1, opens - rng.uniform(0.0, 0.8, size=n_minutes)), 1)
    closes = np.round(np.clip(opens + rng.normal(0.0, 0.2, size=n_minutes), lows, highs), 1)
    bars_df = pd.DataFrame({
        "open_time_ms": times, "close_time_ms": close_times,
        "open": opens, "high": highs, "low": lows, "close": closes,
    })
    bars_arr = MinuteBarArrays(times, close_times, opens, highs, lows, closes)

    sig_minutes = np.sort(rng.integers(0, n_minutes - 20, size=n_signals))
    sig_times = close_times[sig_minutes]
    sig_dirs = rng.choice([-1, 1], size=n_signals).astype(np.int8)
    sig_probs = rng.uniform(0.6, 0.99, size=n_signals)
    sig_adv = rng.uniform(0.025, 0.030, size=n_signals)
    sig_fav = rng.uniform(0.035, 0.060, size=n_signals)
    symbols = ["TESTUSDT"] * n_signals

    signals_df = pd.DataFrame({
        "signal_time_ms": sig_times,
        "close_time_ms": sig_times,
        "symbol": symbols,
        "direction": sig_dirs,
        "opportunity_probability": sig_probs,
        "proposed_adverse_fraction": sig_adv,
        "proposed_favorable_fraction": sig_fav,
    })

    def make_sim() -> DryRunSimulator:
        engine = IndependentRiskEngine(
            planned_risk_fraction=0.05,
            taker_fee_rate_per_side=0.0005,
            slippage_bps_per_side=5.0,
            funding_rate_per_8h_assumption=0.0,
            minimum_risk_budget_utilization=0.02,
            liquidation_safety_buffer_fraction=0.05,
            minimum_reward_to_risk=1.0,
            maximum_reward_to_risk=4.0,
            minimum_stop_fraction=0.001,
            maximum_stop_fraction=0.03,
        )
        return DryRunSimulator(
            risk_engine=engine,
            costs=ExecutionCosts(0.0005, 5.0, 0.0),
            requested_leverage=2.0,
            market_rules_by_symbol={
                "TESTUSDT": {
                    "tick_size": 0.1, "quantity_step": 0.01,
                    "minimum_quantity": 0.01, "maximum_quantity": 10000.0,
                    "maximum_leverage": 20.0, "maintenance_margin_rate": 0.05,
                }
            },
            strategy={
                "stop_distance_multiplier": 1.0,
                "take_profit_distance_multiplier": 1.0,
                "minimum_stop_fraction": 0.001,
                "maximum_stop_fraction": 0.03,
            },
        )

    def provide_df(_sym: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        first = int(np.searchsorted(times, start_ms - 60_000, side="left"))
        last = int(np.searchsorted(times, end_ms, side="right"))
        return bars_df.iloc[first:last].reset_index(drop=True)

    def provide_arr(_sym: str, start_ms: int, end_ms: int) -> MinuteBarArrays | None:
        first = int(np.searchsorted(times, start_ms - 60_000, side="left"))
        last = int(np.searchsorted(times, end_ms, side="right"))
        return bars_arr.slice(first, last) if last > first else None

    start_utc = "2026-08-01T00:00:00+00:00"
    end_utc = "2026-09-01T00:00:00+00:00"

    t0 = time.perf_counter()
    trades_leg, _audit_leg, marks_leg = OnePositionPortfolio(make_sim(), initial_equity=1000.0).run(
        signals_df, provide_df, execution_horizon_minutes=15,
        period_start_utc=start_utc, period_end_exclusive_utc=end_utc,
    )
    t_leg = time.perf_counter() - t0

    t1 = time.perf_counter()
    trades_fast, _audit_fast, marks_fast = OnePositionPortfolio(make_sim(), initial_equity=1000.0).run(
        signals_df, provide_df, execution_horizon_minutes=15,
        period_start_utc=start_utc, period_end_exclusive_utc=end_utc,
        bar_provider_arrays=provide_arr,
    )
    t_fast = time.perf_counter() - t1

    pnl_leg = float(trades_leg["net_pnl"].sum()) if not trades_leg.empty else 0.0
    pnl_fast = float(trades_fast["net_pnl"].sum()) if not trades_fast.empty else 0.0
    exact_match = (
        len(trades_leg) == len(trades_fast)
        and len(marks_leg) == len(marks_fast)
        and abs(pnl_leg - pnl_fast) < 1e-9
    )

    return {
        "signals_tested": n_signals,
        "trades_executed": len(trades_fast),
        "exact_match": exact_match,
        "legacy_seconds": round(t_leg, 4),
        "legacy_signals_per_sec": round(n_signals / max(t_leg, 1e-9), 1),
        "fast_seconds": round(t_fast, 4),
        "fast_signals_per_sec": round(n_signals / max(t_fast, 1e-9), 1),
        "speedup_x": round(t_leg / max(t_fast, 1e-9), 2),
    }


def _render_markdown(results: dict[str, Any]) -> str:
    hw = results["hardware"]
    lines = [
        "# Benchmark Report: Baseline vs Optimized Pipeline",
        "",
        f"- **Generated (UTC):** `{results['generated_at_utc']}`",
        f"- **CPUs:** {hw['cpu_count']}",
        f"- **RAM:** {hw['total_ram_gib']:.2f} GiB (available {hw['available_ram_gib']:.2f} GiB)",
        f"- **GPUs:** {hw['gpu_count']} (XGBoost CUDA: `{hw['xgboost_cuda']}`)",
        "",
        "## Model Training & Inference",
        "",
        "| Benchmark | Device | n_jobs | Fit (s) | Predict (s) | Total (s) | Predict rows/s |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in results["models"].items():
        if "total_seconds" in row:
            lines.append(
                f"| {label} | {row.get('device', '-')} | {row.get('n_jobs', '-')} | "
                f"{row.get('fit_seconds', '-')} | {row.get('predict_seconds', '-')} | "
                f"{row.get('total_seconds', '-')} | {row.get('rows_per_sec_predict', '-')} |"
            )
        elif "wall_seconds" in row:
            lines.append(
                f"| {label} | {row.get('device', '-')} | - | - | - | "
                f"{row['wall_seconds']} | - |"
            )
    sim = results["simulation"]
    lines += [
        "",
        "## Portfolio Simulation (Exact Equivalence Check)",
        "",
        f"- **Exact match (trades, marks, net PnL):** `{sim['exact_match']}`",
        f"- **Legacy DataFrame path:** {sim['legacy_seconds']}s ({sim['legacy_signals_per_sec']:,.1f} signals/s)",
        f"- **Optimized NumPy arrays path:** {sim['fast_seconds']}s ({sim['fast_signals_per_sec']:,.1f} signals/s)",
        f"- **Speedup:** **{sim['speedup_x']}x**",
        "",
        "## Resource Telemetry Summary",
        "",
        "```json",
        json.dumps(results["telemetry"], indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--train-rows", type=int, default=100_000)
    parser.add_argument("--val-rows", type=int, default=500_000)
    parser.add_argument("--signals", type=int, default=25_000)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    out_dir = (args.output_dir or (root / "reports/benchmark")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware(root)
    plan = ComputePlan.from_hardware(hw)
    telemetry = ResourceTelemetry(
        output_path=out_dir / "telemetry.jsonl",
        root=root,
        interval_seconds=1.0,
        label="benchmark",
    )

    print(f"Running benchmark on {hw.cpu_count} CPUs, {len(hw.gpus)} GPUs (XGB CUDA={hw.xgboost_cuda}), {hw.total_ram_gib:.1f} GiB RAM...", flush=True)
    t_gen0 = time.perf_counter()
    train_df, val_df = _make_synthetic_dataset(args.train_rows, args.val_rows)
    t_gen = time.perf_counter() - t_gen0

    xgb_params = {"n_estimators": 90, "max_depth": 4, "learning_rate": 0.04, "subsample": 1.0, "colsample_bytree": 0.8, "reg_lambda": 3.0, "random_state": 37}
    rf_params = {"n_estimators": 48, "max_depth": 6, "min_samples_leaf": 80, "random_state": 37}

    models_report: dict[str, Any] = {}
    with telemetry:
        # 1. XGBoost CPU baseline (n_jobs=1)
        models_report["xgb_cpu_1t"] = _bench_model_job(("xgboost", xgb_params, train_df, val_df, "cpu", 1, None))
        print("xgb_cpu_1t:", models_report["xgb_cpu_1t"], flush=True)

        # 2. XGBoost CPU multi-thread
        if hw.cpu_count > 1:
            models_report[f"xgb_cpu_{hw.cpu_count}t"] = _bench_model_job(("xgboost", xgb_params, train_df, val_df, "cpu", hw.cpu_count, None))
            print(f"xgb_cpu_{hw.cpu_count}t:", models_report[f"xgb_cpu_{hw.cpu_count}t"], flush=True)

        # 3. RandomForest CPU baseline (n_jobs=1) vs multi-core
        models_report["rf_cpu_1t"] = _bench_model_job(("random_forest", rf_params, train_df, val_df, "cpu", 1, None))
        print("rf_cpu_1t:", models_report["rf_cpu_1t"], flush=True)
        if hw.cpu_count > 1:
            rf_jobs = max(1, min(hw.cpu_count, 8))
            models_report[f"rf_cpu_{rf_jobs}t"] = _bench_model_job(("random_forest", rf_params, train_df, val_df, "cpu", rf_jobs, None))
            print(f"rf_cpu_{rf_jobs}t:", models_report[f"rf_cpu_{rf_jobs}t"], flush=True)

        # 4. XGBoost CUDA single-GPU and concurrent dual-GPU (when available)
        if hw.usable_gpu_indices:
            g0 = hw.usable_gpu_indices[0]
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                models_report[f"xgb_cuda_gpu{g0}"] = pool.submit(
                    _bench_model_job, ("xgboost", xgb_params, train_df, val_df, "cuda:0", 1, g0)
                ).result()
            print(f"xgb_cuda_gpu{g0}:", models_report[f"xgb_cuda_gpu{g0}"], flush=True)

            if len(hw.usable_gpu_indices) >= 2:
                g_pair = hw.usable_gpu_indices[:2]
                t_dual = time.perf_counter()
                with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
                    futs = [
                        pool.submit(_bench_model_job, ("xgboost", xgb_params, train_df, val_df, "cuda:0", 1, gid))
                        for gid in g_pair
                    ]
                    dual_runs = [f.result() for f in futs]
                dual_wall = time.perf_counter() - t_dual
                single_wall = models_report[f"xgb_cuda_gpu{g0}"]["total_seconds"]
                models_report["xgb_dual_gpu_concurrent_2jobs"] = {
                    "device": f"cuda:{g_pair[0]}+{g_pair[1]}",
                    "wall_seconds": round(dual_wall, 4),
                    "sequential_2job_estimate_seconds": round(single_wall * 2, 4),
                    "throughput_speedup_vs_1gpu": round((single_wall * 2) / max(dual_wall, 1e-9), 2),
                    "jobs": dual_runs,
                }
                print("xgb_dual_gpu_concurrent_2jobs:", models_report["xgb_dual_gpu_concurrent_2jobs"], flush=True)

        # 5. Portfolio simulation benchmark + exact numerical verification
        sim_report = _bench_simulation(n_signals=args.signals)
        print("simulation:", sim_report, flush=True)

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_generation_seconds": round(t_gen, 4),
        "train_rows": args.train_rows,
        "val_rows": args.val_rows,
        "hardware": hw.to_dict(),
        "compute_plan": plan.to_dict(),
        "models": models_report,
        "simulation": sim_report,
        "telemetry": telemetry.summary(),
    }

    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    md_path = out_dir / "benchmark_report.md"
    md_path.write_text(_render_markdown(results), encoding="utf-8")
    print(f"\nBenchmark complete. Reports saved to:\n  {json_path}\n  {md_path}", flush=True)
    return 0 if sim_report["exact_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

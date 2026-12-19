from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phase2_prepare import FEATURE_COLUMNS
from phase3.compute import ComputePlan, GIB, GPUDevice, HardwareProfile, build_worker_env
from phase3.experiments import ExperimentStore
from phase3.models import ModelBundle
from phase3.risk import IndependentRiskEngine
from phase3.runner import SQLiteSignalStream, _execute_development_batch_parallel, _trial_id
from phase3.simulation import DryRunSimulator, ExecutionCosts, MinuteBarArrays, OnePositionPortfolio


def _kaggle_hw(*, gpus: int = 2, cpus: int = 4, ram_gib: float = 30.0, cuda: bool = True) -> HardwareProfile:
    devices = tuple(
        GPUDevice(index=i, name="Tesla T4", memory_total_mib=15360, memory_free_mib=15000)
        for i in range(gpus)
    )
    return HardwareProfile(
        cpu_count=cpus,
        total_ram_bytes=int(ram_gib * GIB),
        available_ram_bytes=int((ram_gib - 1.0) * GIB),
        disk_free_bytes=int(57.6 * GIB),
        gpus=devices,
        xgboost_cuda=cuda,
        is_kaggle=True,
    )


def test_compute_plan_utilizes_both_t4_gpus_and_cpus_on_kaggle():
    plan = ComputePlan.from_hardware(_kaggle_hw(gpus=2, cpus=4, ram_gib=30.0, cuda=True))
    assert plan.phase3_gpu_indices == (0, 1)
    assert plan.phase3_cpu_workers >= 2
    assert plan.phase3_total_workers == 4
    assert plan.threads_per_worker * plan.phase3_total_workers <= 4
    assert plan.cleanup_fragments is True
    assert plan.ram_cache_bars is True
    assert plan.eval_batch_size == 250_000
    assert plan.phase1_download_concurrency >= 4
    assert plan.phase2_workers == 4
    assert plan.memory_budget_bytes == pytest.approx(30.0 * GIB * 0.90)


def test_compute_plan_cpu_only_avoids_oversubscription():
    hw = _kaggle_hw(gpus=2, cpus=8, ram_gib=16.0, cuda=False)
    plan = ComputePlan.from_hardware(hw)
    assert plan.phase3_gpu_indices == ()
    assert plan.phase3_cpu_workers == plan.phase3_total_workers
    assert plan.threads_per_worker * plan.phase3_total_workers <= hw.cpu_count
    assert plan.estimator_n_jobs == plan.threads_per_worker


def test_build_worker_env_sets_cuda_and_thread_limits():
    env = build_worker_env(num_threads=2, cuda_visible_devices="1", base_env={"PATH": "/usr/bin"})
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "2"
    assert env["MKL_NUM_THREADS"] == "2"
    assert env["NUMEXPR_NUM_THREADS"] == "2"
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["PYTHONUNBUFFERED"] == "1"


@pytest.mark.parametrize("family", ["xgboost", "random_forest", "baseline"])
def test_predict_arrays_matches_dataframe_predict_with_nans_and_infs(family):
    rng = np.random.default_rng(17)
    n = 180
    frame = pd.DataFrame({col: rng.normal(size=n) for col in FEATURE_COLUMNS})
    frame.loc[0, FEATURE_COLUMNS[0]] = np.nan
    frame.loc[1, FEATURE_COLUMNS[1]] = np.inf
    frame.loc[2, FEATURE_COLUMNS[2]] = -np.inf
    frame["target_direction"] = np.where(np.arange(n) % 3 == 0, 1, np.where(np.arange(n) % 3 == 1, -1, 0))
    frame["target_adverse_excursion"] = np.where(frame.target_direction.ne(0), 0.02 + rng.random(n) * 0.01, np.nan)
    frame["target_favorable_excursion"] = np.where(frame.target_direction.ne(0), 0.04 + rng.random(n) * 0.01, np.nan)

    model = ModelBundle(
        family=family,
        params={"n_estimators": 8, "max_depth": 3, "min_samples_leaf": 4, "random_state": 11},
        device="cpu",
        n_jobs=1,
    ).fit(frame)

    test_frame = frame.iloc[:40].copy()
    df_pred = model.predict(test_frame, opportunity_threshold=0.35)
    direction, p_long, p_short, quality, adv, fav = model.predict_arrays(test_frame, opportunity_threshold=0.35)

    np.testing.assert_array_equal(direction, df_pred["direction"].to_numpy())
    np.testing.assert_allclose(p_long, df_pred["probability_long"].to_numpy(), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(p_short, df_pred["probability_short"].to_numpy(), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(quality, df_pred["opportunity_probability"].to_numpy(), rtol=1e-6, atol=1e-7)
    active = direction != 0
    if active.any():
        np.testing.assert_allclose(adv[active], df_pred["proposed_adverse_fraction"].to_numpy()[active], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(fav[active], df_pred["proposed_favorable_fraction"].to_numpy()[active], rtol=1e-6, atol=1e-7)


def test_fast_array_simulation_and_sqlite_tuples_match_legacy_exactly(tmp_path):
    rng = np.random.default_rng(42)
    base_ms = 1_785_542_400_000
    n_minutes = 5_000
    times = base_ms + np.arange(n_minutes, dtype=np.int64) * 60_000
    # Inject a realistic 1-minute data gap to test data_gap_exit equivalence.
    times[1200:] += 60_000
    close_times = times + 59_999
    prices = 100.0 + np.cumsum(rng.normal(0.0, 0.15, size=n_minutes))
    opens = np.round(np.maximum(10.0, prices), 1)
    highs = np.round(opens + rng.uniform(0.0, 1.5, size=n_minutes), 1)
    lows = np.round(np.maximum(0.1, opens - rng.uniform(0.0, 1.5, size=n_minutes)), 1)
    closes = np.round(np.clip(opens + rng.normal(0.0, 0.3, size=n_minutes), lows, highs), 1)
    bars_df = pd.DataFrame({
        "open_time_ms": times, "close_time_ms": close_times,
        "open": opens, "high": highs, "low": lows, "close": closes,
    })
    bars_arr = MinuteBarArrays(times, close_times, opens, highs, lows, closes)

    n_signals = 400
    sig_idx = np.sort(rng.integers(0, n_minutes - 20, size=n_signals))
    sig_rows = [
        (
            int(close_times[i]),
            "TESTUSDT",
            int(rng.choice([-1, 1])),
            float(rng.uniform(0.6, 0.99)),
            float(rng.uniform(0.005, 0.025)),
            float(rng.uniform(0.01, 0.05)),
        )
        for i in sig_idx
    ]

    rule = {
        "tick_size": 0.1, "quantity_step": 0.01,
        "minimum_quantity": 0.01, "maximum_quantity": 1000.0,
        "maximum_leverage": 20.0, "maintenance_margin_rate": 0.05,
    }

    def make_sim() -> DryRunSimulator:
        return DryRunSimulator(
            risk_engine=IndependentRiskEngine(
                planned_risk_fraction=0.05,
                taker_fee_rate_per_side=0.0005,
                slippage_bps_per_side=5.0,
                funding_rate_per_8h_assumption=0.0001,
                minimum_risk_budget_utilization=0.02,
                liquidation_safety_buffer_fraction=0.05,
                minimum_reward_to_risk=1.0,
                maximum_reward_to_risk=4.0,
                minimum_stop_fraction=0.001,
                maximum_stop_fraction=0.03,
            ),
            costs=ExecutionCosts(0.0005, 5.0, 0.0001),
            requested_leverage=2.0,
            market_rules_by_symbol={"TESTUSDT": rule},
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

    signals_df = pd.DataFrame(
        sig_rows,
        columns=[
            "signal_time_ms", "symbol", "direction",
            "opportunity_probability", "proposed_adverse_fraction", "proposed_favorable_fraction",
        ],
    )
    signals_df["close_time_ms"] = signals_df["signal_time_ms"]
    trades_leg, audit_leg, marks_leg = OnePositionPortfolio(make_sim(), initial_equity=1000.0).run(
        signals_df, provide_df, execution_horizon_minutes=15,
        period_start_utc="2026-08-01T00:00:00+00:00",
        period_end_exclusive_utc="2026-09-01T00:00:00+00:00",
    )

    with SQLiteSignalStream(tmp_path / "signals.sqlite") as stream:
        stream.add_many(sig_rows)
        stream.finish()
        trades_fast, audit_fast, marks_fast = OnePositionPortfolio(make_sim(), initial_equity=1000.0).run(
            stream, provide_df, execution_horizon_minutes=15,
            period_start_utc="2026-08-01T00:00:00+00:00",
            period_end_exclusive_utc="2026-09-01T00:00:00+00:00",
            bar_provider_arrays=provide_arr,
        )

    assert len(trades_fast) > 0
    pd.testing.assert_frame_equal(trades_fast, trades_leg, check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(marks_fast, marks_leg, check_exact=False, rtol=1e-12, atol=1e-12)
    assert len(audit_fast) == len(audit_leg)


def test_parallel_scheduler_distributes_gpu_and_cpu_jobs_with_single_writer(tmp_path, monkeypatch):
    from phase3 import runner as phase3_runner
    from phase3 import parallel as phase3_parallel

    dispatched: list[tuple[str, str, int | None]] = []

    def fake_cache(root, config, *, fold_month, split, workers=1, cleanup_fragments=False):
        t = tmp_path / f"{fold_month}-train.parquet"
        e = tmp_path / f"{fold_month}-eval.parquet"
        t.write_bytes(b"")
        e.write_bytes(b"")
        return t, e, {"evaluation_rows": 100, "training_stride": 1}

    def fake_worker(payload):
        family = payload["candidate"]["family"]
        fold_month = payload["fold_month"]
        gpu_id = payload["gpu_id"]
        dispatched.append((family, fold_month, gpu_id))
        tdir = Path(payload["trial_dir"])
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "trades.csv").write_text("")
        (tdir / "risk_audit.csv").write_text("")
        (tdir / "daily_equity.csv").write_text("date_utc,equity,daily_net_roi\n2026-08-01,1000,0\n")
        return {
            "status": "complete",
            "candidate_index": payload["candidate_index"],
            "fold_month": fold_month,
            "trial_id": payload["trial_id"],
            "trial_dir": str(tdir),
            "gpu_id": gpu_id,
            "elapsed_seconds": 0.01,
            "metrics": {
                "fold_month": fold_month,
                "model_family": family,
                "average_daily_net_roi": 0.01,
                "days_in_period": 30,
                "trade_count": 0,
                "maximum_drawdown": 0.0,
                "status": "complete",
                "compute": {"device": f"cuda:0" if gpu_id is not None else "cpu", "physical_gpu_id": gpu_id},
            },
        }

    # Replace ProcessPoolExecutor with in-process sequential fake for deterministic unit testing.
    class FakeFuture:
        def __init__(self, result):
            self._result = result
        def result(self):
            return self._result
        def cancel(self):
            return False

    class FakePool:
        def __init__(self, max_workers, mp_context=None):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_exc):
            pass
        def submit(self, fn, payload):
            return FakeFuture(fn(payload))

    monkeypatch.setattr(phase3_runner, "build_fold_cache", fake_cache)
    monkeypatch.setattr(phase3_parallel, "run_trial_fold_worker", fake_worker)
    monkeypatch.setattr(phase3_runner.concurrent.futures, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(phase3_runner.concurrent.futures, "wait", lambda futs, timeout=1.0, return_when=None: (set(futs), set()))

    plan = ComputePlan.from_hardware(_kaggle_hw(gpus=2, cpus=4, ram_gib=30.0, cuda=True))
    config = {
        "acceptance": {"development_average_daily_net_roi_min": 0.30},
        "paths": {"output_directory": str(tmp_path / "out")},
        "resources": {"random_seed": 37},
    }
    candidates = [
        {"family": "xgboost", "n_estimators": 10},
        {"family": "random_forest", "n_estimators": 10},
        {"family": "baseline"},
    ]
    folds = ["2026-08", "2026-09"]
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "experiments.sqlite"

    with ExperimentStore(db_path) as store:
        results, _best, exhausted = _execute_development_batch_parallel(
            tmp_path, config, store, candidates, folds, plan,
            output_dir=out_dir, store_path=db_path,
        )
        assert not exhausted
        assert len(results) == 3
        assert all(r["status"] == "complete" and r["fold_count_complete"] == 2 for r in results)
        # Verify BOTH T4 GPUs received XGBoost jobs and RF/baseline ran on CPU!
        xgb_gpus = {gid for fam, _f, gid in dispatched if fam == "xgboost"}
        cpu_gpus = {gid for fam, _f, gid in dispatched if fam in {"random_forest", "baseline"}}
        assert xgb_gpus == {0, 1}
        assert cpu_gpus == {None}
        # Verify all 6 trials persisted in ExperimentStore SQLite
        assert len(store.trials(status="complete")) == 6

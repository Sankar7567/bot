from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from phase2_prepare import FEATURE_COLUMNS
from phase3.config import IncompleteConfiguration, load_config, validate_config
from phase3.experiments import ExperimentStore, HoldoutAlreadyConsumed
from phase3.labels import build_excursion_labels
from phase3.metrics import calculate_performance
from phase3.models import ModelBundle, propose_levels
from phase3.reporting import write_reports
from phase3.risk import IndependentRiskEngine
from phase3 import runner as phase3_runner
from phase3.simulation import DryRunSimulator, ExecutionCosts, OnePositionPortfolio
from phase3 import simulation as phase3_simulation
from phase3_research import _development_search_action
from phase3.walkforward import (
    chronological_training_mask,
    chronological_validation_mask,
    generate_expanding_folds,
)


def _engine(**overrides):
    values = {
        "planned_risk_fraction": 0.05,
        "taker_fee_rate_per_side": 0.0004,
        "slippage_bps_per_side": 2.0,
        "funding_rate_per_8h_assumption": 0.001,
        "minimum_risk_budget_utilization": 0.95,
        "liquidation_safety_buffer_fraction": 0.05,
        "minimum_reward_to_risk": 1.0,
        "maximum_reward_to_risk": 4.0,
        "minimum_stop_fraction": 0.01,
        "maximum_stop_fraction": 0.1,
    }
    values.update(overrides)
    return IndependentRiskEngine(**values)


def _rule(**overrides):
    values = {
        "tick_size": 0.1,
        "quantity_step": 0.01,
        "minimum_quantity": 0.01,
        "maximum_quantity": 100.0,
        "maximum_leverage": 20.0,
        "maintenance_margin_rate": 0.005,
    }
    values.update(overrides)
    return values


def _bars(base_ms: int, rows: list[tuple[float, float, float, float]], *, gaps: set[int] | None = None) -> pd.DataFrame:
    gaps = gaps or set()
    result = []
    offset = 0
    for index, (open_price, high, low, close) in enumerate(rows):
        if index in gaps:
            offset += 60_000
        open_ms = base_ms + (index + 1) * 60_000 + offset
        result.append({
            "open_time_ms": open_ms, "close_time_ms": open_ms + 59_999,
            "open": open_price, "high": high, "low": low, "close": close,
        })
    return pd.DataFrame(result)


def _simulator(*, rules=None, engine=None):
    return DryRunSimulator(
        risk_engine=engine or _engine(),
        costs=ExecutionCosts(0.0004, 2.0, 0.001),
        requested_leverage=2.0,
        market_rules_by_symbol=rules if rules is not None else {"TESTUSDT": _rule()},
        strategy={
            "stop_distance_multiplier": 1.0,
            "take_profit_distance_multiplier": 1.0,
            "minimum_stop_fraction": 0.01,
            "maximum_stop_fraction": 0.1,
        },
    )


def test_portfolio_simulation_reports_progress_for_large_signal_stream():
    class StubSimulator:
        def execute_signal(self, signal, _bars, **_kwargs):
            return (
                {"exit_time_ms": 1, "net_pnl": 1.0, "daily_marks": []},
                {"symbol": signal["symbol"], "approved": True},
            )

    signals = pd.DataFrame({
        "signal_time_ms": np.zeros(100_000, dtype="int64"),
        "opportunity_probability": np.ones(100_000),
        "symbol": ["TESTUSDT"] * 100_000,
    })
    updates = []
    portfolio = OnePositionPortfolio(StubSimulator(), initial_equity=1_000.0)

    portfolio.run(
        signals, lambda *_args: pd.DataFrame(), execution_horizon_minutes=1,
        period_start_utc="2026-08-01T00:00:00Z",
        period_end_exclusive_utc="2026-09-01T00:00:00Z",
        progress_callback=updates.append,
    )

    assert updates[0]["signals_processed"] == 100_000
    assert updates[0]["signals_total"] == 100_000
    assert updates[-1]["complete"] is True
    assert updates[-1]["busy_signals_skipped"] == 99_999


def test_portfolio_simulation_checks_for_termination_during_signal_walk(monkeypatch):
    class StubSimulator:
        def execute_signal(self, signal, _bars, **_kwargs):
            return (
                {"exit_time_ms": 1, "net_pnl": 1.0, "daily_marks": []},
                {"symbol": signal["symbol"], "approved": True},
            )

    checks = 0

    def request_stop():
        nonlocal checks
        checks += 1
        raise phase3_runner.GracefulTermination("test stop")

    monkeypatch.setattr(phase3_simulation, "check_termination", request_stop)
    signals = pd.DataFrame({
        "signal_time_ms": np.zeros(5_000, dtype="int64"),
        "opportunity_probability": np.ones(5_000),
        "symbol": ["TESTUSDT"] * 5_000,
    })
    portfolio = OnePositionPortfolio(StubSimulator(), initial_equity=1_000.0)

    with pytest.raises(phase3_runner.GracefulTermination, match="test stop"):
        portfolio.run(
            signals, lambda *_args: pd.DataFrame(), execution_horizon_minutes=1,
            period_start_utc="2026-08-01T00:00:00Z",
            period_end_exclusive_utc="2026-09-01T00:00:00Z",
        )

    assert checks == 1


def test_minute_bar_provider_caches_compact_sorted_bars_and_slices_by_index(tmp_path, monkeypatch):
    base_ms = int(pd.Timestamp("2026-08-01T00:00:00Z").timestamp() * 1000)
    timestamps = [base_ms + minute * 60_000 for minute in range(6)]
    raw = pd.DataFrame({
        "open_time_ms": timestamps,
        "open": [100.0 + i for i in range(6)],
        "high": [102.0 + i for i in range(6)],
        "low": [99.0 + i for i in range(6)],
        "close": [101.0 + i for i in range(6)],
        "volume": [10.0] * 6,
        "close_time_ms": [value + 59_999 for value in timestamps],
        "quote_asset_volume": [1_000.0] * 6,
        "number_of_trades": [1] * 6,
        "taker_buy_base_asset_volume": [5.0] * 6,
        "taker_buy_quote_asset_volume": [500.0] * 6,
        "ignore": ["0"] * 6,
        "symbol": ["TESTUSDT"] * 6,
    })
    source = tmp_path / "TESTUSDT-1m-2026-08.parquet"
    raw.to_parquet(source, index=False)
    monkeypatch.setattr(phase3_runner, "source_path_for", lambda *_args: source)
    original_standardize = phase3_runner.standardize_1m
    standardize_calls = 0

    def counted_standardize(frame, symbol):
        nonlocal standardize_calls
        standardize_calls += 1
        return original_standardize(frame, symbol)

    monkeypatch.setattr(phase3_runner, "standardize_1m", counted_standardize)
    provide = phase3_runner._minute_bar_provider(tmp_path, split="DEVELOPMENT")

    first = provide("TESTUSDT", base_ms + 2 * 60_000, base_ms + 4 * 60_000)
    second = provide("TESTUSDT", base_ms + 3 * 60_000, base_ms + 5 * 60_000)

    assert first["open_time_ms"].tolist() == timestamps[1:5]
    assert second["open_time_ms"].tolist() == timestamps[2:6]
    assert set(first.columns) == {"open_time_ms", "close_time_ms", "open", "high", "low", "close"}
    assert standardize_calls == 1


def _signal(base_ms: int, **overrides):
    result = {
        "symbol": "TESTUSDT", "feature_time_utc": pd.to_datetime(base_ms + 59_999, unit="ms", utc=True).isoformat(),
        "direction": 1, "opportunity_probability": 0.8,
        "proposed_adverse_fraction": 0.03, "proposed_favorable_fraction": 0.06,
    }
    result.update(overrides)
    return result


def _complete_config():
    config = load_config("phase3_config.json")
    config["data"].update({"timeframe": "1m", "initial_equity": 1000})
    config["strategy"].update({
        "prediction_horizon_bars": 2, "entry_policy": "probability_threshold",
        "minimum_directional_return": 0.001, "opportunity_probability_threshold": 0.6,
        "stop_distance_multiplier": 1.0, "take_profit_distance_multiplier": 1.0,
        "minimum_stop_fraction": 0.01, "maximum_stop_fraction": 0.1,
        "minimum_reward_to_risk": 1.0, "maximum_reward_to_risk": 4.0,
    })
    config["portfolio"].update({"max_open_positions": 1, "candidate_selection_policy": "highest_probability_then_symbol"})
    config["risk"].update({"requested_leverage": 2.0, "liquidation_safety_buffer_fraction": 0.05, "minimum_risk_budget_utilization": 0.95})
    config["costs"].update({"taker_fee_rate_per_side": 0.0004, "slippage_bps_per_side": 2.0, "funding_rate_per_8h_assumption": 0.0})
    config["market_rules_by_symbol"] = {"TESTUSDT": _rule()}
    return config


def test_config_reports_required_strategy_and_market_rules(tmp_path):
    config = load_config("phase3_config.json")
    # Keep this validation test independent of the checked-in live research config.
    config["strategy"].pop("prediction_horizon_bars", None)
    config.pop("market_rules_by_symbol", None)
    missing = validate_config(config, require_complete=False)
    assert "strategy.prediction_horizon_bars" in missing
    assert "market_rules_by_symbol" in missing
    with pytest.raises(IncompleteConfiguration):
        validate_config(config)


def test_fully_specified_config_passes_all_fixed_boundary_and_budget_checks():
    config = _complete_config()
    assert validate_config(config) == []
    config["strategy"]["maximum_stop_fraction"] = 0
    with pytest.raises(ValueError, match="stop_fraction"):
        validate_config(config, require_complete=False)


def test_forward_labels_use_future_only_as_targets_and_enforce_gap_purge():
    base = 1_780_272_000_000
    frame = pd.DataFrame({
        "symbol": ["TESTUSDT"] * 6,
        "open_time_ms": [base + i * 60_000 for i in range(6)],
        "close_time_ms": [base + i * 60_000 + 59_999 for i in range(6)],
        "open": [100, 100, 101, 101, 100, 100],
        "high": [101, 102, 104, 102, 101, 101],
        "low": [99, 99, 100, 99, 99, 99],
        "close": [100, 101, 103, 100, 100, 100],
        **{feature: np.arange(6, dtype="float64") for feature in FEATURE_COLUMNS},
    })
    labels = build_excursion_labels(frame, horizon_bars=2, interval_ms=60_000, minimum_directional_return=0.01, round_trip_cost_fraction=0)
    first = labels.loc[labels.open_time_ms.eq(base)].iloc[0]
    assert first.target_direction == 1
    assert first.target_adverse_excursion == pytest.approx(0.01)
    assert first.target_favorable_excursion == pytest.approx(0.04)
    assert first.label_end_time_ms == base + 2 * 60_000 + 59_999
    assert not ({"target_direction", "target_adverse_excursion", "target_favorable_excursion", "label_end_time_ms"} & set(FEATURE_COLUMNS))

    gap_frame = frame.copy()
    gap_frame.loc[2:, "open_time_ms"] += 60_000
    gap_labels = build_excursion_labels(gap_frame, horizon_bars=2, interval_ms=60_000, minimum_directional_return=0, round_trip_cost_fraction=0)
    assert base not in set(gap_labels.open_time_ms)


@pytest.mark.parametrize("direction,expected_stop_side,expected_target_side", [(1, "below", "above"), (-1, "above", "below")])
def test_ml_level_proposals_bracket_entry(direction, expected_stop_side, expected_target_side):
    levels = propose_levels(direction, 100.0, 0.02, 0.05, stop_multiplier=1, take_profit_multiplier=1.2, minimum_stop_fraction=0.01, maximum_stop_fraction=0.08)
    if expected_stop_side == "below":
        assert levels["stop_loss"] < 100 < levels["take_profit"]
    else:
        assert levels["take_profit"] < 100 < levels["stop_loss"]


def test_missing_or_invalid_ml_levels_are_not_proposed():
    missing = propose_levels(0, 100, 0.02, 0.05, stop_multiplier=1, take_profit_multiplier=1, minimum_stop_fraction=0.01, maximum_stop_fraction=0.08)
    assert missing == {"stop_loss": None, "take_profit": None}
    non_finite = propose_levels(1, 100, np.nan, 0.05, stop_multiplier=1, take_profit_multiplier=1, minimum_stop_fraction=0.01, maximum_stop_fraction=0.08)
    assert non_finite == {"stop_loss": None, "take_profit": None}


def test_risk_engine_uses_exact_five_percent_budget_and_rounds_quantity_down():
    decision = _engine().approve(
        direction=1, entry_price=100.0, stop_loss=97.01, take_profit=106.09,
        equity=1000.0, requested_leverage=2.0, holding_minutes=60, market_rule=_rule(),
    )
    assert decision.approved
    assert decision.risk_budget == 50.0
    assert decision.stop_loss == 97.0
    assert decision.take_profit == 106.0
    assert decision.quantity == pytest.approx(15.97)
    assert decision.estimated_risk <= decision.risk_budget
    assert decision.risk_utilization >= 0.95
    assert decision.required_margin <= decision.equity
    assert decision.estimated_stop_loss_risk + decision.estimated_fees + decision.estimated_slippage + decision.estimated_funding == pytest.approx(decision.estimated_risk)
    assert decision.estimated_fees > 0 and decision.estimated_slippage > 0 and decision.estimated_funding > 0


def test_risk_engine_requires_levels_and_rejects_wrong_side_or_stop_distance():
    common = dict(equity=1000, requested_leverage=2, holding_minutes=30, market_rule=_rule())
    missing = _engine().approve(direction=1, entry_price=100, stop_loss=None, take_profit=105, **common)
    wrong_side = _engine().approve(direction=1, entry_price=100, stop_loss=101, take_profit=105, **common)
    too_far = _engine().approve(direction=1, entry_price=100, stop_loss=80, take_profit=130, **common)
    off_tick_entry = _engine().approve(direction=1, entry_price=100.05, stop_loss=97, take_profit=106, **common)
    assert not missing.approved and missing.reason == "mandatory_stop_loss_and_take_profit_required"
    assert not wrong_side.approved
    assert not too_far.approved and too_far.reason == "stop_distance_outside_configured_bounds"
    assert not off_tick_entry.approved and off_tick_entry.reason == "entry_price_not_representable_on_exchange_tick"


def test_risk_engine_enforces_leverage_liquidation_and_minimum_quantity():
    common = dict(direction=1, entry_price=100, take_profit=106, equity=1000, holding_minutes=30, market_rule=_rule())
    over_leveraged = _engine().approve(stop_loss=97, requested_leverage=25, **common)
    liquidation_close = _engine().approve(stop_loss=90.4, take_profit=120, requested_leverage=10, **{k: v for k, v in common.items() if k != "take_profit"})
    too_small = _engine().approve(stop_loss=99, take_profit=103, requested_leverage=2, market_rule=_rule(minimum_quantity=100), **{k: v for k, v in common.items() if k not in {"market_rule", "take_profit"}})
    assert not over_leveraged.approved and "leverage" in over_leveraged.reason
    assert not liquidation_close.approved and "liquidation" in liquidation_close.reason
    assert not too_small.approved and "minimum" in too_small.reason


def test_simulator_never_enters_without_independent_risk_approval():
    base = 1_780_272_000_000
    trade, audit = _simulator(rules={}).execute_signal(
        _signal(base), _bars(base, [(100, 101, 99, 100), (100, 101, 99, 100)]),
        equity=1000, execution_horizon_minutes=2,
    )
    assert trade is None
    assert not audit["approved"]
    assert audit["reason"] == "explicit_symbol_market_rule_missing"


def test_simulator_uses_stop_first_for_same_minute_collision_and_accounts_costs():
    base = 1_780_272_000_000
    bars = _bars(base, [(100, 101, 99, 100), (100, 107, 96, 101), (101, 102, 100, 101)])
    trade, audit = _simulator().execute_signal(_signal(base), bars, equity=1000, execution_horizon_minutes=3)
    assert audit["approved"]
    assert trade is not None
    assert trade["same_minute_collision"]
    assert trade["exit_reason"] == "same_minute_collision_stop_first"
    assert trade["exit_reference_price"] == pytest.approx(trade["planned_stop_loss"])
    assert trade["fees"] > 0
    assert trade["funding_cost"] > 0
    assert trade["net_pnl"] == pytest.approx(trade["gross_pnl"] - trade["fees"] - trade["funding_cost"])


def test_short_simulation_uses_short_stop_target_and_cost_signs():
    base = 1_780_272_000_000
    bars = _bars(base, [(100, 101, 99, 100), (100, 104, 93, 99), (99, 100, 98, 99)])
    trade, audit = _simulator().execute_signal(_signal(base, direction=-1), bars, equity=1000, execution_horizon_minutes=3)
    assert audit["approved"]
    assert trade is not None
    assert trade["direction"] == -1
    assert trade["planned_take_profit"] < trade["entry_reference_price"] < trade["planned_stop_loss"]
    assert trade["exit_reason"] == "same_minute_collision_stop_first"
    assert trade["slippage_cost"] > 0
    assert trade["funding_cost"] < 0


def test_simulator_rejects_missing_entry_minute_and_exits_at_data_gap():
    base = 1_780_272_000_000
    missing_entry = _bars(base, [(100, 101, 99, 100), (100, 101, 99, 100)], gaps={0})
    trade, audit = _simulator().execute_signal(_signal(base), missing_entry, equity=1000, execution_horizon_minutes=2)
    assert trade is None
    assert audit["reason"] == "next_minute_entry_bar_missing"

    bars = _bars(base, [(100, 101, 99, 100), (100, 101, 99, 100), (101, 102, 100, 101)], gaps={2})
    trade, audit = _simulator().execute_signal(_signal(base), bars, equity=1000, execution_horizon_minutes=4)
    assert audit["approved"]
    assert trade is not None
    assert trade["exit_reason"] == "data_gap_exit"

    only_entry = _bars(base, [(100, 101, 99, 100)])
    trade, audit = _simulator().execute_signal(_signal(base), only_entry, equity=1000, execution_horizon_minutes=3)
    assert audit["approved"]
    assert trade is not None and trade["exit_reason"] == "data_gap_exit"


def test_walk_forward_folds_expand_chronologically_and_purge_labels():
    folds = generate_expanding_folds(
        ["2026-08", "2026-09", "2026-10"], horizon_bars=3, interval_ms=60_000,
        development_start_utc="2026-06-01T00:00:00Z", development_end_utc="2026-11-01T00:00:00Z",
    )
    assert [fold.validation_month for fold in folds] == ["2026-08", "2026-09", "2026-10"]
    assert folds[0].train_start_utc == folds[1].train_start_utc == folds[2].train_start_utc
    assert folds[0].train_end_exclusive_utc < folds[1].train_end_exclusive_utc < folds[2].train_end_exclusive_utc
    assert folds[0].purge_horizon_ms == 180_000

    times = pd.Series([10, 20, 30, 40, 50])
    label_ends = pd.Series([19, 30, 39, 49, 59])
    training = chronological_training_mask(times, label_ends, 40)
    validation = chronological_validation_mask(times, label_ends, validation_start_ms=40, validation_end_ms=60)
    assert training.tolist() == [True, True, True, False, False]
    assert validation.tolist() == [False, False, False, True, True]


def test_development_fold_cache_uses_only_pre_fold_training_and_validation_rows(tmp_path, monkeypatch):
    def ms(value):
        return int(pd.Timestamp(value).timestamp() * 1000)

    times = [
        ms("2026-07-31T23:56:00Z"), ms("2026-07-31T23:57:00Z"),
        ms("2026-08-01T00:00:00Z"), ms("2026-08-01T00:01:00Z"),
        ms("2026-11-01T00:00:00Z"),
    ]
    frame = pd.DataFrame({
        "symbol": ["TESTUSDT"] * len(times),
        "open_time_ms": times,
        "close_time_ms": [value + 59_999 for value in times],
        "feature_time_utc": pd.to_datetime([value + 59_999 for value in times], unit="ms", utc=True),
        "label_end_time_ms": [ms("2026-07-31T23:57:59Z"), ms("2026-07-31T23:58:59Z"), ms("2026-08-01T00:00:59Z"), ms("2026-08-01T00:01:59Z"), ms("2026-11-01T00:00:59Z")],
        "target_direction": [1, -1, 1, -1, 1],
        "target_adverse_excursion": [0.02] * len(times),
        "target_favorable_excursion": [0.04] * len(times),
        **{feature: np.arange(len(times), dtype="float64") for feature in FEATURE_COLUMNS},
    })
    calls = []
    def labeled(_root, _config, split, **_kwargs):
        calls.append(split)
        return iter([("TESTUSDT", frame)])

    monkeypatch.setattr(phase3_runner, "_labeled_symbols", labeled)
    monkeypatch.setattr(phase3_runner, "_feature_manifest_rows", lambda _root, _split, _timeframe: pd.DataFrame([{"month": "2026-07", "rows": 100, "dataset": "features_1m", "status": "complete"}]))
    config = {
        "data": {"timeframe": "1m"},
        "strategy": {"prediction_horizon_bars": 2},
        "resources": {"max_rows_per_fold": 1000, "max_validation_rows_per_fold": 1000},
        "paths": {"output_directory": str(tmp_path / "phase3")},
    }
    train_path, evaluation_path, marker = phase3_runner.build_fold_cache(tmp_path, config, fold_month="2026-08", split="DEVELOPMENT")
    train = pd.read_parquet(train_path)
    evaluation = pd.read_parquet(evaluation_path)
    assert calls == ["DEVELOPMENT"]
    assert len(train) == 2
    assert train["open_time_ms"].max() < ms("2026-08-01T00:00:00Z")
    assert len(evaluation) == 2
    assert evaluation["open_time_ms"].min() >= ms("2026-08-01T00:00:00Z")
    assert evaluation["open_time_ms"].max() < ms("2026-09-01T00:00:00Z")
    assert marker["evaluation_rows"] == 2
    assert json.loads((tmp_path / "phase3/cache/development-2026-08-1m-h2.progress.json").read_text())["status"] == "complete"
    phase3_runner.build_fold_cache(tmp_path, config, fold_month="2026-08", split="DEVELOPMENT")
    assert calls == ["DEVELOPMENT"]


def test_partition_labeling_carries_only_the_horizon_across_months(tmp_path, monkeypatch):
    base = int(pd.Timestamp("2026-07-31T23:54:00Z").timestamp() * 1000)
    times = [base + i * 60_000 for i in range(8)]
    frame = pd.DataFrame({
        "symbol": ["TESTUSDT"] * len(times),
        "open_time_ms": times,
        "close_time_ms": [value + 59_999 for value in times],
        "open": [100 + i / 10 for i in range(8)],
        "high": [101 + i / 10 for i in range(8)],
        "low": [99 + i / 10 for i in range(8)],
        "close": [100.2 + i / 10 for i in range(8)],
    })
    config = _complete_config()
    monkeypatch.setattr(phase3_runner, "iter_development_partitions", lambda *_args, **_kwargs: iter([frame.iloc[:4], frame.iloc[4:]]))
    chunked = pd.concat([part for _symbol, part in phase3_runner._labeled_symbols(tmp_path, config, "DEVELOPMENT")], ignore_index=True)
    expected = build_excursion_labels(
        frame, horizon_bars=2, interval_ms=60_000,
        minimum_directional_return=config["strategy"]["minimum_directional_return"],
        round_trip_cost_fraction=phase3_runner._round_trip_cost_fraction(config),
    )
    pd.testing.assert_frame_equal(chunked.reset_index(drop=True), expected.reset_index(drop=True))


def test_fold_cache_resume_skips_committed_symbol_fragments(tmp_path, monkeypatch):
    def ms(value):
        return int(pd.Timestamp(value).timestamp() * 1000)

    times = [ms("2026-07-31T23:56:00Z"), ms("2026-07-31T23:57:00Z"), ms("2026-08-01T00:00:00Z"), ms("2026-08-01T00:01:00Z")]
    template = pd.DataFrame({
        "symbol": ["AAAUSDT"] * len(times), "open_time_ms": times,
        "close_time_ms": [value + 59_999 for value in times],
        "feature_time_utc": pd.to_datetime([value + 59_999 for value in times], unit="ms", utc=True),
        "label_end_time_ms": [ms("2026-07-31T23:57:59Z"), ms("2026-07-31T23:58:59Z"), ms("2026-08-01T00:00:59Z"), ms("2026-08-01T00:01:59Z")],
        "target_direction": [1, -1, 1, -1], "target_adverse_excursion": [0.02] * 4,
        "target_favorable_excursion": [0.04] * 4,
        **{feature: np.arange(4, dtype="float64") for feature in FEATURE_COLUMNS},
    })
    manifest = pd.DataFrame([
        {"symbol": "AAAUSDT", "month": "2026-07", "rows": 100, "dataset": "features_1m", "status": "complete"},
        {"symbol": "BBBUSDT", "month": "2026-07", "rows": 100, "dataset": "features_1m", "status": "complete"},
    ])
    monkeypatch.setattr(phase3_runner, "_feature_manifest_rows", lambda *_args, **_kwargs: manifest)
    requests = []

    def partial(_root, _config, _split, *, symbols=None, on_partition=None, on_symbol_complete=None):
        requests.append(list(symbols or []))
        frame = template.copy()
        frame["symbol"] = "AAAUSDT"
        yield "AAAUSDT", frame
        on_symbol_complete("AAAUSDT")
        raise phase3_runner.GracefulTermination("test interruption")

    monkeypatch.setattr(phase3_runner, "_labeled_symbols", partial)
    config = {
        "data": {"timeframe": "1m"}, "strategy": {"prediction_horizon_bars": 2},
        "resources": {"max_rows_per_fold": 1000, "max_validation_rows_per_fold": 1000},
        "paths": {"output_directory": str(tmp_path / "phase3")},
    }
    with pytest.raises(phase3_runner.GracefulTermination):
        phase3_runner.build_fold_cache(tmp_path, config, fold_month="2026-08", split="DEVELOPMENT")

    def resumed(_root, _config, _split, *, symbols=None, on_partition=None, on_symbol_complete=None):
        requests.append(list(symbols or []))
        assert symbols == ["BBBUSDT"]
        frame = template.copy()
        frame["symbol"] = "BBBUSDT"
        yield "BBBUSDT", frame
        on_symbol_complete("BBBUSDT")

    monkeypatch.setattr(phase3_runner, "_labeled_symbols", resumed)
    train_path, evaluation_path, marker = phase3_runner.build_fold_cache(tmp_path, config, fold_month="2026-08", split="DEVELOPMENT")
    assert requests[0] == ["AAAUSDT", "BBBUSDT"]
    assert requests[1] == ["BBBUSDT"]
    assert set(pd.read_parquet(train_path)["symbol"]) == {"AAAUSDT", "BBBUSDT"}
    assert set(pd.read_parquet(evaluation_path)["symbol"]) == {"AAAUSDT", "BBBUSDT"}
    assert marker["symbols_completed"] == 2


def test_holdout_access_is_atomic_and_single_use(tmp_path):
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        digest = store.consume_holdout_once(b"frozen candidate")
        assert store.holdout_state()["candidate_sha256"] == digest
        with pytest.raises(HoldoutAlreadyConsumed):
            store.consume_holdout_once(b"another candidate")
        store.finish_holdout(status="failed", metrics={"reason": "simulated failure"})
        assert store.holdout_state()["status"] == "failed"
        with pytest.raises(HoldoutAlreadyConsumed):
            store.consume_holdout_once(b"retry")


def test_experiment_checkpoint_can_resume_completed_fold(tmp_path):
    with ExperimentStore(tmp_path / "experiments.sqlite") as store:
        store.start_trial("abc", "random_forest", {"n_estimators": 4}, "2026-08")
        store.finish_trial("abc", {"average_daily_net_roi": 0.12}, "trial/abc")
        saved = store.trial("abc")
        assert saved["status"] == "complete"
        assert saved["metrics"]["average_daily_net_roi"] == 0.12
        assert saved["artifact_path"] == "trial/abc"


def test_completed_fold_with_empty_trade_files_can_be_loaded_on_resume(tmp_path):
    for name in ("trades.csv", "risk_audit.csv"):
        (tmp_path / name).write_text("")
    (tmp_path / "daily_equity.csv").write_text("date_utc,equity,daily_net_roi\n2026-08-01,1000,0\n")
    trades, audit, curve = phase3_runner._read_trial_files(tmp_path)
    assert trades.empty
    assert audit.empty
    assert curve.iloc[0]["equity"] == 1000


def test_acceptance_roi_includes_utc_days_without_trades():
    trades = pd.DataFrame([{"net_pnl": 100.0}])
    marks = pd.DataFrame([{"date_utc": "2026-08-01", "equity": 1100.0}])
    summary, curve = calculate_performance(
        trades, marks, initial_equity=1000,
        period_start_utc="2026-08-01T00:00:00Z", period_end_exclusive_utc="2026-08-04T00:00:00Z",
    )
    assert len(curve) == 3
    assert curve.daily_net_roi.tolist() == pytest.approx([0.1, 0.0, 0.0])
    assert summary["average_daily_net_roi"] == pytest.approx(0.1 / 3)
    assert summary["total_net_profit"] == 100
    assert summary["trade_count"] == 1


def test_report_writer_creates_workbook_and_dependency_free_charts(tmp_path):
    curve = pd.DataFrame({"date_utc": ["2026-08-01", "2026-08-02"], "equity": [1000.0, 1010.0], "daily_net_roi": [0.0, 0.01]})
    write_reports(
        tmp_path,
        summary={"status": "NOT_ACCEPTED", "candidate": {"family": "baseline"}},
        development_folds=[{"fold_month": "2026-08", "params": {"family": "baseline"}}],
        holdout_summary={"status": "not_accessed"},
        trades=pd.DataFrame(), risk_audit=pd.DataFrame(), equity_curve=curve,
        run_resources={"elapsed_seconds": 0.1}, config={"risk": {"planned_risk_fraction": 0.05}},
    )
    assert (tmp_path / "performance.xlsx").is_file()
    assert (tmp_path / "summary.json").is_file()
    svg = (tmp_path / "equity_and_drawdown.svg").read_text(encoding="utf-8")
    assert "Development equity and drawdown" in svg
    assert "polyline" in svg


@pytest.mark.parametrize("family", ["xgboost", "random_forest", "baseline"])
def test_xgboost_and_random_forest_fit_and_predict(family):
    if not importlib.util.find_spec("sklearn") or not importlib.util.find_spec("xgboost"):
        pytest.skip("Phase 3 ML dependencies unavailable in this environment")
    rng = np.random.default_rng(9)
    n = 160
    frame = pd.DataFrame({column: rng.normal(size=n) for column in FEATURE_COLUMNS})
    frame["target_direction"] = np.where(np.arange(n) % 3 == 0, 1, np.where(np.arange(n) % 3 == 1, -1, 0))
    frame["target_adverse_excursion"] = np.where(frame.target_direction.ne(0), 0.02 + rng.random(n) * 0.01, np.nan)
    frame["target_favorable_excursion"] = np.where(frame.target_direction.ne(0), 0.04 + rng.random(n) * 0.01, np.nan)
    model = ModelBundle(family=family, params={"n_estimators": 4, "max_depth": 3, "min_samples_leaf": 2, "random_state": 5}).fit(frame)
    predictions = model.predict(frame.iloc[:12], opportunity_threshold=0.25)
    assert len(predictions) == 12
    assert predictions["direction"].isin([-1, 0, 1]).all()
    assert np.isfinite(predictions["opportunity_probability"]).all()
    assert np.isfinite(predictions["proposed_adverse_fraction"]).all()


@pytest.mark.parametrize(
    "status",
    ["NOT_ACCEPTED_DEVELOPMENT_THRESHOLD_NOT_MET", "NOT_ACCEPTED_BUDGET_EXHAUSTED"],
)
def test_development_search_continues_after_a_completed_ml_batch(status):
    action, completed = _development_search_action({
        "status": status,
        "candidate_results": [
            {"status": "complete", "family": "random_forest"},
            {"status": "failed", "family": "xgboost"},
        ],
    })
    assert action == "continue"
    assert [item["family"] for item in completed] == ["random_forest"]


def test_development_search_blocks_when_no_ml_candidate_completed():
    action, completed = _development_search_action({
        "status": "NOT_ACCEPTED_BUDGET_EXHAUSTED",
        "candidate_results": [
            {"status": "failed", "family": "xgboost"},
            {"status": "complete", "family": "baseline"},
        ],
    })
    assert action == "blocked"
    assert completed == []

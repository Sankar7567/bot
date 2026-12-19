from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable
import time

import numpy as np
import pandas as pd

from .models import propose_levels
from .risk import IndependentRiskEngine, RiskDecision
from .interrupts import check_termination


_EPOCH_DAY_CACHE: dict[int, str] = {}


def _iso_day_from_ms(timestamp_ms: int) -> str:
    day_index = timestamp_ms // 86_400_000
    cached = _EPOCH_DAY_CACHE.get(day_index)
    if cached is not None:
        return cached
    value = datetime.fromtimestamp(day_index * 86_400, tz=timezone.utc).date().isoformat()
    if len(_EPOCH_DAY_CACHE) < 4096:
        _EPOCH_DAY_CACHE[day_index] = value
    return value


@dataclass(slots=True)
class MinuteBarArrays:
    """Contiguous, pre-sorted, valid 1m OHLCV arrays for zero-copy simulation."""

    open_time_ms: np.ndarray
    close_time_ms: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    def __len__(self) -> int:
        return int(self.open_time_ms.shape[0])

    def slice(self, first: int, last: int) -> "MinuteBarArrays":
        return MinuteBarArrays(
            open_time_ms=self.open_time_ms[first:last],
            close_time_ms=self.close_time_ms[first:last],
            open=self.open[first:last],
            high=self.high[first:last],
            low=self.low[first:last],
            close=self.close[first:last],
        )


@dataclass(frozen=True)
class ExecutionCosts:
    taker_fee_rate_per_side: float
    slippage_bps_per_side: float
    funding_rate_per_8h_assumption: float

    @property
    def slippage_fraction(self) -> float:
        return self.slippage_bps_per_side / 10_000.0


class DryRunSimulator:
    """Local-only simulator. It has no order-routing or exchange credentials."""

    def __init__(
        self,
        *,
        risk_engine: IndependentRiskEngine,
        costs: ExecutionCosts,
        requested_leverage: float,
        market_rules_by_symbol: dict[str, dict[str, Any]],
        strategy: dict[str, Any],
    ):
        self.risk_engine = risk_engine
        self.costs = costs
        self.leverage = float(requested_leverage)
        self.rules = market_rules_by_symbol
        self.strategy = strategy

    def execute_signal(
        self,
        signal: dict[str, Any],
        one_minute_bars: pd.DataFrame,
        *,
        equity: float,
        execution_horizon_minutes: int,
        latest_allowed_exit_ms: int | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Validate risk before entering, then simulate on 1m OHLC bars.

        If a minute bar reaches both SL and TP, the stop is taken first. Invalid,
        duplicated, or incomplete source candles are never used as fills.
        """
        signal_time_ms = _timestamp_to_ms(signal.get("feature_time_utc", signal.get("close_time_ms")))
        symbol = str(signal.get("symbol", ""))
        direction = int(signal.get("direction", 0))
        empty_audit = {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": "no_signal"}
        if direction not in {-1, 1}:
            return None, empty_audit
        if execution_horizon_minutes < 1:
            return None, {**empty_audit, "reason": "invalid_execution_horizon"}
        bars = _usable_bars(one_minute_bars)
        if bars.empty:
            return None, {**empty_audit, "reason": "no_valid_execution_bars"}
        times = pd.to_numeric(bars["open_time_ms"], errors="coerce").to_numpy(dtype="int64")
        entry_index = int(np.searchsorted(times, signal_time_ms + 1, side="left"))
        if entry_index >= len(bars):
            return None, {**empty_audit, "reason": "no_next_minute_entry_bar"}
        entry_ms = int(times[entry_index])
        if entry_ms != signal_time_ms + 1:
            return None, {**empty_audit, "reason": "next_minute_entry_bar_missing"}
        raw_entry = float(bars.iloc[entry_index]["open"])
        if latest_allowed_exit_ms is not None and entry_ms >= latest_allowed_exit_ms:
            return None, {**empty_audit, "reason": "entry_outside_validation_period"}

        levels = propose_levels(
            direction, raw_entry,
            float(signal.get("proposed_adverse_fraction", np.nan)),
            float(signal.get("proposed_favorable_fraction", np.nan)),
            stop_multiplier=float(self.strategy["stop_distance_multiplier"]),
            take_profit_multiplier=float(self.strategy["take_profit_distance_multiplier"]),
            minimum_stop_fraction=float(self.strategy["minimum_stop_fraction"]),
            maximum_stop_fraction=float(self.strategy["maximum_stop_fraction"]),
        )
        decision = self.risk_engine.approve(
            direction=direction,
            entry_price=raw_entry,
            stop_loss=levels["stop_loss"],
            take_profit=levels["take_profit"],
            equity=equity,
            requested_leverage=self.leverage,
            holding_minutes=execution_horizon_minutes,
            market_rule=self.rules.get(symbol),
        )
        audit = {"symbol": symbol, "signal_time_ms": signal_time_ms, **asdict(decision)}
        if not decision.approved:
            return None, audit

        trade, reason = self._walk_position(
            bars, entry_index, decision, execution_horizon_minutes,
            latest_allowed_exit_ms=latest_allowed_exit_ms,
        )
        if trade is None:
            return None, {**audit, "approved": False, "reason": reason}
        trade.update({
            "symbol": symbol,
            "signal_time_ms": signal_time_ms,
            "opportunity_probability": float(signal.get("opportunity_probability", np.nan)),
            "risk_budget": decision.risk_budget,
            "estimated_risk": decision.estimated_risk,
            "estimated_stop_loss_risk": decision.estimated_stop_loss_risk,
            "estimated_fees": decision.estimated_fees,
            "estimated_slippage": decision.estimated_slippage,
            "estimated_funding": decision.estimated_funding,
            "risk_utilization": decision.risk_utilization,
            "required_margin": decision.required_margin,
            "leverage": decision.leverage,
            "liquidation_price": decision.liquidation_price,
            "planned_stop_loss": decision.stop_loss,
            "planned_take_profit": decision.take_profit,
            "risk_approved": True,
        })
        return trade, audit

    def execute_signal_arrays(
        self,
        *,
        symbol: str,
        signal_time_ms: int,
        direction: int,
        opportunity_probability: float,
        proposed_adverse_fraction: float,
        proposed_favorable_fraction: float,
        bars: MinuteBarArrays | None,
        equity: float,
        execution_horizon_minutes: int,
        latest_allowed_exit_ms: int | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Zero-DataFrame-allocation equivalent of ``execute_signal``.

        Expects ``bars`` to be valid, NaN-free, and sorted ascending by
        ``open_time_ms`` (guaranteed by the Phase 3 NumPy minute bar cache).
        """
        if direction not in {-1, 1}:
            return None, {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": "no_signal"}
        if execution_horizon_minutes < 1:
            return None, {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": "invalid_execution_horizon"}
        if bars is None or len(bars) == 0:
            return None, {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": "no_valid_execution_bars"}
        times = bars.open_time_ms
        entry_index = int(np.searchsorted(times, signal_time_ms + 1, side="left"))
        if entry_index >= len(times):
            return None, {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": "no_next_minute_entry_bar"}
        entry_ms = int(times[entry_index])
        if entry_ms != signal_time_ms + 1:
            return None, {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": "next_minute_entry_bar_missing"}
        raw_entry = float(bars.open[entry_index])
        if latest_allowed_exit_ms is not None and entry_ms >= latest_allowed_exit_ms:
            return None, {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": "entry_outside_validation_period"}

        levels = propose_levels(
            direction, raw_entry,
            proposed_adverse_fraction,
            proposed_favorable_fraction,
            stop_multiplier=float(self.strategy["stop_distance_multiplier"]),
            take_profit_multiplier=float(self.strategy["take_profit_distance_multiplier"]),
            minimum_stop_fraction=float(self.strategy["minimum_stop_fraction"]),
            maximum_stop_fraction=float(self.strategy["maximum_stop_fraction"]),
        )
        decision = self.risk_engine.approve(
            direction=direction,
            entry_price=raw_entry,
            stop_loss=levels["stop_loss"],
            take_profit=levels["take_profit"],
            equity=equity,
            requested_leverage=self.leverage,
            holding_minutes=execution_horizon_minutes,
            market_rule=self.rules.get(symbol),
        )
        if not decision.approved:
            return None, {"symbol": symbol, "signal_time_ms": signal_time_ms, "approved": False, "reason": decision.reason}

        trade, reason = self._walk_position_arrays(
            bars, entry_index, decision, execution_horizon_minutes,
            latest_allowed_exit_ms=latest_allowed_exit_ms,
        )
        audit = {"symbol": symbol, "signal_time_ms": signal_time_ms, **asdict(decision)}
        if trade is None:
            return None, {**audit, "approved": False, "reason": reason}
        trade.update({
            "symbol": symbol,
            "signal_time_ms": signal_time_ms,
            "opportunity_probability": opportunity_probability,
            "risk_budget": decision.risk_budget,
            "estimated_risk": decision.estimated_risk,
            "estimated_stop_loss_risk": decision.estimated_stop_loss_risk,
            "estimated_fees": decision.estimated_fees,
            "estimated_slippage": decision.estimated_slippage,
            "estimated_funding": decision.estimated_funding,
            "risk_utilization": decision.risk_utilization,
            "required_margin": decision.required_margin,
            "leverage": decision.leverage,
            "liquidation_price": decision.liquidation_price,
            "planned_stop_loss": decision.stop_loss,
            "planned_take_profit": decision.take_profit,
            "risk_approved": True,
        })
        return trade, audit

    def _walk_position_arrays(
        self,
        bars: MinuteBarArrays,
        entry_index: int,
        decision: RiskDecision,
        horizon_minutes: int,
        *,
        latest_allowed_exit_ms: int | None,
    ) -> tuple[dict[str, Any] | None, str]:
        direction = decision.direction
        quantity = decision.quantity
        slip = self.costs.slippage_fraction
        times = bars.open_time_ms
        close_times = bars.close_time_ms
        opens = bars.open
        highs = bars.high
        lows = bars.low
        closes = bars.close
        raw_entry = float(opens[entry_index])
        entry_fill = raw_entry * (1 + direction * slip)
        entry_time_ms = int(times[entry_index])
        last_index = min(len(times) - 1, entry_index + horizon_minutes - 1)
        if latest_allowed_exit_ms is not None:
            allowed_end = int(np.searchsorted(times, latest_allowed_exit_ms, side="left")) - 1
            last_index = min(last_index, allowed_end)
        if last_index < entry_index:
            return None, "no_bars_inside_validation_period"

        stop, target = float(decision.stop_loss), float(decision.take_profit)
        exit_reference = None
        exit_time_ms = None
        exit_reason = "horizon_exit"
        collision = False
        daily_marks: list[dict[str, Any]] = []
        last_day = None
        previous_timestamp = None
        for index in range(entry_index, last_index + 1):
            timestamp = int(times[index])
            if latest_allowed_exit_ms is not None and timestamp >= latest_allowed_exit_ms:
                break
            day = _iso_day_from_ms(timestamp)
            if last_day is not None and day != last_day:
                mark_price = float(closes[index - 1])
                mark_time = int(close_times[index - 1])
                daily_marks.append(self._mark(day=last_day, equity=decision.equity, direction=direction, quantity=quantity, entry_fill=entry_fill, mark_price=mark_price, entry_time_ms=entry_time_ms, mark_time_ms=mark_time))
            if previous_timestamp is not None and timestamp != previous_timestamp + 60_000:
                exit_reference = float(closes[index - 1])
                exit_time_ms = int(close_times[index - 1])
                exit_reason = "data_gap_exit"
                break
            previous_timestamp = timestamp
            last_day = day
            open_price, high, low = float(opens[index]), float(highs[index]), float(lows[index])
            if direction == 1:
                stop_hit = low <= stop
                target_hit = high >= target
                gap_stop = open_price <= stop
                gap_target = open_price >= target
            else:
                stop_hit = high >= stop
                target_hit = low <= target
                gap_stop = open_price >= stop
                gap_target = open_price <= target
            if stop_hit and target_hit:
                collision = True
                exit_reference = min(open_price, stop) if direction == 1 and gap_stop else max(open_price, stop) if direction == -1 and gap_stop else stop
                exit_time_ms, exit_reason = timestamp, "same_minute_collision_stop_first"
                break
            if gap_stop:
                exit_reference = open_price
                exit_time_ms, exit_reason = timestamp, "stop_gap"
                break
            if gap_target:
                exit_reference = target
                exit_time_ms, exit_reason = timestamp, "take_profit_gap_conservative_fill"
                break
            if stop_hit:
                exit_reference = stop
                exit_time_ms, exit_reason = timestamp, "stop_loss"
                break
            if target_hit:
                exit_reference = target
                exit_time_ms, exit_reason = timestamp, "take_profit"
                break

        if exit_reference is None:
            exit_reference = float(closes[last_index])
            exit_time_ms = int(close_times[last_index])
            expected_last_open_ms = entry_time_ms + (horizon_minutes - 1) * 60_000
            exit_reason = "horizon_exit" if int(times[last_index]) >= expected_last_open_ms else "data_gap_exit"

        exit_fill = float(exit_reference) * (1 - direction * slip)
        holding_minutes = max(0.0, (int(exit_time_ms) - entry_time_ms) / 60_000.0)
        notional_entry = quantity * entry_fill
        gross_pnl = direction * quantity * (exit_fill - entry_fill)
        fees = quantity * (entry_fill + exit_fill) * self.costs.taker_fee_rate_per_side
        slippage_cost = quantity * (abs(entry_fill - raw_entry) + abs(exit_fill - float(exit_reference)))
        funding_intervals = holding_minutes / (8 * 60)
        funding_cost = direction * notional_entry * self.costs.funding_rate_per_8h_assumption * funding_intervals
        net_pnl = gross_pnl - fees - funding_cost
        if last_day is not None:
            end_day = _iso_day_from_ms(int(exit_time_ms))
            daily_marks.append({"date_utc": end_day, "equity": decision.equity + net_pnl})
        return {
            "entry_time_ms": entry_time_ms,
            "exit_time_ms": int(exit_time_ms),
            "entry_reference_price": raw_entry,
            "entry_fill_price": entry_fill,
            "exit_reference_price": float(exit_reference),
            "exit_fill_price": exit_fill,
            "direction": direction,
            "quantity": quantity,
            "gross_pnl": gross_pnl,
            "fees": fees,
            "slippage_cost": slippage_cost,
            "funding_cost": funding_cost,
            "net_pnl": net_pnl,
            "exit_reason": exit_reason,
            "same_minute_collision": collision,
            "holding_minutes": holding_minutes,
            "daily_marks": daily_marks,
        }, ""

    def _walk_position(
        self,
        bars: pd.DataFrame,
        entry_index: int,
        decision: RiskDecision,
        horizon_minutes: int,
        *,
        latest_allowed_exit_ms: int | None,
    ) -> tuple[dict[str, Any] | None, str]:
        direction = decision.direction
        quantity = decision.quantity
        slip = self.costs.slippage_fraction
        raw_entry = float(bars.iloc[entry_index]["open"])
        entry_fill = raw_entry * (1 + direction * slip)
        entry_time_ms = int(bars.iloc[entry_index]["open_time_ms"])
        last_index = min(len(bars) - 1, entry_index + horizon_minutes - 1)
        if latest_allowed_exit_ms is not None:
            allowed_end = int(np.searchsorted(
                pd.to_numeric(bars["open_time_ms"], errors="coerce").to_numpy(dtype="int64"),
                latest_allowed_exit_ms, side="left",
            )) - 1
            last_index = min(last_index, allowed_end)
        if last_index < entry_index:
            return None, "no_bars_inside_validation_period"

        stop, target = float(decision.stop_loss), float(decision.take_profit)
        exit_reference = None
        exit_time_ms = None
        exit_reason = "horizon_exit"
        collision = False
        daily_marks: list[dict[str, Any]] = []
        last_day = None
        previous_timestamp = None
        for index in range(entry_index, last_index + 1):
            bar = bars.iloc[index]
            timestamp = int(bar["open_time_ms"])
            if latest_allowed_exit_ms is not None and timestamp >= latest_allowed_exit_ms:
                break
            day = pd.to_datetime(timestamp, unit="ms", utc=True).date().isoformat()
            if last_day is not None and day != last_day:
                previous = bars.iloc[index - 1]
                mark_price = float(previous["close"])
                mark_time = int(previous["close_time_ms"])
                daily_marks.append(self._mark(day=last_day, equity=decision.equity, direction=direction, quantity=quantity, entry_fill=entry_fill, mark_price=mark_price, entry_time_ms=entry_time_ms, mark_time_ms=mark_time))
            if previous_timestamp is not None and timestamp != previous_timestamp + 60_000:
                previous = bars.iloc[index - 1]
                exit_reference = float(previous["close"])
                exit_time_ms = int(previous["close_time_ms"])
                exit_reason = "data_gap_exit"
                break
            previous_timestamp = timestamp
            last_day = day
            open_price, high, low = float(bar["open"]), float(bar["high"]), float(bar["low"])
            if direction == 1:
                stop_hit = low <= stop
                target_hit = high >= target
                gap_stop = open_price <= stop
                gap_target = open_price >= target
            else:
                stop_hit = high >= stop
                target_hit = low <= target
                gap_stop = open_price >= stop
                gap_target = open_price <= target
            if stop_hit and target_hit:
                collision = True
                exit_reference = min(open_price, stop) if direction == 1 and gap_stop else max(open_price, stop) if direction == -1 and gap_stop else stop
                exit_time_ms, exit_reason = timestamp, "same_minute_collision_stop_first"
                break
            if gap_stop:
                exit_reference = open_price
                exit_time_ms, exit_reason = timestamp, "stop_gap"
                break
            if gap_target:
                exit_reference = target
                exit_time_ms, exit_reason = timestamp, "take_profit_gap_conservative_fill"
                break
            if stop_hit:
                exit_reference = stop
                exit_time_ms, exit_reason = timestamp, "stop_loss"
                break
            if target_hit:
                exit_reference = target
                exit_time_ms, exit_reason = timestamp, "take_profit"
                break

        if exit_reference is None:
            final_bar = bars.iloc[last_index]
            exit_reference = float(final_bar["close"])
            exit_time_ms = int(final_bar["close_time_ms"])
            expected_last_open_ms = entry_time_ms + (horizon_minutes - 1) * 60_000
            exit_reason = "horizon_exit" if int(final_bar["open_time_ms"]) >= expected_last_open_ms else "data_gap_exit"

        exit_fill = float(exit_reference) * (1 - direction * slip)
        holding_minutes = max(0.0, (int(exit_time_ms) - entry_time_ms) / 60_000.0)
        notional_entry = quantity * entry_fill
        gross_pnl = direction * quantity * (exit_fill - entry_fill)
        fees = quantity * (entry_fill + exit_fill) * self.costs.taker_fee_rate_per_side
        slippage_cost = quantity * (abs(entry_fill - raw_entry) + abs(exit_fill - float(exit_reference)))
        funding_intervals = holding_minutes / (8 * 60)
        funding_cost = direction * notional_entry * self.costs.funding_rate_per_8h_assumption * funding_intervals
        net_pnl = gross_pnl - fees - funding_cost
        if last_day is not None:
            end_day = pd.to_datetime(int(exit_time_ms), unit="ms", utc=True).date().isoformat()
            daily_marks.append({"date_utc": end_day, "equity": decision.equity + net_pnl})
        return {
            "entry_time_ms": entry_time_ms,
            "exit_time_ms": int(exit_time_ms),
            "entry_reference_price": raw_entry,
            "entry_fill_price": entry_fill,
            "exit_reference_price": float(exit_reference),
            "exit_fill_price": exit_fill,
            "direction": direction,
            "quantity": quantity,
            "gross_pnl": gross_pnl,
            "fees": fees,
            "slippage_cost": slippage_cost,
            "funding_cost": funding_cost,
            "net_pnl": net_pnl,
            "exit_reason": exit_reason,
            "same_minute_collision": collision,
            "holding_minutes": holding_minutes,
            "daily_marks": daily_marks,
        }, ""

    def _mark(self, *, day, equity, direction, quantity, entry_fill, mark_price, entry_time_ms, mark_time_ms):
        gross = direction * quantity * (mark_price - entry_fill)
        elapsed_minutes = max(0.0, (mark_time_ms - entry_time_ms) / 60_000.0)
        entry_fee = quantity * entry_fill * self.costs.taker_fee_rate_per_side
        funding_cost = direction * quantity * entry_fill * self.costs.funding_rate_per_8h_assumption * elapsed_minutes / (8 * 60)
        return {"date_utc": day, "equity": equity + gross - entry_fee - funding_cost}


def _usable_bars(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    if "is_valid_source_record" in result:
        result = result.loc[result["is_valid_source_record"].fillna(False).astype(bool)]
    elif "is_valid_ohlcv" in result:
        result = result.loc[result["is_valid_ohlcv"].fillna(False).astype(bool)]
    required = ["open_time_ms", "close_time_ms", "open", "high", "low", "close"]
    result = result.dropna(subset=required)
    return result.sort_values("open_time_ms", kind="stable").reset_index(drop=True)


def _timestamp_to_ms(value: Any) -> int:
    if value is None or pd.isna(value):
        raise ValueError("Signal requires feature_time_utc or close_time_ms")
    if isinstance(value, (int, np.integer)):
        return int(value)
    return int(pd.Timestamp(value).timestamp() * 1000)


class OnePositionPortfolio:
    """Chronological, one-position portfolio policy with explicit tie breaking."""

    def __init__(self, simulator: DryRunSimulator, *, initial_equity: float, max_open_positions: int = 1):
        if max_open_positions != 1:
            raise ValueError("This event simulator currently supports max_open_positions=1 only")
        self.simulator = simulator
        self.initial_equity = float(initial_equity)

    def run(
        self,
        signals: pd.DataFrame | Iterable[dict[str, Any]],
        bar_provider: Callable[[str, int, int], pd.DataFrame],
        *,
        execution_horizon_minutes: int,
        period_start_utc: Any,
        period_end_exclusive_utc: Any,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        bar_provider_arrays: Callable[[str, int, int], MinuteBarArrays | None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        equity = self.initial_equity
        trades: list[dict[str, Any]] = []
        audit: list[dict[str, Any]] = []
        marks: list[dict[str, Any]] = []
        rejected_counts: dict[tuple[str, str], dict[str, Any]] = {}
        busy_signal_count = 0
        busy_until_ms = -1
        processed_signal_count = 0
        started = time.monotonic()
        last_progress = started
        total_signals = len(signals) if hasattr(signals, "__len__") else None
        period_end_ms = _timestamp_to_ms(period_end_exclusive_utc)
        horizon_window_ms = (execution_horizon_minutes + 1) * 60_000

        use_fast_arrays = bar_provider_arrays is not None and hasattr(self.simulator, "execute_signal_arrays")
        use_tuples = hasattr(signals, "iter_tuples") and use_fast_arrays

        def emit_progress(now: float) -> None:
            progress_callback({
                "signals_processed": processed_signal_count,
                "signals_total": total_signals,
                "trades_completed": len(trades),
                "busy_signals_skipped": busy_signal_count,
                "elapsed_seconds": round(now - started, 1),
                "signals_per_second": round(processed_signal_count / max(now - started, 1e-9), 1),
            })

        def record_rejection(symbol: str, reason: str, signal_time: int) -> None:
            key = (symbol, reason)
            entry = rejected_counts.get(key)
            if entry is None:
                rejected_counts[key] = {
                    "symbol": symbol,
                    "reason": reason,
                    "approved": False,
                    "signal_count": 1,
                    "first_signal_time_ms": signal_time,
                    "last_signal_time_ms": signal_time,
                }
            else:
                entry["signal_count"] += 1
                entry["last_signal_time_ms"] = signal_time

        if use_tuples:
            for signal_time, symbol, direction, prob, adv, fav in signals.iter_tuples():
                processed_signal_count += 1
                if (processed_signal_count & 1023) == 0:
                    check_termination()
                if progress_callback is not None and (processed_signal_count % 100_000 == 0 or (processed_signal_count & 16383) == 0):
                    now = time.monotonic()
                    if processed_signal_count % 100_000 == 0 or now - last_progress >= 30:
                        emit_progress(now)
                        last_progress = now
                if signal_time <= busy_until_ms:
                    busy_signal_count += 1
                    continue
                horizon_end = period_end_ms if signal_time + horizon_window_ms > period_end_ms else signal_time + horizon_window_ms
                bars_arr = bar_provider_arrays(symbol, signal_time, horizon_end)
                trade, risk_row = self.simulator.execute_signal_arrays(
                    symbol=symbol,
                    signal_time_ms=signal_time,
                    direction=direction,
                    opportunity_probability=prob,
                    proposed_adverse_fraction=adv,
                    proposed_favorable_fraction=fav,
                    bars=bars_arr,
                    equity=equity,
                    execution_horizon_minutes=execution_horizon_minutes,
                    latest_allowed_exit_ms=period_end_ms,
                )
                if trade is None:
                    record_rejection(str(risk_row.get("symbol", symbol)), str(risk_row.get("reason", "not_executed")), signal_time)
                    continue
                audit.append({**risk_row, "signal_count": 1})
                trade["equity_before"] = equity
                equity += float(trade["net_pnl"])
                trade["equity_after"] = equity
                trades.append(trade)
                marks.extend(trade.pop("daily_marks"))
                busy_until_ms = int(trade["exit_time_ms"])
        else:
            if isinstance(signals, pd.DataFrame):
                ordered: Iterable[dict[str, Any]] = signals.sort_values(
                    ["signal_time_ms", "opportunity_probability", "symbol"],
                    ascending=[True, False, True], kind="stable",
                ).to_dict("records") if not signals.empty else ()
            else:
                # Disk-backed signal streams arrive pre-sorted by the same keys.
                ordered = signals
            for signal in ordered:
                processed_signal_count += 1
                if processed_signal_count % 64 == 0:
                    check_termination()
                now = time.monotonic()
                if progress_callback is not None and (
                    processed_signal_count % 100_000 == 0 or now - last_progress >= 30
                ):
                    emit_progress(now)
                    last_progress = now
                signal_time = int(signal["signal_time_ms"])
                if signal_time <= busy_until_ms:
                    busy_signal_count += 1
                    continue
                horizon_end = min(period_end_ms, signal_time + horizon_window_ms)
                if use_fast_arrays:
                    symbol = str(signal["symbol"])
                    bars_arr = bar_provider_arrays(symbol, signal_time, horizon_end)
                    trade, risk_row = self.simulator.execute_signal_arrays(
                        symbol=symbol,
                        signal_time_ms=signal_time,
                        direction=int(signal.get("direction", 0)),
                        opportunity_probability=float(signal.get("opportunity_probability", np.nan)),
                        proposed_adverse_fraction=float(signal.get("proposed_adverse_fraction", np.nan)),
                        proposed_favorable_fraction=float(signal.get("proposed_favorable_fraction", np.nan)),
                        bars=bars_arr,
                        equity=equity,
                        execution_horizon_minutes=execution_horizon_minutes,
                        latest_allowed_exit_ms=period_end_ms,
                    )
                else:
                    bars = bar_provider(str(signal["symbol"]), signal_time, horizon_end)
                    trade, risk_row = self.simulator.execute_signal(
                        signal, bars, equity=equity,
                        execution_horizon_minutes=execution_horizon_minutes,
                        latest_allowed_exit_ms=period_end_ms,
                    )
                if trade is None:
                    record_rejection(str(risk_row.get("symbol", signal.get("symbol", ""))), str(risk_row.get("reason", "not_executed")), signal_time)
                    continue
                audit.append({**risk_row, "signal_count": 1})
                trade["equity_before"] = equity
                equity += float(trade["net_pnl"])
                trade["equity_after"] = equity
                trades.append(trade)
                marks.extend(trade.pop("daily_marks"))
                busy_until_ms = int(trade["exit_time_ms"])
        check_termination()
        if progress_callback is not None:
            now = time.monotonic()
            progress_callback({
                "signals_processed": processed_signal_count,
                "signals_total": total_signals,
                "trades_completed": len(trades),
                "busy_signals_skipped": busy_signal_count,
                "elapsed_seconds": round(now - started, 1),
                "signals_per_second": round(processed_signal_count / max(now - started, 1e-9), 1),
                "complete": True,
            })
        audit.extend(rejected_counts.values())
        if busy_signal_count:
            audit.append({
                "symbol": "",
                "reason": "portfolio_position_already_open",
                "approved": False,
                "signal_count": busy_signal_count,
            })
        daily_marks = pd.DataFrame(marks)
        if not daily_marks.empty:
            daily_marks = daily_marks.groupby("date_utc", as_index=False).last()
        return pd.DataFrame(trades), pd.DataFrame(audit), daily_marks

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import math
from typing import Any


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str
    direction: int
    entry_price: float
    stop_loss: float | None
    take_profit: float | None
    quantity: float
    equity: float
    risk_budget: float
    estimated_risk: float
    risk_utilization: float
    required_margin: float
    leverage: float
    liquidation_price: float | None
    estimated_stop_loss_risk: float = 0.0
    estimated_fees: float = 0.0
    estimated_slippage: float = 0.0
    estimated_funding: float = 0.0


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value))


def _round_to_step(value: Any, step: Any, rounding) -> Decimal:
    number, quantum = _decimal(value), _decimal(step)
    if quantum <= 0:
        raise ValueError("precision step must be positive")
    return (number / quantum).to_integral_value(rounding=rounding) * quantum


class IndependentRiskEngine:
    """Deterministic risk checks independent of ML outputs and simulator state."""

    def __init__(
        self,
        *,
        planned_risk_fraction: float = 0.05,
        taker_fee_rate_per_side: float,
        slippage_bps_per_side: float,
        funding_rate_per_8h_assumption: float,
        minimum_risk_budget_utilization: float,
        liquidation_safety_buffer_fraction: float,
        minimum_reward_to_risk: float,
        maximum_reward_to_risk: float,
        minimum_stop_fraction: float = 0.0,
        maximum_stop_fraction: float = 1.0,
    ):
        if planned_risk_fraction != 0.05:
            raise ValueError("Planned risk per trade must be exactly 5% of equity")
        values = (
            taker_fee_rate_per_side, slippage_bps_per_side, funding_rate_per_8h_assumption,
            minimum_risk_budget_utilization, liquidation_safety_buffer_fraction,
            minimum_reward_to_risk, maximum_reward_to_risk, minimum_stop_fraction,
            maximum_stop_fraction,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Risk and execution cost inputs must be finite")
        if min(taker_fee_rate_per_side, slippage_bps_per_side) < 0:
            raise ValueError("Fees and slippage cannot be negative")
        if not 0 < minimum_risk_budget_utilization <= 1:
            raise ValueError("minimum_risk_budget_utilization must be in (0, 1]")
        if not 0 <= liquidation_safety_buffer_fraction < 1:
            raise ValueError("liquidation_safety_buffer_fraction must be in [0, 1)")
        if not 0 < minimum_reward_to_risk <= maximum_reward_to_risk:
            raise ValueError("Reward-to-risk bounds must be positive and ordered")
        if not 0 <= minimum_stop_fraction <= maximum_stop_fraction < 1:
            raise ValueError("Stop-distance bounds must be ordered fractions in [0, 1)")
        self.risk_fraction = 0.05
        self.fee = float(taker_fee_rate_per_side)
        self.slippage = float(slippage_bps_per_side) / 10_000.0
        self.funding = float(funding_rate_per_8h_assumption)
        self.minimum_utilization = float(minimum_risk_budget_utilization)
        self.liquidation_buffer = float(liquidation_safety_buffer_fraction)
        self.minimum_rr = float(minimum_reward_to_risk)
        self.maximum_rr = float(maximum_reward_to_risk)
        self.minimum_stop_fraction = float(minimum_stop_fraction)
        self.maximum_stop_fraction = float(maximum_stop_fraction)
        self._parsed_rule_cache: dict[tuple[Any, ...], tuple[Decimal, Decimal, Decimal, Decimal, float, float]] = {}

    def _parse_market_rule(self, market_rule: dict[str, Any]) -> tuple[Decimal, Decimal, Decimal, Decimal, float, float]:
        raw_tick = market_rule["tick_size"]
        raw_step = market_rule["quantity_step"]
        raw_min_qty = market_rule["minimum_quantity"]
        raw_max_qty = market_rule["maximum_quantity"]
        raw_max_lev = market_rule["maximum_leverage"]
        raw_mmr = market_rule["maintenance_margin_rate"]
        key = (raw_tick, raw_step, raw_min_qty, raw_max_qty, raw_max_lev, raw_mmr)
        cached = self._parsed_rule_cache.get(key)
        if cached is not None:
            return cached
        parsed = (
            _decimal(raw_tick),
            _decimal(raw_step),
            _decimal(raw_min_qty),
            _decimal(raw_max_qty),
            float(raw_max_lev),
            float(raw_mmr),
        )
        if len(self._parsed_rule_cache) < 4096:
            self._parsed_rule_cache[key] = parsed
        return parsed

    def approve(
        self,
        *,
        direction: int,
        entry_price: float,
        stop_loss: float | None,
        take_profit: float | None,
        equity: float,
        requested_leverage: float,
        holding_minutes: int,
        market_rule: dict[str, Any] | None,
    ) -> RiskDecision:
        try:
            equity = float(equity)
            requested_leverage = float(requested_leverage)
            entry_for_audit = float(entry_price)
        except (TypeError, ValueError, OverflowError):
            equity, requested_leverage, entry_for_audit = 0.0, 0.0, 0.0
        budget = equity * self.risk_fraction

        def reject(reason: str, *, stop=None, target=None, qty=0.0, risk=0.0, margin=0.0, liq=None, leverage=0.0):
            utilization = risk / budget if budget > 0 else 0.0
            try:
                audit_direction = int(direction)
            except (TypeError, ValueError, OverflowError):
                audit_direction = 0
            return RiskDecision(False, reason, audit_direction, entry_for_audit, stop, target, float(qty), equity, budget, float(risk), utilization, float(margin), float(leverage), liq)

        if direction not in {-1, 1}:
            return reject("direction_must_be_long_or_short")
        if not math.isfinite(equity) or not math.isfinite(requested_leverage) or not equity > 0 or not requested_leverage >= 1 or holding_minutes < 1:
            return reject("invalid_equity_leverage_or_holding_period")
        if stop_loss is None or take_profit is None:
            return reject("mandatory_stop_loss_and_take_profit_required")
        if not market_rule:
            return reject("explicit_symbol_market_rule_missing")
        try:
            entry = _decimal(entry_price)
            raw_stop, raw_target = _decimal(stop_loss), _decimal(take_profit)
            tick, qty_step, min_qty, max_qty, max_leverage, mmr = self._parse_market_rule(market_rule)
        except (KeyError, ValueError, TypeError, ArithmeticError):
            return reject("invalid_market_rule_or_price")
        if not all(value.is_finite() for value in (entry, raw_stop, raw_target, tick, qty_step, min_qty, max_qty)):
            return reject("prices_and_precision_must_be_finite")
        if min(entry, raw_stop, raw_target, tick, qty_step, min_qty, max_qty) <= 0:
            return reject("prices_and_precision_must_be_positive")
        if not math.isfinite(max_leverage) or not math.isfinite(mmr):
            return reject("invalid_leverage_or_maintenance_margin_market_rule")
        if entry % tick != 0:
            return reject("entry_price_not_representable_on_exchange_tick")
        stop_rounding = ROUND_FLOOR if direction == 1 else ROUND_CEILING
        target_rounding = ROUND_FLOOR if direction == 1 else ROUND_CEILING
        stop = _round_to_step(raw_stop, tick, stop_rounding)
        target = _round_to_step(raw_target, tick, target_rounding)
        if direction == 1 and not (stop < entry < target):
            return reject("long_levels_must_bracket_entry", stop=float(stop), target=float(target))
        if direction == -1 and not (target < entry < stop):
            return reject("short_levels_must_bracket_entry", stop=float(stop), target=float(target))
        stop_distance = abs(entry - stop)
        target_distance = abs(target - entry)
        stop_fraction = float(stop_distance / entry)
        if stop_fraction < self.minimum_stop_fraction or stop_fraction > self.maximum_stop_fraction:
            return reject("stop_distance_outside_configured_bounds", stop=float(stop), target=float(target))
        reward_to_risk = float(target_distance / stop_distance)
        if reward_to_risk < self.minimum_rr or reward_to_risk > self.maximum_rr:
            return reject("reward_to_risk_outside_configured_bounds", stop=float(stop), target=float(target))
        if requested_leverage > max_leverage or mmr < 0 or mmr >= 1:
            return reject("leverage_or_maintenance_margin_constraint", stop=float(stop), target=float(target))

        liquidation = float(entry) * (1 - 1 / requested_leverage + mmr) if direction == 1 else float(entry) * (1 + 1 / requested_leverage - mmr)
        if liquidation <= 0:
            return reject("invalid_estimated_liquidation_price", stop=float(stop), target=float(target), liq=liquidation)
        liquidation_safe = (
            float(stop) > liquidation * (1 + self.liquidation_buffer)
            if direction == 1
            else float(stop) < liquidation * (1 - self.liquidation_buffer)
        )
        if not liquidation_safe:
            return reject("stop_not_safely_inside_liquidation_boundary", stop=float(stop), target=float(target), liq=liquidation, leverage=requested_leverage)

        # Include stop loss, both taker fees, both slippage legs, and a
        # conservative absolute funding charge in the per-unit risk estimate.
        funding_intervals = holding_minutes / (8 * 60)
        stop_risk_per_unit = float(stop_distance)
        fees_per_unit = (float(entry) + float(stop)) * self.fee
        slippage_per_unit = (float(entry) + float(stop)) * self.slippage
        funding_per_unit = float(entry) * abs(self.funding) * funding_intervals
        cost_per_unit = stop_risk_per_unit + fees_per_unit + slippage_per_unit + funding_per_unit
        if cost_per_unit <= 0 or budget <= 0:
            return reject("nonpositive_risk_cost_or_budget", stop=float(stop), target=float(target), liq=liquidation, leverage=requested_leverage)
        raw_quantity = _decimal(budget / cost_per_unit)
        quantity = _round_to_step(raw_quantity, qty_step, ROUND_FLOOR)
        if quantity < min_qty:
            return reject("rounded_quantity_below_exchange_minimum", stop=float(stop), target=float(target), liq=liquidation, leverage=requested_leverage)
        if quantity > max_qty:
            quantity = _round_to_step(max_qty, qty_step, ROUND_FLOOR)
        estimated_risk = float(quantity) * cost_per_unit
        utilization = estimated_risk / budget
        if estimated_risk > budget + max(1e-10, budget * 1e-12):
            return reject("risk_budget_exceeded", stop=float(stop), target=float(target), qty=float(quantity), risk=estimated_risk, liq=liquidation, leverage=requested_leverage)
        if utilization < self.minimum_utilization:
            return reject("quantity_precision_cannot_meet_configured_risk_tolerance", stop=float(stop), target=float(target), qty=float(quantity), risk=estimated_risk, liq=liquidation, leverage=requested_leverage)
        required_margin = float(quantity) * float(entry) / requested_leverage
        if required_margin > equity:
            return reject("required_margin_exceeds_equity", stop=float(stop), target=float(target), qty=float(quantity), risk=estimated_risk, margin=required_margin, liq=liquidation, leverage=requested_leverage)
        return RiskDecision(
            True, "approved", direction, float(entry), float(stop), float(target),
            float(quantity), equity, budget, estimated_risk, utilization,
            required_margin, float(requested_leverage), liquidation,
            float(quantity) * stop_risk_per_unit,
            float(quantity) * fees_per_unit,
            float(quantity) * slippage_per_unit,
            float(quantity) * funding_per_unit,
        )

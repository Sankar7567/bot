from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


DEV_START = "2026-06-01T00:00:00+00:00"
DEV_END = "2026-11-01T00:00:00+00:00"
HOLDOUT_START = "2026-11-01T00:00:00+00:00"
HOLDOUT_END = "2026-12-01T00:00:00+00:00"
PLANNED_RISK_FRACTION = 0.05
ACCEPTANCE_ROI_FRACTION = 0.30


class IncompleteConfiguration(ValueError):
    def __init__(self, missing: list[str]):
        self.missing = missing
        super().__init__("Required Phase 3 configuration is unset: " + ", ".join(missing))


def load_config(path: Path | str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Phase 3 configuration must be a JSON object")
    return config


def _value(config: dict[str, Any], dotted_path: str) -> Any:
    current: Any = config
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _number(config: dict[str, Any], dotted_path: str) -> float:
    value = _value(config, dotted_path)
    if isinstance(value, bool):
        raise ValueError(f"{dotted_path} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{dotted_path} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{dotted_path} must be a finite number")
    return result


REQUIRED_RESEARCH_SETTINGS = [
    "data.timeframe",
    "data.initial_equity",
    "strategy.prediction_horizon_bars",
    "strategy.entry_policy",
    "strategy.minimum_directional_return",
    "strategy.opportunity_probability_threshold",
    "strategy.stop_distance_multiplier",
    "strategy.take_profit_distance_multiplier",
    "strategy.minimum_stop_fraction",
    "strategy.maximum_stop_fraction",
    "strategy.minimum_reward_to_risk",
    "strategy.maximum_reward_to_risk",
    "portfolio.max_open_positions",
    "portfolio.candidate_selection_policy",
    "risk.requested_leverage",
    "risk.liquidation_safety_buffer_fraction",
    "risk.minimum_risk_budget_utilization",
    "costs.taker_fee_rate_per_side",
    "costs.slippage_bps_per_side",
    "costs.funding_rate_per_8h_assumption",
    "market_rules_by_symbol",
    "model_candidates",
]


def validate_config(config: dict[str, Any], *, require_complete: bool = True) -> list[str]:
    if not isinstance(config, dict):
        raise ValueError("Phase 3 configuration must be a JSON object")
    for key in ("data", "strategy", "portfolio", "risk", "costs", "walk_forward", "acceptance", "resources", "paths"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"{key} must be a JSON object")
    missing = [
        path for path in REQUIRED_RESEARCH_SETTINGS
        if _value(config, path) in (None, "") or (path == "market_rules_by_symbol" and not _value(config, path))
    ]
    if _value(config, "risk.planned_risk_fraction") != PLANNED_RISK_FRACTION:
        raise ValueError("risk.planned_risk_fraction must remain exactly 0.05")
    acceptance = config["acceptance"]
    if acceptance.get("development_average_daily_net_roi_min") != ACCEPTANCE_ROI_FRACTION:
        raise ValueError("Development average daily net ROI threshold must remain 0.30")
    if acceptance.get("holdout_average_daily_net_roi_min") != ACCEPTANCE_ROI_FRACTION:
        raise ValueError("Holdout average daily net ROI threshold must remain 0.30")
    resources = config["resources"]
    for key in ("max_trials", "max_rows_per_fold", "max_validation_rows_per_fold", "max_signals_per_fold", "max_runtime_seconds", "n_jobs", "random_seed"):
        if key not in resources or resources[key] in (None, ""):
            raise ValueError(f"resources.{key} must be set")
    for key in ("max_trials", "max_rows_per_fold", "max_validation_rows_per_fold", "max_runtime_seconds", "n_jobs"):
        value = _number(config, f"resources.{key}")
        if value < 1 or int(value) != value:
            raise ValueError(f"resources.{key} must be a finite positive integer")
    value = _number(config, "resources.max_signals_per_fold")
    if value < 1 or int(value) != value:
        raise ValueError("resources.max_signals_per_fold must be a finite positive integer")
    seed = _number(config, "resources.random_seed")
    if int(seed) != seed:
        raise ValueError("resources.random_seed must be an integer")
    if int(resources["n_jobs"]) != 1:
        raise ValueError("resources.n_jobs must remain 1 for bounded, reproducible local CPU runs")
    if require_complete and missing:
        raise IncompleteConfiguration(missing)
    if missing:
        return missing

    timeframe = config["data"]["timeframe"]
    if timeframe not in {"1m", "15m"}:
        raise ValueError("data.timeframe must be '1m' or '15m'")
    for path in ("strategy.prediction_horizon_bars", "portfolio.max_open_positions"):
        value = _number(config, path)
        if value <= 0 or int(value) != value:
            raise ValueError(f"{path} must be a positive integer")
    if _number(config, "risk.requested_leverage") < 1:
        raise ValueError("risk.requested_leverage must be at least 1")
    if int(config["portfolio"]["max_open_positions"]) != 1:
        raise ValueError("This version requires max_open_positions=1 for deterministic account-equity accounting")
    if config["portfolio"]["candidate_selection_policy"] != "highest_probability_then_symbol":
        raise ValueError("candidate_selection_policy must be explicitly set to 'highest_probability_then_symbol'")
    if config["strategy"]["entry_policy"] != "probability_threshold":
        raise ValueError("entry_policy must be explicitly set to 'probability_threshold'")
    if not isinstance(config["market_rules_by_symbol"], dict) or not config["market_rules_by_symbol"]:
        raise ValueError("market_rules_by_symbol must contain explicit exchange precision and leverage rules")
    requested_leverage = _number(config, "risk.requested_leverage")
    for symbol, rule in config["market_rules_by_symbol"].items():
        if not isinstance(symbol, str) or not symbol or not isinstance(rule, dict):
            raise ValueError("Each market_rules_by_symbol entry must map a symbol to an object")
        required = ("tick_size", "quantity_step", "minimum_quantity", "maximum_quantity", "maximum_leverage", "maintenance_margin_rate")
        absent = [key for key in required if rule.get(key) in (None, "")]
        if absent:
            raise ValueError(f"market_rules_by_symbol.{symbol} missing {', '.join(absent)}")
        for key in required:
            try:
                value = float(rule[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"market_rules_by_symbol.{symbol}.{key} must be numeric") from exc
            if not math.isfinite(value):
                raise ValueError(f"market_rules_by_symbol.{symbol}.{key} must be finite")
        if min(float(rule["tick_size"]), float(rule["quantity_step"]), float(rule["minimum_quantity"]), float(rule["maximum_quantity"])) <= 0:
            raise ValueError(f"market_rules_by_symbol.{symbol} precision and quantity limits must be positive")
        if float(rule["maximum_quantity"]) < float(rule["minimum_quantity"]):
            raise ValueError(f"market_rules_by_symbol.{symbol}.maximum_quantity must be >= minimum_quantity")
        if float(rule["maximum_leverage"]) < requested_leverage:
            raise ValueError(f"risk.requested_leverage exceeds market_rules_by_symbol.{symbol}.maximum_leverage")
        if not 0 <= float(rule["maintenance_margin_rate"]) < 1:
            raise ValueError(f"market_rules_by_symbol.{symbol}.maintenance_margin_rate must be in [0, 1)")
    if _number(config, "data.initial_equity") <= 0:
        raise ValueError("data.initial_equity must be positive")
    numeric_paths = [
        "strategy.minimum_directional_return", "strategy.opportunity_probability_threshold",
        "strategy.stop_distance_multiplier", "strategy.take_profit_distance_multiplier",
        "strategy.minimum_stop_fraction", "strategy.maximum_stop_fraction",
        "strategy.minimum_reward_to_risk", "strategy.maximum_reward_to_risk",
        "risk.liquidation_safety_buffer_fraction", "risk.minimum_risk_budget_utilization",
        "costs.taker_fee_rate_per_side", "costs.slippage_bps_per_side",
        "costs.funding_rate_per_8h_assumption",
    ]
    values = {path: _number(config, path) for path in numeric_paths}
    if values["strategy.minimum_directional_return"] < 0:
        raise ValueError("strategy.minimum_directional_return must be nonnegative")
    if not 0 < values["strategy.opportunity_probability_threshold"] <= 1:
        raise ValueError("strategy.opportunity_probability_threshold must be in (0, 1]")
    if values["strategy.stop_distance_multiplier"] <= 0 or values["strategy.take_profit_distance_multiplier"] <= 0:
        raise ValueError("Stop and take-profit distance multipliers must be positive")
    if not 0 < values["strategy.minimum_stop_fraction"] <= values["strategy.maximum_stop_fraction"] < 1:
        raise ValueError("maximum_stop_fraction must be >= minimum_stop_fraction")
    if not 0 < values["strategy.minimum_reward_to_risk"] <= values["strategy.maximum_reward_to_risk"]:
        raise ValueError("maximum_reward_to_risk must be >= minimum_reward_to_risk")
    if not 0 <= values["risk.liquidation_safety_buffer_fraction"] < 1:
        raise ValueError("risk.liquidation_safety_buffer_fraction must be in [0, 1)")
    if not 0 < values["risk.minimum_risk_budget_utilization"] <= 1:
        raise ValueError("risk.minimum_risk_budget_utilization must be in (0, 1]")
    if values["costs.taker_fee_rate_per_side"] < 0 or values["costs.slippage_bps_per_side"] < 0:
        raise ValueError("Execution cost assumptions cannot be negative")
    for split, expected in (("development", (DEV_START, DEV_END)), ("holdout", (HOLDOUT_START, HOLDOUT_END))):
        actual = (config["data"][f"{split}_start_utc"], config["data"][f"{split}_end_exclusive_utc"])
        if actual != expected:
            raise ValueError(f"{split} UTC bounds must remain {expected[0]} to {expected[1]}")
    candidates = config["model_candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("model_candidates must be a finite, non-empty list")
    families = {candidate.get("family") for candidate in candidates if isinstance(candidate, dict)}
    if not {"xgboost", "random_forest", "baseline"}.issubset(families):
        raise ValueError("model_candidates must include XGBoost, Random Forest, and baseline candidates")
    if int(resources.get("max_rows_per_fold", 0)) < 10:
        raise ValueError("Finite positive row and runtime budgets are required")
    months = config["walk_forward"].get("validation_months", [])
    if len(months) < 2 or months != sorted(set(months)) or any(month not in {"2026-08", "2026-09", "2026-10"} for month in months):
        raise ValueError("validation_months must be an ordered subset of 2026-08, 2026-09, 2026-10 with at least two folds")
    return []

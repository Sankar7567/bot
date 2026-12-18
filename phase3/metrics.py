from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calculate_performance(
    trades: pd.DataFrame,
    daily_marks: pd.DataFrame,
    *,
    initial_equity: float,
    period_start_utc: Any,
    period_end_exclusive_utc: Any,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Calculate account metrics on every UTC date, including dates without trades."""
    start = pd.Timestamp(period_start_utc)
    end = pd.Timestamp(period_end_exclusive_utc)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    days = pd.date_range(start.normalize(), (end - pd.Timedelta(days=1)).normalize(), freq="D", tz="UTC")
    if len(days) == 0:
        raise ValueError("Performance period must include at least one UTC day")
    equity_by_day: dict[str, float] = {}
    if not daily_marks.empty:
        normalized = daily_marks.copy()
        normalized["date_utc"] = pd.to_datetime(normalized["date_utc"], utc=True).dt.strftime("%Y-%m-%d")
        normalized = normalized.sort_values("date_utc", kind="stable").drop_duplicates("date_utc", keep="last")
        equity_by_day = dict(zip(normalized["date_utc"], pd.to_numeric(normalized["equity"], errors="coerce")))
    equity = float(initial_equity)
    rows: list[dict[str, Any]] = []
    for day in days:
        date_key = day.strftime("%Y-%m-%d")
        if date_key in equity_by_day and np.isfinite(equity_by_day[date_key]):
            equity = float(equity_by_day[date_key])
        previous = float(rows[-1]["equity"]) if rows else float(initial_equity)
        rows.append({"date_utc": date_key, "equity": equity, "daily_net_roi": equity / previous - 1.0})
    curve = pd.DataFrame(rows)
    daily_roi = curve["daily_net_roi"].to_numpy(dtype="float64")
    equity_values = np.r_[float(initial_equity), curve["equity"].to_numpy(dtype="float64")]
    running_peak = np.maximum.accumulate(equity_values)
    drawdowns = np.divide(equity_values - running_peak, running_peak, out=np.zeros_like(equity_values), where=running_peak != 0)
    net = pd.to_numeric(trades.get("net_pnl", pd.Series(dtype="float64")), errors="coerce").fillna(0).to_numpy(dtype="float64")
    winners = net[net > 0]
    losers = net[net < 0]
    gross_profit = float(winners.sum())
    gross_loss = float(abs(losers.sum()))
    standard_deviation = float(np.std(daily_roi, ddof=1)) if len(daily_roi) > 1 else 0.0
    downside = daily_roi[daily_roi < 0]
    downside_std = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
    summary = {
        "average_daily_net_roi": float(np.mean(daily_roi)),
        "maximum_drawdown": float(abs(np.min(drawdowns))),
        "profit_factor": gross_profit / gross_loss if gross_loss else (None if gross_profit == 0 else "unbounded_no_losses"),
        "win_rate": float(np.mean(net > 0)) if len(net) else 0.0,
        "expectancy_net_per_trade": float(np.mean(net)) if len(net) else 0.0,
        "sharpe_daily_annualized": float(np.mean(daily_roi) / standard_deviation * np.sqrt(365)) if standard_deviation > 0 else 0.0,
        "sortino_daily_annualized": float(np.mean(daily_roi) / downside_std * np.sqrt(365)) if downside_std > 0 else 0.0,
        "total_net_profit": float(net.sum()),
        "ending_equity": float(curve["equity"].iloc[-1]),
        "trade_count": int(len(trades)),
        "days_in_period": int(len(curve)),
    }
    return summary, curve

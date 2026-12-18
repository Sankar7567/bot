from __future__ import annotations

import json
import html
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def write_reports(
    output_dir: Path,
    *,
    summary: dict[str, Any],
    development_folds: list[dict[str, Any]],
    holdout_summary: dict[str, Any] | None,
    trades: pd.DataFrame,
    risk_audit: pd.DataFrame,
    equity_curve: pd.DataFrame,
    run_resources: dict[str, Any],
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    trades.to_csv(output_dir / "trade_by_trade.csv", index=False)
    risk_audit.to_csv(output_dir / "risk_audit.csv", index=False)
    equity_curve.to_csv(output_dir / "daily_equity.csv", index=False)
    folds = pd.DataFrame(development_folds)
    if not folds.empty:
        folds = folds.map(_excel_safe_value)
    if not trades.empty:
        per_symbol = trades.groupby("symbol", as_index=False).agg(
            trade_count=("net_pnl", "size"), total_net_profit=("net_pnl", "sum"),
            average_net_profit=("net_pnl", "mean"), win_rate=("net_pnl", lambda values: float((values > 0).mean())),
        )
    else:
        per_symbol = pd.DataFrame(columns=["symbol", "trade_count", "total_net_profit", "average_net_profit", "win_rate"])

    equity = pd.to_numeric(equity_curve.get("equity", pd.Series(dtype="float64")), errors="coerce")
    peak = equity.cummax() if not equity.empty else equity
    drawdown = (equity - peak) / peak if not equity.empty else equity
    drawdown_frame = pd.DataFrame({"date_utc": equity_curve.get("date_utc", pd.Series(dtype="string")), "drawdown": drawdown})
    workbook = output_dir / "performance.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame([{"metric": key, "value": _excel_safe_value(value)} for key, value in summary.items()]).to_excel(writer, sheet_name="Overall", index=False)
        folds.to_excel(writer, sheet_name="Development folds", index=False)
        pd.DataFrame([holdout_summary or {"status": "not_accessed"}]).map(_excel_safe_value).to_excel(writer, sheet_name="Independent holdout", index=False)
        per_symbol.to_excel(writer, sheet_name="Performance by symbol", index=False)
        equity_curve.to_excel(writer, sheet_name="Daily equity", index=False)
        drawdown_frame.to_excel(writer, sheet_name="Drawdown", index=False)
        configuration_rows = []
        for key, value in config.items():
            serialized = json.dumps(value, default=str, sort_keys=True) if isinstance(value, (dict, list, tuple)) else str(value)
            # Excel truncates individual cells at 32,767 characters. Keep full
            # exchange-rule maps by splitting large settings into numbered
            # chunks in separate rows.
            chunks = [serialized[index:index + 30_000] for index in range(0, len(serialized), 30_000)] or [""]
            configuration_rows.extend(
                {"setting": key, "chunk": index + 1, "value": chunk}
                for index, chunk in enumerate(chunks)
            )
        pd.DataFrame(configuration_rows, columns=["setting", "chunk", "value"]).to_excel(
            writer, sheet_name="Configuration", index=False,
        )
        pd.DataFrame([run_resources]).to_excel(writer, sheet_name="Runtime resources", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions

    _write_equity_drawdown_svg(output_dir / "equity_and_drawdown.svg", equity_curve, drawdown)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    (output_dir / "run_resources.json").write_text(json.dumps(run_resources, indent=2, default=str) + "\n", encoding="utf-8")


def _excel_safe_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str, sort_keys=True)
    return value


def _write_equity_drawdown_svg(path: Path, curve: pd.DataFrame, drawdown: pd.Series) -> None:
    width, height = 1200, 760
    left, right = 95, 1160
    equity_top, equity_bottom = 70, 340
    dd_top, dd_bottom = 430, 680
    dates = curve["date_utc"].astype(str).tolist() if not curve.empty else []
    equities = pd.to_numeric(curve.get("equity", pd.Series(dtype="float64")), errors="coerce").to_numpy(dtype="float64")
    dd_values = pd.to_numeric(drawdown, errors="coerce").to_numpy(dtype="float64") if not drawdown.empty else np.array([], dtype="float64")

    def x_at(index: int) -> float:
        return left if len(dates) <= 1 else left + (right - left) * index / (len(dates) - 1)

    def scaled_y(value: float, minimum: float, maximum: float, top: float, bottom: float) -> float:
        if maximum <= minimum:
            maximum = minimum + 1.0
        return bottom - (value - minimum) * (bottom - top) / (maximum - minimum)

    finite_equity = equities[np.isfinite(equities)]
    finite_dd = dd_values[np.isfinite(dd_values)]
    eq_min = float(finite_equity.min()) if len(finite_equity) else 0.0
    eq_max = float(finite_equity.max()) if len(finite_equity) else 1.0
    eq_pad = (eq_max - eq_min) * 0.08 or max(abs(eq_max) * 0.02, 1.0)
    dd_min = min(float(finite_dd.min()), 0.0) if len(finite_dd) else 0.0
    dd_max = max(float(finite_dd.max()), 0.0) if len(finite_dd) else 0.0
    dd_pad = (dd_max - dd_min) * 0.08 or 0.01
    eq_min, eq_max = eq_min - eq_pad, eq_max + eq_pad
    dd_min, dd_max = dd_min - dd_pad, dd_max + dd_pad

    equity_points = " ".join(f"{x_at(i):.1f},{scaled_y(value, eq_min, eq_max, equity_top, equity_bottom):.1f}" for i, value in enumerate(equities) if math.isfinite(value))
    dd_points = [(x_at(i), scaled_y(value, dd_min, dd_max, dd_top, dd_bottom)) for i, value in enumerate(dd_values) if math.isfinite(value)]
    dd_baseline = scaled_y(0.0, dd_min, dd_max, dd_top, dd_bottom)
    dd_path = ""
    if dd_points:
        dd_path = f"M {dd_points[0][0]:.1f} {dd_baseline:.1f} " + " ".join(f"L {x:.1f} {y:.1f}" for x, y in dd_points) + f" L {dd_points[-1][0]:.1f} {dd_baseline:.1f} Z"
    start_label = html.escape(dates[0] if dates else "")
    end_label = html.escape(dates[-1] if dates else "")
    equity_label = f"{eq_min + eq_pad:,.2f} to {eq_max - eq_pad:,.2f}" if finite_equity.size else "no data"
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#1f2937}.grid{stroke:#d1d5db;stroke-width:1}.axis{stroke:#374151;stroke-width:1.4}</style>',
        '<text x="95" y="34" font-size="22" font-weight="700">Development equity and drawdown</text>',
        f'<text x="95" y="58" font-size="13">UTC account equity ({html.escape(equity_label)})</text>',
        f'<line class="axis" x1="{left}" y1="{equity_top}" x2="{left}" y2="{equity_bottom}"/><line class="axis" x1="{left}" y1="{equity_bottom}" x2="{right}" y2="{equity_bottom}"/>',
        f'<text x="95" y="400" font-size="13">Drawdown fraction</text>',
        f'<line class="axis" x1="{left}" y1="{dd_top}" x2="{left}" y2="{dd_bottom}"/><line class="axis" x1="{left}" y1="{dd_baseline:.1f}" x2="{right}" y2="{dd_baseline:.1f}"/>',
        f'<text x="{left}" y="720" font-size="12">{start_label}</text>',
        f'<text x="{right}" y="720" text-anchor="end" font-size="12">{end_label}</text>',
    ]
    for tick in range(1, 5):
        y_eq = equity_top + (equity_bottom - equity_top) * tick / 5
        y_dd = dd_top + (dd_bottom - dd_top) * tick / 5
        lines.append(f'<line class="grid" x1="{left}" y1="{y_eq:.1f}" x2="{right}" y2="{y_eq:.1f}"/>')
        lines.append(f'<line class="grid" x1="{left}" y1="{y_dd:.1f}" x2="{right}" y2="{y_dd:.1f}"/>')
    if equity_points:
        lines.append(f'<polyline points="{equity_points}" fill="none" stroke="#2563eb" stroke-width="2.3" stroke-linejoin="round"/>')
    if dd_path:
        lines.append(f'<path d="{dd_path}" fill="#dc2626" fill-opacity="0.45" stroke="#b91c1c" stroke-width="1.5"/>')
    if not dates:
        lines.append('<text x="600" y="220" text-anchor="middle" font-size="18">No performance rows available</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

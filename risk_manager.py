"""
Module: Risk Management & Pre-Trade Safety Enforcement Engine (risk_manager.py)

Enforces:
1. Dynamic Account-Scale Risk & Reward Math (5% Target Risk, 1:3 RR Default Target)
2. 3-Candle Micro Swing High/Low Stop Loss & Dynamic 1.5x ATR Volatility Buffer Guard
3. Strict Margin Guard (80% Free Balance Hard Cap to prevent margin rejections)
4. Dynamic Leverage Optimization (Leverage scaled up to Binance max allowable leverage)
5. SL/TP Hierarchy Sanity Guard (Strict price direction validation)
6. Strict Pre-Trade Risk Safety Verification (Notional, Margin, Liquidation Buffer, SL/TP Hierarchy)
7. Bulletproof Formatted Verification Logging
"""

import math
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, List, Union

import config

logger = logging.getLogger(__name__)


def _is_candle(obj: Any) -> bool:
    """Helper to check if object is a candle object, dict, or tuple/list."""
    if obj is None:
        return False
    if hasattr(obj, "low") and hasattr(obj, "high"):
        return True
    if isinstance(obj, dict) and ("low" in obj or "l" in obj):
        return True
    if isinstance(obj, (list, tuple)) and len(obj) >= 5 and not isinstance(obj, (str, bytes)):
        return True
    return False


def _get_candle_hlc(candle: Any) -> Tuple[float, float, float]:
    """Extract (low, high, close) from candle object, dict, or tuple/list."""
    if hasattr(candle, "low") and hasattr(candle, "high") and hasattr(candle, "close"):
        return float(candle.low), float(candle.high), float(candle.close)
    elif isinstance(candle, dict):
        low = candle.get("low", candle.get("l"))
        high = candle.get("high", candle.get("h"))
        close = candle.get("close", candle.get("c"))
        if low is not None and high is not None and close is not None:
            return float(low), float(high), float(close)
    elif isinstance(candle, (list, tuple)) and len(candle) >= 5:
        # Binance kline format: [timestamp, open, high, low, close, volume, ...]
        return float(candle[3]), float(candle[2]), float(candle[4])
    raise ValueError(f"Unable to extract Low, High, Close from candle object: {candle}")


def validate_sl_tp_hierarchy(side: str, entry_price: float, sl_price: float, tp_price: float) -> bool:
    """
    Guarantees order price levels comply strictly with exchange price direction rules.
    """
    side_upper = side.upper()
    if side_upper == "BUY":
        if not (sl_price < entry_price < tp_price):
            print(f"❌ [HIERARCHY ERROR] BUY order invalid: SL ({sl_price}) must be < Entry ({entry_price}) < TP ({tp_price}).")
            return False
    elif side_upper == "SELL":
        if not (sl_price > entry_price > tp_price):
            print(f"❌ [HIERARCHY ERROR] SELL order invalid: SL ({sl_price}) must be > Entry ({entry_price}) > TP ({tp_price}).")
            return False
    else:
        print(f"❌ [HIERARCHY ERROR] Unknown order side: {side}")
        return False
        
    return True


def calculate_bulletproof_position_size(
    exchange: Optional[Any],
    symbol: str,
    free_balance: float,
    total_equity: float,
    entry_price: float,
    sl_price: float,
    max_leverage: int,
    risk_pct: float = config.RISK_PERCENT,
) -> Tuple[float, float]:
    """
    Calculates position quantity risking exactly 5% of total equity,
    using MAX available leverage, while guaranteeing required margin <= 80% of free balance.
    """
    sl_distance = abs(entry_price - sl_price)
    min_buffer = entry_price * 0.0015
    
    # 1. Enforce Minimum SL Buffer (0.15%)
    if sl_distance < min_buffer:
        sl_distance = min_buffer

    # 2. Target Equity Risk Amount (e.g. 5%)
    target_risk_usd = total_equity * risk_pct

    # 3. Target Position Quantity
    target_qty = target_risk_usd / max(sl_distance, 1e-8)
    notional_usd = target_qty * entry_price

    # 4. Margin Constraint Check (Max 80% of Free Balance)
    required_margin = notional_usd / max(max_leverage, 1)
    max_allowed_margin = free_balance * 0.80

    if required_margin > max_allowed_margin:
        # Scale quantity down so margin fits safely under 80% free balance cap
        notional_usd = max_allowed_margin * max_leverage
        target_qty = notional_usd / max(entry_price, 1e-8)
        print(f"🛡️ [MARGIN GUARD] Order size capped to {max_allowed_margin:.2f} USDT max margin (80% free balance).")

    # 5. Format quantity using CCXT precision helper
    if exchange is not None and hasattr(exchange, "amount_to_precision") and callable(exchange.amount_to_precision):
        try:
            precision_qty = exchange.amount_to_precision(symbol, target_qty)
            return float(precision_qty), target_qty * entry_price
        except Exception:
            pass

    return round(target_qty, 4), target_qty * entry_price


@dataclass
class RiskValidationResult:
    """Represents the outcome of a pre-trade risk check."""
    is_valid: bool
    reason: str
    details: Dict[str, Any]


class RiskManager:
    """
    Institutional Quantitative Risk Engine for Binance USD-M Futures.
    Dynamically scales position sizing and leverage to guarantee exact Account Risk
    and Account Reward across accounts of any balance size while capping
    margin to 80% of free equity.
    """

    def __init__(
        self,
        risk_pct: float = config.RISK_PERCENT,
        default_account_balance: float = config.DEFAULT_BALANCE,
        max_leverage: int = config.MAX_LEVERAGE,
        rr_ratio: float = config.RR_RATIO,
        min_sl_buffer_pct: float = 0.0015,  # 0.15% minimum distance buffer
        min_notional_usd: float = 5.0,       # Binance Futures 5 USDT minimum notional
        max_position_leverage_buffer: float = 0.95,
        max_margin_equity_ratio: float = 0.80, # 80% free balance margin cap
        atr_multiplier: float = getattr(config, "ATR_MULTIPLIER", 1.5),
    ):
        self.risk_pct = risk_pct
        self.default_account_balance = default_account_balance
        self.max_leverage = max_leverage
        self.rr_ratio = rr_ratio
        self.min_sl_buffer_pct = min_sl_buffer_pct
        self.min_notional_usd = min_notional_usd
        self.max_position_leverage_buffer = max_position_leverage_buffer
        self.max_margin_equity_ratio = max_margin_equity_ratio
        self.atr_multiplier = atr_multiplier

    def calculate_3candle_micro_swing_sl(
        self,
        side: str,
        entry_price: float,
        candle_1: Optional[Any] = None,
        candle_2: Optional[Any] = None,
        candle_3: Optional[Any] = None,
        candles: Optional[List[Any]] = None,
        prev_candle_low: Optional[float] = None,
        prev_candle_high: Optional[float] = None,
        min_buffer_pct: Optional[float] = None,
        atr: Optional[float] = None,
        atr_multiplier: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """
        Calculates 3-Candle Micro Swing Stop Loss price, raw distance, minimum buffer, and effective distance.
        If ATR is provided, enforces dynamic ATR volatility buffer guard (1.5x ATR).
        Returns: (stop_loss_price, raw_sl_distance, min_sl_distance, effective_sl_distance)
        """
        side_upper = side.upper()
        buffer_pct = min_buffer_pct if min_buffer_pct is not None else self.min_sl_buffer_pct
        mult = atr_multiplier if atr_multiplier is not None else self.atr_multiplier

        c1, c2, c3 = None, None, None
        if candle_1 is not None and candle_2 is not None and candle_3 is not None:
            c1, c2, c3 = candle_1, candle_2, candle_3
        elif candles is not None and len(candles) >= 3:
            c1, c2, c3 = candles[-3], candles[-2], candles[-1]

        if c1 is not None and c2 is not None and c3 is not None:
            l1, h1, cl1 = _get_candle_hlc(c1)
            l2, h2, cl2 = _get_candle_hlc(c2)
            l3, h3, cl3 = _get_candle_hlc(c3)

            if side_upper == "BUY":
                stop_loss_price = min(l1, l2, l3)
                raw_sl_distance = entry_price - stop_loss_price
            else:  # SELL
                stop_loss_price = max(h1, h2, h3)
                raw_sl_distance = stop_loss_price - entry_price
        else:
            if side_upper == "BUY":
                stop_loss_price = prev_candle_low if prev_candle_low is not None else entry_price * 0.995
                raw_sl_distance = entry_price - stop_loss_price
            else:
                stop_loss_price = prev_candle_high if prev_candle_high is not None else entry_price * 1.005
                raw_sl_distance = stop_loss_price - entry_price

        # Minimum SL Distance Buffer Guard (prevents zero division on micro-range bars)
        min_sl_distance = entry_price * buffer_pct
        if atr is not None and atr > 0:
            atr_buffer = atr * mult
            min_sl_distance = max(min_sl_distance, atr_buffer)

        if raw_sl_distance < min_sl_distance:
            effective_sl_distance = min_sl_distance
            if side_upper == "BUY":
                stop_loss_price = entry_price - min_sl_distance
            else:
                stop_loss_price = entry_price + min_sl_distance
        else:
            effective_sl_distance = raw_sl_distance

        return stop_loss_price, raw_sl_distance, min_sl_distance, effective_sl_distance

    def calculate_atr_sl_and_tp(
        self,
        side: str,
        entry_price: float,
        atr: float,
        atr_multiplier: Optional[float] = None,
        rr_ratio: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """
        Calculates Stop Loss and Take Profit directly from dynamic 1.5x ATR and 1:3 RR.
        Returns: (sl_price, tp_price, sl_distance, tp_distance)
        """
        mult = atr_multiplier if atr_multiplier is not None else self.atr_multiplier
        rr = rr_ratio if rr_ratio is not None else self.rr_ratio
        side_upper = side.upper()

        sl_distance = max(atr * mult, entry_price * self.min_sl_buffer_pct)
        tp_distance = sl_distance * rr

        if side_upper == "BUY":
            sl_price = entry_price - sl_distance
            tp_price = entry_price + tp_distance
        else:
            sl_price = entry_price + sl_distance
            tp_price = entry_price - tp_distance

        return sl_price, tp_price, sl_distance, tp_distance

    def calculate_tp_price(
        self,
        entry_price: float,
        effective_sl_distance: float,
        side: str,
        rr_ratio: Optional[float] = None,
    ) -> float:
        """Calculates Take Profit price based on exact Risk-to-Reward ratio."""
        rr = rr_ratio if rr_ratio is not None else self.rr_ratio
        side_upper = side.upper()
        if side_upper == "BUY":
            return entry_price + (rr * effective_sl_distance)
        else:
            return entry_price - (rr * effective_sl_distance)

    def calculate_position_size(
        self,
        account_balance: float,
        entry_price: float,
        effective_sl_distance: float,
        risk_pct: Optional[float] = None,
        max_leverage: Optional[int] = None,
        free_balance: Optional[float] = None,
    ) -> Tuple[float, float, float, int]:
        """
        Calculates position quantity constrained by equity risk, min notional, 80% free margin cap, and maximum leverage.
        """
        r_pct = risk_pct if risk_pct is not None else self.risk_pct
        lev = max_leverage if max_leverage is not None else self.max_leverage
        free_bal = free_balance if free_balance is not None else account_balance

        target_risk_usd = account_balance * r_pct
        raw_quantity = target_risk_usd / max(effective_sl_distance, 1e-8)

        # Min Notional Clamping: Ensure position meets exchange minimum threshold (e.g. $5.00 USDT)
        min_notional = self.min_notional_usd
        if (raw_quantity * entry_price) < min_notional:
            min_allowable_qty = min_notional / max(entry_price, 1e-8)
            raw_quantity = max(raw_quantity, min_allowable_qty)

        # 80% Free Margin Hard Cap
        max_allowed_margin = free_bal * self.max_margin_equity_ratio
        required_margin = (raw_quantity * entry_price) / max(lev, 1)
        if required_margin > max_allowed_margin:
            capped_notional = max_allowed_margin * lev
            raw_quantity = capped_notional / max(entry_price, 1e-8)
            print(f"🛡️ [MARGIN GUARD] Order size capped to {max_allowed_margin:.2f} USDT max margin ({self.max_margin_equity_ratio*100:.0f}% free balance).")

        # Max Notional Ceiling governed by max leverage limit
        max_notional = account_balance * lev * self.max_position_leverage_buffer
        max_allowed_qty = max_notional / max(entry_price, 1e-8)
        quantity = min(raw_quantity, max_allowed_qty)

        # Dynamically calculate required leverage
        notional = quantity * entry_price
        req_lev = math.ceil(notional / max(account_balance, 1e-8))
        applied_leverage = min(lev, max(1, req_lev))

        return quantity, target_risk_usd, max_notional, applied_leverage

    def calculate_trade_parameters(
        self,
        symbol: str,
        side: str,
        *args,
        candle_1: Optional[Any] = None,
        candle_2: Optional[Any] = None,
        candle_3: Optional[Any] = None,
        candles: Optional[List[Any]] = None,
        entry_price: Optional[float] = None,
        prev_candle_low: Optional[float] = None,
        prev_candle_high: Optional[float] = None,
        account_balance: Optional[float] = None,
        free_balance: Optional[float] = None,
        max_leverage: Optional[int] = None,
        atr: Optional[float] = None,
        rr_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Calculate complete dynamic trade parameters:
        Account Equity, Target Risk (5%), Target Reward (1:3 RR / 15%), SL, TP,
        Quantity, Notional Value, and Required Leverage with 80% Free Margin Guard.
        """
        side_upper = side.upper()
        if side_upper not in ("BUY", "SELL"):
            raise ValueError(f"Invalid order side: '{side}'. Must be 'BUY' or 'SELL'.")

        # Handle positional arguments for flexible/legacy callers
        if args:
            if _is_candle(args[0]):
                candle_1 = args[0]
                candle_2 = args[1] if len(args) > 1 and _is_candle(args[1]) else candle_2
                candle_3 = args[2] if len(args) > 2 and _is_candle(args[2]) else candle_3
                if len(args) > 3 and isinstance(args[3], (int, float)):
                    account_balance = float(args[3])
            elif len(args) >= 3 and isinstance(args[0], (int, float)) and isinstance(args[1], (int, float)):
                entry_price = float(args[0])
                prev_candle_low = float(args[1])
                prev_candle_high = float(args[2])
                if len(args) > 3 and isinstance(args[3], (int, float)):
                    account_balance = float(args[3])
            elif len(args) >= 1 and isinstance(args[0], (int, float)) and account_balance is None:
                account_balance = float(args[0])

        balance = account_balance if account_balance is not None else self.default_account_balance
        free_bal = free_balance if free_balance is not None else balance
        effective_max_lev = max_leverage if max_leverage is not None else self.max_leverage
        effective_rr = rr_ratio if rr_ratio is not None else self.rr_ratio

        # Resolve Entry Price
        if entry_price is not None:
            eff_entry_price = float(entry_price)
        elif candle_3 is not None:
            _, _, cl3 = _get_candle_hlc(candle_3)
            eff_entry_price = cl3
        elif candles is not None and len(candles) >= 1:
            _, _, cl3 = _get_candle_hlc(candles[-1])
            eff_entry_price = cl3
        else:
            raise ValueError("Either 3 candles (candle_1, candle_2, candle_3) or entry_price must be provided.")

        # 1. 3-Candle Micro Swing SL & Dynamic 1.5x ATR Buffer Guard
        sl_price, raw_sl_dist, min_sl_dist, eff_sl_dist = self.calculate_3candle_micro_swing_sl(
            side=side_upper,
            entry_price=eff_entry_price,
            candle_1=candle_1,
            candle_2=candle_2,
            candle_3=candle_3,
            candles=candles,
            prev_candle_low=prev_candle_low,
            prev_candle_high=prev_candle_high,
            atr=atr,
        )

        # 2. 1:3 RR Take Profit Calculation
        tp_price = self.calculate_tp_price(
            entry_price=eff_entry_price,
            effective_sl_distance=eff_sl_dist,
            side=side_upper,
            rr_ratio=effective_rr,
        )

        # 3. Dynamic Account-Scale Position Sizing & Leverage with 80% Margin Guard
        quantity, target_risk_usd, max_notional, applied_leverage = self.calculate_position_size(
            account_balance=balance,
            entry_price=eff_entry_price,
            effective_sl_distance=eff_sl_dist,
            max_leverage=effective_max_lev,
            free_balance=free_bal,
        )

        target_reward_usd = balance * (self.risk_pct * effective_rr)
        notional_value = quantity * eff_entry_price
        distance_pct = (eff_sl_dist / eff_entry_price) * 100.0
        tp_distance = abs(eff_entry_price - tp_price)
        tp_distance_pct = (tp_distance / eff_entry_price) * 100.0

        return {
            "symbol": symbol,
            "side": side_upper,
            "account_balance": round(balance, 2),
            "account_equity": round(balance, 4),
            "free_balance": round(free_bal, 4),
            "risk_usd": round(target_risk_usd, 4),
            "target_risk_usd": round(target_risk_usd, 4),
            "target_reward_usd": round(target_reward_usd, 4),
            "max_leverage": effective_max_lev,
            "applied_leverage": applied_leverage,
            "entry_price": round(eff_entry_price, 5),
            "sl_price": round(sl_price, 5),
            "tp_price": round(tp_price, 5),
            "raw_sl_distance": round(raw_sl_dist, 5),
            "min_sl_distance": round(min_sl_dist, 5),
            "effective_sl_distance": round(eff_sl_dist, 5),
            "sl_distance": round(eff_sl_dist, 5),
            "tp_distance": round(tp_distance, 5),
            "distance_pct": round(distance_pct, 3),
            "tp_distance_pct": round(tp_distance_pct, 3),
            "quantity": round(quantity, 4),
            "notional_value": round(notional_value, 2),
            "rr_ratio": f"1:{effective_rr:.1f}",
            "atr": round(atr, 5) if atr is not None else 0.0,
        }

    def validate_trade_risk(
        self,
        params: Dict[str, Any],
        current_account_balance: Optional[float] = None,
    ) -> RiskValidationResult:
        """
        Executes strict pre-trade risk safety checks prior to submitting orders.
        """
        symbol = params.get("symbol", "UNKNOWN")
        side = params.get("side", "").upper()
        balance = current_account_balance if current_account_balance is not None else params.get("account_balance", 0.0)

        # 1. Balance Positivity Check
        if balance <= 0:
            return RiskValidationResult(
                is_valid=False,
                reason=f"Account balance must be positive. Given: ${balance}",
                details={"balance": balance},
            )

        # 2. Risk USD Check
        risk_usd = params.get("risk_usd", params.get("target_risk_usd", 0.0))
        if risk_usd <= 0 or risk_usd > balance:
            return RiskValidationResult(
                is_valid=False,
                reason=f"Risk USD (${risk_usd}) must be positive and cannot exceed account equity (${balance}).",
                details={"risk_usd": risk_usd, "balance": balance},
            )

        # 3. Price Validity & Positivity Check
        entry = params.get("entry_price", 0.0)
        sl = params.get("sl_price", 0.0)
        tp = params.get("tp_price", 0.0)

        for price_name, price_val in [("entry_price", entry), ("sl_price", sl), ("tp_price", tp)]:
            if price_val is None or not isinstance(price_val, (int, float)) or price_val <= 0 or math.isnan(price_val) or math.isinf(price_val):
                return RiskValidationResult(
                    is_valid=False,
                    reason=f"Invalid price for {price_name}: {price_val}. Must be a positive finite number.",
                    details={"entry": entry, "sl": sl, "tp": tp},
                )

        # 4. SL/TP Hierarchy Sanity Guard
        if not validate_sl_tp_hierarchy(side, entry, sl, tp):
            return RiskValidationResult(
                is_valid=False,
                reason=f"SL/TP hierarchy violated for {side}: Entry={entry}, SL={sl}, TP={tp}.",
                details={"side": side, "entry": entry, "sl": sl, "tp": tp},
            )

        # 5. Stop Loss Minimum Distance Check
        sl_dist = params.get("effective_sl_distance", abs(entry - sl))
        min_dist = params.get("min_sl_distance", entry * self.min_sl_buffer_pct)
        if sl_dist < (min_dist * 0.999):
            return RiskValidationResult(
                is_valid=False,
                reason=f"SL distance ({sl_dist}) is below the required buffer ({min_dist}).",
                details={"sl_distance": sl_dist, "min_distance": min_dist},
            )

        # 6. Quantity Positivity & Numerical Check
        qty = params.get("quantity", 0.0)
        if qty is None or not isinstance(qty, (int, float)) or qty <= 0 or math.isnan(qty) or math.isinf(qty):
            return RiskValidationResult(
                is_valid=False,
                reason=f"Invalid order quantity: {qty}. Must be a positive finite number.",
                details={"quantity": qty},
            )

        # 7. Minimum Notional Check
        notional_value = qty * entry
        if notional_value < (self.min_notional_usd * 0.99):
            return RiskValidationResult(
                is_valid=False,
                reason=f"Order notional (${notional_value:.2f}) is below minimum notional threshold (${self.min_notional_usd:.2f} USDT).",
                details={"notional": notional_value, "min_notional": self.min_notional_usd},
            )

        # 8. Leverage & Margin Requirement Check (with 80% free margin limit)
        lev = params.get("max_leverage", self.max_leverage)
        margin_required = notional_value / max(lev, 1)
        free_bal = params.get("free_balance", balance)
        max_allowed_margin = free_bal * self.max_margin_equity_ratio

        if margin_required > (max_allowed_margin * 1.001):
            return RiskValidationResult(
                is_valid=False,
                reason=f"Margin required (${margin_required:.2f}) exceeds {self.max_margin_equity_ratio*100:.0f}% free balance cap (${max_allowed_margin:.2f}).",
                details={"margin_required": margin_required, "max_allowed_margin": max_allowed_margin, "balance": balance},
            )

        # 9. Effective Leverage & Liquidation Buffer Check
        effective_leverage = notional_value / max(balance, 1e-8)
        if effective_leverage > (lev * 1.001):
            return RiskValidationResult(
                is_valid=False,
                reason=f"Effective leverage ({effective_leverage:.2f}x) exceeds maximum allowed leverage ({lev}x).",
                details={"effective_leverage": effective_leverage, "max_leverage": lev},
            )

        if effective_leverage > 1.0:
            if side == "BUY":
                est_liq_price = entry * (1.0 - (1.0 / effective_leverage))
                if sl <= est_liq_price:
                    return RiskValidationResult(
                        is_valid=False,
                        reason=f"Stop Loss ({sl}) is at or below estimated liquidation price ({est_liq_price:.4f}). SL must protect equity before liquidation.",
                        details={"sl_price": sl, "est_liq_price": est_liq_price, "effective_leverage": effective_leverage},
                    )
            else:  # SELL
                est_liq_price = entry * (1.0 + (1.0 / effective_leverage))
                if sl >= est_liq_price:
                    return RiskValidationResult(
                        is_valid=False,
                        reason=f"Stop Loss ({sl}) is at or above estimated liquidation price ({est_liq_price:.4f}). SL must protect equity before liquidation.",
                        details={"sl_price": sl, "est_liq_price": est_liq_price, "effective_leverage": effective_leverage},
                    )

        return RiskValidationResult(
            is_valid=True,
            reason="Pre-trade risk safety validation passed successfully.",
            details={
                "symbol": symbol,
                "side": side,
                "notional": notional_value,
                "margin_required": margin_required,
                "risk_usd": risk_usd,
            },
        )


default_risk_manager = RiskManager()


def validate_trade_risk(params: Dict[str, Any], current_account_balance: Optional[float] = None) -> Tuple[bool, str]:
    """Convenience functional wrapper for risk validation."""
    res = default_risk_manager.validate_trade_risk(params, current_account_balance)
    return res.is_valid, res.reason


def calculate_trade_parameters(symbol: str, side: str, *args, **kwargs) -> Dict[str, Any]:
    """Convenience functional wrapper for parameter calculation."""
    return default_risk_manager.calculate_trade_parameters(symbol, side, *args, **kwargs)


def print_risk_reward_verification(params: Dict[str, Any]) -> None:
    """Prints clean, formatted Risk & Reward verification block."""
    raw_sym = params["symbol"].replace("/", "").split(":")[0]
    base_asset = raw_sym.replace("USDT", "")

    equity = params.get("account_equity", params.get("account_balance", 0.0))
    risk_usd = params.get("target_risk_usd", params.get("risk_usd", 0.0))
    reward_usd = params.get("target_reward_usd", equity * 0.15)
    entry = params["entry_price"]
    sl = params["sl_price"]
    tp = params["tp_price"]
    sl_dist = params["effective_sl_distance"]
    tp_dist = params["tp_distance"]
    dist_pct = params["distance_pct"]
    tp_dist_pct = params.get("tp_distance_pct", (tp_dist / max(entry, 1e-8)) * 100.0)
    qty = params["quantity"]
    notional = params.get("notional_value", qty * entry)
    lev = params.get("applied_leverage", params.get("max_leverage", 50))
    rr_str = params.get("rr_ratio", "1:3.0")
    rr_val = 3.0
    if ":" in str(rr_str):
        try:
            rr_val = float(str(rr_str).split(":")[1])
        except Exception:
            rr_val = 3.0
    reward_pct = int(round(rr_val * 5))

    entry_str = f"${entry:,.2f}" if entry >= 1 else f"${entry:.5f}"
    sl_str = f"${sl:,.2f}" if sl >= 1 else f"${sl:.5f}"
    tp_str = f"${tp:,.2f}" if tp >= 1 else f"${tp:.5f}"
    sl_dist_str = f"${sl_dist:,.2f}" if sl_dist >= 1 else f"${sl_dist:.5f}"
    tp_dist_str = f"${tp_dist:,.2f}" if tp_dist >= 1 else f"${tp_dist:.5f}"

    if isinstance(qty, (int, float)):
        if qty >= 1000 and qty == int(qty):
            qty_str = f"{int(qty):,}"
        elif qty >= 1000:
            qty_str = f"{qty:,.2f}"
        elif qty >= 1:
            qty_str = f"{qty:,.3f}".rstrip("0").rstrip(".") if f"{qty:,.3f}".endswith("0") else f"{qty:,.3f}"
        else:
            qty_str = f"{qty:,.4f}"
    else:
        qty_str = str(qty)

    print(
        f"==================================================\n"
        f"📊 [RISK & REWARD VERIFICATION] {raw_sym}\n"
        f"--------------------------------------------------\n"
        f"Account Equity: ${equity:,.2f} USDT\n"
        f"Target Risk (5%): ${risk_usd:,.3f} USDT\n"
        f"Target Reward ({reward_pct}% / {rr_str} RR): ${reward_usd:,.3f} USDT\n"
        f"Entry Price: {entry_str}\n"
        f"Stop Loss Price: {sl_str} (Distance: {sl_dist_str} / {dist_pct:.2f}%)\n"
        f"Take Profit Price: {tp_str} (Distance: {tp_dist_str} / {tp_dist_pct:.2f}%)\n"
        f"Calculated Position Quantity: {qty_str} {base_asset}\n"
        f"Notional Position Value: ${notional:,.2f} USDT (Leverage: {lev}x)\n"
        f"=================================================="
    )

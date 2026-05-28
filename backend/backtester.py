"""
backtester.py
-------------
Risk-aware backtesting engine.

Strategy logic:
  signal > threshold  →  LONG  (buy)
  signal < -threshold →  SHORT (or neutral if long-only)
  else                →  HOLD

Computes:
  • Cumulative returns
  • Sharpe Ratio (annualised)
  • Maximum Drawdown
  • Volatility
  • Win Rate
  • Sortino Ratio
  • Calmar Ratio
"""

import numpy as np
from typing import List, Literal


# ══════════════════════════════════════════════════════
#   Baseline models
# ══════════════════════════════════════════════════════
def naive_forecast(returns: np.ndarray) -> np.ndarray:
    """Yesterday's return = today's prediction."""
    return np.roll(returns, 1)


def moving_average_forecast(returns: np.ndarray, window: int = 5) -> np.ndarray:
    """Rolling mean of past `window` returns."""
    preds = np.full_like(returns, np.nan)
    for i in range(window, len(returns)):
        preds[i] = returns[i - window: i].mean()
    return preds


def arima_like_forecast(returns: np.ndarray) -> np.ndarray:
    """
    AR(2) approximation (very lightweight, no statsmodels dependency).
    y_t ≈ φ1*y_{t-1} + φ2*y_{t-2}
    Coefficients estimated with OLS on the whole series.
    """
    y   = returns[2:]
    X   = np.column_stack([returns[1:-1], returns[:-2]])
    phi = np.linalg.lstsq(X, y, rcond=None)[0]

    preds = np.full_like(returns, np.nan)
    for i in range(2, len(returns)):
        preds[i] = phi[0] * returns[i-1] + phi[1] * returns[i-2]
    return preds


# ══════════════════════════════════════════════════════
#   Core Backtester
# ══════════════════════════════════════════════════════
class Backtester:
    def __init__(
        self,
        initial_capital: float = 100_000.0,
        tx_cost_pct:     float = 0.001,        # 0.1 %
        strategy:  Literal["long_short", "long_only", "threshold"] = "long_short",
        threshold: float = 0.0,
    ):
        self.capital     = initial_capital
        self.tx_cost     = tx_cost_pct
        self.strategy    = strategy
        self.threshold   = threshold

    # ── generate position signals ──────────────────────
    def _signals(self, predictions: np.ndarray) -> np.ndarray:
        """Returns array of +1 (long), -1 (short), 0 (hold)."""
        sigs = np.zeros(len(predictions))
        if self.strategy == "long_only":
            sigs[predictions > self.threshold] = 1
        elif self.strategy == "long_short":
            sigs[predictions >  self.threshold] =  1
            sigs[predictions < -self.threshold] = -1
        else:  # threshold
            sigs[predictions >  self.threshold] =  1
            sigs[predictions < -self.threshold] = -1
        return sigs

    # ── run backtest ───────────────────────────────────
    def run(self, actual_returns: np.ndarray,
                  predictions:   np.ndarray,
                  dates:         list = None) -> dict:

        n       = len(actual_returns)
        sigs    = self._signals(predictions)

        # Strategy returns (signal × actual, minus tx cost on trades)
        position_changes = np.diff(sigs, prepend=0)
        costs   = np.abs(position_changes) * self.tx_cost
        strat_r = sigs * actual_returns - costs

        # Portfolio value
        port_values = [self.capital]
        for r in strat_r:
            port_values.append(port_values[-1] * (1 + r))
        port_values = np.array(port_values[1:])   # align length

        bnh_values = [self.capital]
        for r in actual_returns:
            bnh_values.append(bnh_values[-1] * (1 + r))
        bnh_values = np.array(bnh_values[1:])

        # Metrics
        total_return   = float((port_values[-1] / self.capital - 1) * 100)
        ann_return     = float(np.mean(strat_r) * 252 * 100)
        ann_vol        = float(np.std(strat_r)  * np.sqrt(252) * 100)
        sharpe         = float(ann_return / (ann_vol + 1e-9))

        # Sortino (downside deviation)
        neg_r          = strat_r[strat_r < 0]
        down_std       = float(np.std(neg_r) * np.sqrt(252) * 100) if len(neg_r) else 1e-9
        sortino        = float(ann_return / (down_std + 1e-9))

        # Max Drawdown
        peak = np.maximum.accumulate(port_values)
        dd   = (port_values - peak) / peak
        max_dd = float(dd.min() * 100)

        # Calmar
        calmar = float(ann_return / (abs(max_dd) + 1e-9))

        # Win Rate
        trade_mask = sigs != 0
        wins       = (strat_r[trade_mask] > 0).sum()
        total_tr   = trade_mask.sum()
        win_rate   = float(wins / total_tr * 100) if total_tr else 0.0

        # Trade log (last 20)
        trade_idx  = np.where(np.diff(sigs, prepend=0) != 0)[0]
        trade_log  = []
        for ti in trade_idx[-20:]:
            if ti < n:
                trade_log.append({
                    "date":      dates[ti] if dates else str(ti),
                    "signal":    "BUY"  if sigs[ti] > 0 else ("SELL" if sigs[ti] < 0 else "HOLD"),
                    "return_pct": round(float(strat_r[ti] * 100), 3),
                    "port_val":   round(float(port_values[ti]), 2),
                })

        return {
            "total_return":  round(total_return,  2),
            "ann_return":    round(ann_return,     2),
            "ann_vol":       round(ann_vol,        2),
            "sharpe":        round(sharpe,         3),
            "sortino":       round(sortino,        3),
            "max_drawdown":  round(max_dd,         2),
            "calmar":        round(calmar,          3),
            "win_rate":      round(win_rate,       2),
            "n_trades":      int(total_tr),
            "port_values":   [round(v, 2) for v in port_values.tolist()],
            "bnh_values":    [round(v, 2) for v in bnh_values.tolist()],
            "drawdown_series": [round(d * 100, 4) for d in dd.tolist()],
            "trade_log":     trade_log,
        }


# ══════════════════════════════════════════════════════
#   Compare all models
# ══════════════════════════════════════════════════════
def compare_models(actual_returns: np.ndarray,
                   lstm_preds:     np.ndarray,
                   capital:        float = 100_000,
                   tx_cost:        float = 0.001) -> dict:

    bt = Backtester(capital, tx_cost, "long_short")
    naive  = naive_forecast(actual_returns)
    ma     = moving_average_forecast(actual_returns)
    arima  = arima_like_forecast(actual_returns)

    # Align lengths (baselines have NaN at start)
    valid  = ~np.isnan(naive) & ~np.isnan(ma) & ~np.isnan(arima)
    ar     = actual_returns[valid]
    lp     = lstm_preds[valid] if len(lstm_preds) == len(valid) else lstm_preds[-valid.sum():]

    def quick_metrics(preds, acts):
        r = bt.run(acts, preds)
        return {
            "return":   r["total_return"],
            "sharpe":   r["sharpe"],
            "drawdown": r["max_drawdown"],
            "win_rate": r["win_rate"],
        }

    return {
        "Naive":      quick_metrics(naive[valid],  ar),
        "MovingAvg":  quick_metrics(ma[valid],     ar),
        "ARIMA":      quick_metrics(arima[valid],  ar),
        "LSTM":       quick_metrics(lp[:len(ar)],  ar),
    }

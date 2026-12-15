"""Quote cleaning and implied volatilities.

Deribit premiums are in BTC; the undiscounted USD price is price_btc * F,
so Black-76 on the forward F applies directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .black import implied_vols

TICK = 1e-4  # Deribit minimum premium tick in BTC


def clean_quotes(opt: pd.DataFrame, fwd: pd.Series, min_T_days: float = 2.0,
                 max_rel_spread: float = 0.5, min_bid_ticks: int = 1,
                 max_abs_logm: float = 1.5) -> pd.DataFrame:
    """Out-of-the-money mids with sane markets; adds k=ln(K/F), USD prices and IVs.

    Filters: T >= min_T_days, bid >= min_bid_ticks ticks, (ask-bid)/mid <= max_rel_spread,
    OTM only (puts K<F, calls K>=F), |ln(K/F)| <= max_abs_logm.
    """
    q = opt.join(fwd.rename("F"), on="expiry").copy()
    q = q[q["T"] >= min_T_days / 365.0]
    q = q[(q.bid_price >= min_bid_ticks * TICK) & (q.ask_price > q.bid_price)]
    q["mid_btc"] = 0.5 * (q.bid_price + q.ask_price)
    q = q[(q.ask_price - q.bid_price) / q.mid_btc <= max_rel_spread]
    q = q[np.where(q.is_call, q.strike >= q.F, q.strike < q.F)]
    q["k"] = np.log(q.strike / q.F)
    q = q[q.k.abs() <= max_abs_logm]
    for side in ("mid", "bid", "ask"):
        col = "mid_btc" if side == "mid" else f"{side}_price"
        q[f"{side}_usd"] = q[col] * q.F
        q[f"iv_{side}"] = implied_vols(q[f"{side}_usd"].values, q.F.values, q.strike.values,
                                       q["T"].values, q.is_call.values)
    q = q.dropna(subset=["iv_mid"])
    q["w"] = q.iv_mid ** 2 * q["T"]          # total implied variance
    cols = ["instrument_name", "expiry", "T", "strike", "is_call", "F", "k", "bid_price", "ask_price",
            "mid_btc", "mid_usd", "iv_bid", "iv_mid", "iv_ask", "w", "mark_iv", "open_interest"]
    return q[cols].sort_values(["expiry", "strike"]).reset_index(drop=True)

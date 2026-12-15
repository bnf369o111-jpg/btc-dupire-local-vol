"""Forward prices per expiry from put-call parity on Deribit's inverse options."""
from __future__ import annotations

import numpy as np
import pandas as pd


def parity_forwards(opt: pd.DataFrame, n_strikes: int = 6) -> pd.DataFrame:
    """Forward per expiry from put-call parity.

    Deribit premiums are in BTC. With negligible discounting,
        C_btc - P_btc = (F - K) / F   =>   F = K / (1 - (C_btc - P_btc)).
    Uses mid prices at the n strikes nearest Deribit's underlying and takes the median.
    """
    rows = []
    for exp, g in opt.groupby("expiry"):
        q = g[(g.bid_price > 0) & (g.ask_price > 0)].copy()
        q["mid"] = 0.5 * (q.bid_price + q.ask_price)
        piv = q.pivot_table(index="strike", columns="is_call", values="mid").dropna()
        if piv.shape[1] < 2 or piv.empty:
            continue
        F0 = g.underlying_price.median()
        piv = piv.iloc[np.argsort(np.abs(piv.index - F0))[:n_strikes]]
        F = piv.index / (1 - (piv[True] - piv[False]))
        rows.append(dict(expiry=exp, T=g["T"].iloc[0], F=float(np.median(F)),
                         F_spread=float(F.max() - F.min()), n=len(piv)))
    return pd.DataFrame(rows).set_index("expiry")

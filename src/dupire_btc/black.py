"""Black-76 pricing and implied volatility on the forward (undiscounted)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def black_price(F, K, T, sigma, is_call=True):
    """Undiscounted Black-76 price E[(F_T - K)^+] (call) or E[(K - F_T)^+] (put)."""
    F, K, T, sigma = map(np.asarray, (F, K, T, sigma))
    sd = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / sd + 0.5 * sd
    d2 = d1 - sd
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    put = call - (F - K)
    return np.where(is_call, call, put)


def black_vega(F, K, T, sigma):
    sd = sigma * np.sqrt(T)
    d1 = np.log(F / K) / sd + 0.5 * sd
    return F * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, F, K, T, is_call=True, lo=1e-4, hi=10.0):
    """Invert Black-76 for one option; NaN if the price is outside no-arbitrage bounds."""
    intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
    upper = F if is_call else K
    if not (intrinsic < price < upper):
        return np.nan
    f = lambda s: float(black_price(F, K, T, s, is_call)) - price
    try:
        return brentq(f, lo, hi, xtol=1e-10)
    except ValueError:
        return np.nan


def implied_vols(prices, F, K, T, is_call):
    """Vectorised wrapper over implied_vol."""
    b = np.broadcast_arrays(prices, F, K, T, is_call)
    return np.array([implied_vol(*args) for args in zip(*(x.ravel() for x in b))]).reshape(b[0].shape)

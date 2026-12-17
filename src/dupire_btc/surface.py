"""Arbitrage-free implied total-variance surface w(k, T), k = ln(K/F(T)).

1. Fit SVI slices from short to long maturity. If a slice dips below the previous one,
   refit it with a penalty on the crossing, so  w(k, T_i) >= w(k, T_{i-1})  (no calendar arbitrage).
2. Between expiries, interpolate w in T at fixed k with a monotone cubic (PCHIP)
   through (0, 0) and the slices. PCHIP keeps monotone data monotone, so
   dw/dT >= 0 holds everywhere, and dw/dT is continuous (needed by Dupire).
3. The forward curve F(T) is PCHIP in ln F through (0, ln S0) and the expiry forwards.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .svi import K_GRID, SVI, fit_svi


def fit_slices(quotes: pd.DataFrame, min_spread: float = 0.005) -> pd.DataFrame:
    """One SVI per expiry, fitted short to long with the calendar floor."""
    rows, floor = [], None
    for exp, g in quotes.groupby("expiry"):
        T = g["T"].iloc[0]
        wt = 1.0 / (g.iv_ask - g.iv_bid).clip(lower=min_spread) ** 2
        sv = fit_svi(g.k.values, g.w.values, T, weights=wt.values)
        if floor is not None and np.min(sv.w(K_GRID) - floor) < 0:      # refit only if it crosses
            sv = fit_svi(g.k.values, g.w.values, T, weights=wt.values, w_floor=floor)
        floor = sv.w(K_GRID)
        rows.append(dict(expiry=exp, T=T, F=g.F.iloc[0], svi=sv))
    return pd.DataFrame(rows).set_index("expiry")


def calendar_gaps(slices: pd.DataFrame, k=K_GRID) -> pd.Series:
    """min_k [w(k,T_i) - w(k,T_{i-1})] for each consecutive pair; must be >= 0."""
    W = np.array([s.w(k) for s in slices.svi])
    return pd.Series(np.r_[np.nan, (W[1:] - W[:-1]).min(axis=1)], index=slices.index)


class Surface:
    def __init__(self, slices: pd.DataFrame, S0: float):
        self.T = np.r_[0.0, slices["T"].values]
        self.slices = list(slices.svi)
        self.T_max = self.T[-1]
        self._lnF = PchipInterpolator(self.T, np.log(np.r_[S0, slices.F.values]))
        self.S0 = S0

    def F(self, T):
        return np.exp(self._lnF(T))

    def mu(self, T):
        """Carry d ln F / dT; plays the role of r - q."""
        return self._lnF(T, 1)

    def _interp(self, k):
        k = np.atleast_1d(np.asarray(k, float))
        W = np.vstack([np.zeros_like(k)] + [s.w(k) for s in self.slices])   # (nT, nk)
        return PchipInterpolator(self.T, W, axis=0)

    def w(self, k, T):
        """Total variance on the grid k x T (returns array of shape (len(T), len(k)))."""
        return self._interp(k)(np.atleast_1d(T))

    def dw_dT(self, k, T):
        return self._interp(k)(np.atleast_1d(T), 1)

    def iv(self, k, T):
        T = np.atleast_1d(T)
        return np.sqrt(self.w(k, T) / T[:, None])

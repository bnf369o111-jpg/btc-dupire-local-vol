"""Dupire local volatility from the implied-variance surface, in two equivalent forms.

Price form (Dupire 1994), undiscounted prices C(K,T) = E[(S_T - K)^+]:
    sigma_loc^2(K,T) = [dC/dT + (r-q) K dC/dK + q C] / [0.5 K^2 d2C/dK2]
For BTC we take discounting r = 0 and carry from the forward curve, r - q = mu(T) = d ln F/dT,
so q = -mu(T):
    sigma_loc^2 = [C_T + mu (K C_K - C)] / [0.5 K^2 C_KK]

Total-variance form (Gatheral), w(k,T) = sigma_imp^2 T at k = ln(K/F(T)):
    sigma_loc^2 = w_T / [1 - (k/w) w_k + 1/4 (-1/4 - 1/w + k^2/w^2) w_k^2 + 1/2 w_kk]
Same quantity, but needs no differentiation of prices, so it is far better conditioned in the wings.
"""
from __future__ import annotations

import numpy as np

from .black import black_price
from .surface import Surface


def local_var_w(S: Surface, k, T, h=1e-3):
    """sigma_loc^2 on the grid (T x k) from the total-variance form."""
    k = np.asarray(k, float)
    w = S.w(k, T)
    wp, wm = S.w(k + h, T), S.w(k - h, T)
    wk = (wp - wm) / (2 * h)
    wkk = (wp - 2 * w + wm) / h**2
    wT = S.dw_dT(k, T)
    denom = 1 - k / w * wk + 0.25 * (-0.25 - 1 / w + k**2 / w**2) * wk**2 + 0.5 * wkk
    return wT / denom


def call_price(S: Surface, K, T):
    """Undiscounted call C(K,T) for strike array K at a single maturity T."""
    F = S.F(T)
    k = np.log(np.asarray(K, float) / F)
    w = S.w(k, [T])[0]
    return black_price(F, K, 1.0, np.sqrt(w), True)   # sigma*sqrt(T) = sqrt(w)


def local_var_price(S: Surface, k, T, hK=1e-3, hT=1e-4):
    """sigma_loc^2 on the grid (T x k) from Dupire's price form, by finite differences.
    Strikes are K = F(T) e^k; K-bumps are relative (K(1 +- hK)); T-bumps are at fixed K."""
    k = np.asarray(k, float)
    out = np.empty((len(T), len(k)))
    for i, t in enumerate(np.atleast_1d(T)):
        K = S.F(t) * np.exp(k)
        dK = hK * K
        C = call_price(S, K, t)
        Cp, Cm = call_price(S, K + dK, t), call_price(S, K - dK, t)
        C_K = (Cp - Cm) / (2 * dK)
        C_KK = (Cp - 2 * C + Cm) / dK**2
        C_T = (call_price(S, K, t + hT) - call_price(S, K, t - hT)) / (2 * hT)
        mu = S.mu(t)
        out[i] = (C_T + mu * (K * C_K - C)) / (0.5 * K**2 * C_KK)
    return out

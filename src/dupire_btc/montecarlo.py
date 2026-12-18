"""Monte Carlo under the Dupire local-vol model, for repricing vanillas.

Spot dynamics (r = 0, carry mu(t) = d ln F/dt):
    dS_t = mu(t) S_t dt + sigma_loc(S_t, t) S_t dW_t
With X_t = ln(S_t / F(t)) the drift cancels and the forward moneyness is the state:
    dX_t = -1/2 sigma^2 dt + sigma dW_t,   sigma = sigma_loc(k = X_t, T = t)
so S_T = F(T) exp(X_T). Log-Euler steps, antithetic normals, and a martingale
correction that rescales exp(X_T) to have sample mean 1 (E[S_T] = F(T)).
"""
from __future__ import annotations

import numpy as np

from .dupire import local_var_w
from .surface import Surface


def time_grid(expiries, dt=(1 / 24 / 365, 0.25 / 365, 1.0 / 365), switch=(7 / 365, 30 / 365)):
    """Hourly steps for the first week, 6-hourly to day 30, daily after; every expiry is on the grid."""
    T_max = max(expiries)
    edges = [0.0, *switch, T_max]
    g = np.concatenate([np.arange(a, min(b, T_max), h) for a, b, h in zip(edges[:-1], edges[1:], dt) if a < T_max])
    return np.unique(np.r_[g, expiries, T_max])


def simulate_X(S: Surface, expiries, n_paths=200_000, seed=0, k_grid=np.linspace(-3, 3, 601),
               vol_bounds=(0.05, 5.0)):
    """Return {T: X_T samples} for each expiry T."""
    rng = np.random.default_rng(seed)
    t = time_grid(np.asarray(expiries))
    want = {float(T) for T in expiries}
    X = np.zeros(n_paths)
    out = {}
    half = n_paths // 2
    for t0, t1 in zip(t[:-1], t[1:]):
        dt = t1 - t0
        lv = local_var_w(S, k_grid, [0.5 * (t0 + t1)])[0]
        sig = np.clip(np.sqrt(np.maximum(lv, 0)), *vol_bounds)
        s = np.interp(X, k_grid, sig)
        z = rng.standard_normal(half)
        z = np.r_[z, -z]
        X += -0.5 * s * s * dt + s * np.sqrt(dt) * z
        if min(abs(t1 - T) for T in want) < 1e-12:
            out[float(t1)] = X - np.log(np.mean(np.exp(X)))   # martingale correction
    return out


def price_vanillas(F, X_T, K, is_call):
    """Undiscounted vanilla prices and standard errors from samples X_T."""
    ST = F * np.exp(X_T)[:, None]
    K = np.asarray(K, float)[None, :]
    pay = np.where(np.asarray(is_call)[None, :], np.maximum(ST - K, 0), np.maximum(K - ST, 0))
    return pay.mean(0), pay.std(0) / np.sqrt(len(X_T))

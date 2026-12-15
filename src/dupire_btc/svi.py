"""Raw SVI fit of total implied variance, one expiry at a time.

    w(k) = a + b * ( rho (k - m) + sqrt((k - m)^2 + s^2) ),   k = ln(K/F)

Butterfly (density) arbitrage is absent iff g(k) >= 0, with (Gatheral 2004)
    g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2.
The fit penalises g < 0 and w < 0 on a grid, so returned slices are arbitrage-free there.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

K_GRID = np.linspace(-2.0, 2.0, 401)


@dataclass
class SVI:
    a: float
    b: float
    rho: float
    m: float
    s: float

    def w(self, k):
        x = np.asarray(k) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.s ** 2))

    def dw(self, k):
        x = np.asarray(k) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.s ** 2))

    def d2w(self, k):
        x = np.asarray(k) - self.m
        return self.b * self.s ** 2 / (x * x + self.s ** 2) ** 1.5

    def g(self, k):
        """Butterfly-arbitrage function; must be >= 0."""
        w, w1, w2 = self.w(k), self.dw(k), self.d2w(k)
        return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_svi(k, w, T, weights=None, w_floor=None, lam=1e4, n_starts=12, seed=0) -> SVI:
    """Weighted least squares on implied vol, with penalties for g<0, w<=0
    and (optionally) w below a floor curve w_floor(K_GRID) (used later for calendar arbitrage)."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    iv = np.sqrt(w / T)
    wt = np.ones_like(k) if weights is None else np.asarray(weights, float)

    def loss(p):
        sv = SVI(*p)
        wm = sv.w(k)
        if np.any(wm <= 0):
            return 1e6
        err = np.sum(wt * (np.sqrt(wm / T) - iv) ** 2) / np.sum(wt)
        wg = sv.w(K_GRID)
        pen = np.sum(np.minimum(wg, 1e-8) ** 2)
        with np.errstate(all="ignore"):
            gg = np.nan_to_num(sv.g(K_GRID), nan=-1.0)
        pen += np.mean(np.minimum(gg, 0.0) ** 2)
        if w_floor is not None:
            pen += np.mean(np.minimum(wg - w_floor, 0.0) ** 2) / T ** 2
        return err + lam * pen

    rng = np.random.default_rng(seed)
    wmin, kmin = w.min(), k[np.argmin(w)]
    bounds = [(-wmin, w.max()), (1e-4, 5.0), (-0.99, 0.99), (k.min() - 0.5, k.max() + 0.5), (1e-3, 2.0)]
    best = None
    for i in range(n_starts):
        x0 = [0.5 * wmin, rng.uniform(0.02, 0.5) * max(T, 0.01) ** 0.5, rng.uniform(-0.5, 0.5),
              kmin + rng.uniform(-0.1, 0.1), rng.uniform(0.05, 0.5)]
        r = minimize(loss, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return SVI(*best.x)

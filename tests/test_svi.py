import numpy as np
from dupire_btc.svi import SVI, fit_svi


def test_recovers_known_slice():
    true = SVI(a=0.02, b=0.15, rho=-0.3, m=0.05, s=0.2)
    k = np.linspace(-0.8, 0.8, 40)
    fit = fit_svi(k, true.w(k), T=0.25)
    assert np.max(np.abs(np.sqrt(fit.w(k) / 0.25) - np.sqrt(true.w(k) / 0.25))) < 1e-3


def test_derivatives_match_finite_differences():
    sv = SVI(0.02, 0.15, -0.3, 0.05, 0.2)
    k, h = np.linspace(-1, 1, 11), 1e-4
    assert np.allclose(sv.dw(k), (sv.w(k + h) - sv.w(k - h)) / (2 * h), atol=1e-6)
    assert np.allclose(sv.d2w(k), (sv.w(k + h) - 2 * sv.w(k) + sv.w(k - h)) / h**2, atol=1e-4)

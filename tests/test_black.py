import numpy as np
from dupire_btc.black import black_price, implied_vol


def test_put_call_parity():
    F, K, T, s = 50_000.0, 45_000.0, 0.5, 0.6
    c = black_price(F, K, T, s, True)
    p = black_price(F, K, T, s, False)
    assert np.isclose(c - p, F - K)


def test_implied_vol_roundtrip():
    F, T = 50_000.0, 0.25
    for K in (30_000.0, 50_000.0, 80_000.0):
        for s in (0.3, 0.6, 1.2):
            for call in (True, False):
                px = float(black_price(F, K, T, s, call))
                assert abs(implied_vol(px, F, K, T, call) - s) < 1e-7


def test_implied_vol_rejects_arbitrage():
    # call worth less than intrinsic (100-90=10) has no implied vol
    assert np.isnan(implied_vol(5.0, 100.0, 90.0, 1.0, True))

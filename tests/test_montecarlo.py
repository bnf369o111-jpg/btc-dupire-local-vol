import numpy as np
import pandas as pd
from dupire_btc.black import black_price
from dupire_btc.montecarlo import price_vanillas, simulate_X
from dupire_btc.surface import Surface
from dupire_btc.svi import SVI


def test_flat_vol_reprices_black():
    sig, Ts = 0.6, [0.1, 0.5]
    sl = pd.DataFrame({"T": Ts, "F": [100.2, 101.0],
                       "svi": [SVI(sig**2 * t, 1e-12, 0.0, 0.0, 0.1) for t in Ts]})
    S = Surface(sl, S0=100.0)
    X = simulate_X(S, Ts, n_paths=100_000, seed=1)
    K = np.array([80.0, 100.0, 120.0])
    px, se = price_vanillas(101.0, X[0.5], K, [False, True, True])
    bs = black_price(101.0, K, 0.5, sig, np.array([False, True, True]))
    assert np.all(np.abs(px - bs) < 4 * se + 0.05)

import numpy as np
import pandas as pd
from dupire_btc.dupire import local_var_price, local_var_w
from dupire_btc.surface import Surface
from dupire_btc.svi import SVI


def _flat(sig=0.6):
    # flat smile, w = sig^2 T  ->  local vol must equal sig everywhere
    Ts = [0.1, 0.5, 1.0]
    sl = pd.DataFrame({"T": Ts, "F": [100.2, 101.0, 102.0],
                       "svi": [SVI(sig**2 * t, 0.0 + 1e-12, 0.0, 0.0, 0.1) for t in Ts]})
    return Surface(sl, S0=100.0)


def test_flat_smile_gives_constant_local_vol():
    S = _flat(); k = np.linspace(-0.5, 0.5, 11); T = np.array([0.2, 0.7])
    assert np.allclose(np.sqrt(local_var_w(S, k, T)), 0.6, atol=1e-6)
    assert np.allclose(np.sqrt(local_var_price(S, k, T)), 0.6, atol=2e-3)


def test_forms_agree_on_skewed_surface():
    Ts = [0.1, 0.5, 1.0]
    sl = pd.DataFrame({"T": Ts, "F": [100.2, 101.0, 102.0],
                       "svi": [SVI(0.3 * t, 0.12 * t**0.5, -0.3, 0.05, 0.25) for t in Ts]})
    S = Surface(sl, S0=100.0); k = np.linspace(-0.4, 0.4, 9); T = np.array([0.3, 0.8])
    a, b = np.sqrt(local_var_w(S, k, T)), np.sqrt(local_var_price(S, k, T))
    assert np.max(np.abs(a - b)) < 5e-3

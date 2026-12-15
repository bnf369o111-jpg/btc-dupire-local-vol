import numpy as np
import pandas as pd
from dupire_btc.surface import Surface
from dupire_btc.svi import SVI


def _toy():
    sl = pd.DataFrame({"T": [0.1, 0.5, 1.0], "F": [100.5, 102.0, 104.0],
                       "svi": [SVI(0.002, 0.05, -0.2, 0.0, 0.1), SVI(0.01, 0.1, -0.2, 0.0, 0.2),
                               SVI(0.02, 0.15, -0.2, 0.0, 0.3)]})
    return Surface(sl, S0=100.0)


def test_reproduces_slices_and_is_monotone_in_T():
    s = _toy(); k = np.linspace(-1, 1, 21)
    assert np.allclose(s.w(k, [0.5])[0], s.slices[1].w(k))
    T = np.linspace(0.01, 1.0, 100)
    assert (np.diff(s.w(k, T), axis=0) >= -1e-12).all()
    assert (s.dw_dT(k, T) >= -1e-12).all()


def test_forward_curve():
    s = _toy()
    assert np.isclose(s.F(0.0), 100.0) and np.isclose(s.F(1.0), 104.0)

# Dupire local volatility on Bitcoin options

Calibrating Bruno Dupire's local volatility model ("Pricing with a Smile", *Risk*, 1994) to live
Deribit BTC option quotes, end to end: raw order-book data, an arbitrage-checked implied
volatility surface, the local volatility surface, and a Monte Carlo check that the model
reprices the market.

$$
\sigma_{\text{loc}}^2(K,T)=\frac{\partial_T C+(r-q)K\,\partial_K C+qC}{\tfrac12K^2\,\partial_{KK}C}
$$

## Roadmap

| Stage | Content | Status |
|---|---|---|
| 1 | Data: Deribit snapshot, quote cleaning, forwards, implied vols | Completed |
| 2 | SVI slices, butterfly and calendar arbitrage checks, surface in T | Completed |
| 3 | Dupire local vol: total-variance form vs price form | Completed |
| 4 | Validation: Monte Carlo repricing of vanillas | Completed |
| 5 | Results write-up, tests, CI | Completed |

## Quick start

```bash
pip install -e ".[dev]"
pytest
jupyter lab notebooks/
```

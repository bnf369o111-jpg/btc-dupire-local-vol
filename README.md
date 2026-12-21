# Dupire local volatility on Bitcoin options

Calibrating Bruno Dupire's local volatility model ("Pricing with a Smile", *Risk*, 1994) to live
Deribit BTC option quotes, end to end: raw order-book data, an arbitrage-free implied
volatility surface, the local volatility surface, and a Monte Carlo check that the model
reprices the market.

$$
\sigma_{\text{loc}}^2(K,T)=\frac{\dfrac{\partial C}{\partial T}+(r-q)K\dfrac{\partial C}{\partial K}+qC}{\dfrac12K^2\dfrac{\partial^2 C}{\partial K^2}}
$$

**Notebook:** [`notebooks/dupire_btc_local_vol.ipynb`](notebooks/dupire_btc_local_vol.ipynb), executed, with the maths for every step.

## Results (Deribit snapshot, 14 Dec 2026 19:53 UTC, BTC index 46,723 USD)

| | |
|---|---|
| Universe | 1,002 options over 11 expiries; 388 quotes kept after cleaning |
| Forwards | put–call parity matches dated futures within about 2 bp |
| Implied vols | mid IV vs Deribit `mark_iv`: median difference 0.02 vol points |
| SVI fit | RMSE 0.3–1.4 vol points per expiry; $\min_k g(k)>0$ on every slice (no butterfly arbitrage) |
| Calendar | slices nested, $\min\,\partial_T w = 0.067 > 0$ on the grid (no calendar arbitrage) |
| Dupire | price form and total-variance form agree within 0.013 vol points on $\lvert k\rvert\le1$ |
| Skew | local skew ≈ 1.6–1.9 × implied skew at the money |
| Monte Carlo | $10^6$ paths reprice all 388 quotes: RMSE 0.39 vol points vs the surface, 0.94 vs market mid; 82% inside bid–ask |

### SVI fit per expiry
![SVI fits](figures/svi_fits.png)

### Arbitrage-free implied surface
![Implied surface](figures/implied_surface.png)

### Local vs implied volatility
Price form (circles) and total-variance form (line) give the same local vol.
![Local vs implied](figures/local_vs_implied.png)
![Local vol surface](figures/local_vol_surface.png)

### Validation: Monte Carlo repricing under local vol
![MC repricing](figures/mc_repricing.png)

## Method

1. **Data** (`data.py`): snapshot of Deribit's public `get_book_summary_by_currency` (options and futures), saved under `data/snapshots/`.
2. **Forwards** (`forwards.py`): Deribit options are inverse (quoted in BTC), so parity reads $C_{\text{BTC}}-P_{\text{BTC}}=1-K/F$, giving $F=K/\big(1-(C_{\text{BTC}}-P_{\text{BTC}})\big)$.
3. **Implied vols** (`cleaning.py`, `black.py`): USD price $c=\text{price}_{\text{BTC}}\times F$; Black‑76 on the forward; OTM quotes with sane spreads.
4. **SVI** (`svi.py`): $w(k)=a+b\big(\rho(k-m)+\sqrt{(k-m)^2+s^2}\big)$, fitted with a penalty on $g(k)<0$.
5. **Surface** (`surface.py`): slices fitted short to long without crossings; PCHIP in $T$ at fixed $k$ keeps $\partial_Tw\ge0$ and continuous.
6. **Dupire** (`dupire.py`): with $r=0$ and carry $\mu(T)=\partial_T\ln F$ ($q=-\mu$), the price form
   $\sigma_{\text{loc}}^2=\dfrac{C_T+\mu\,(KC_K-C)}{\tfrac12K^2C_{KK}}$, and the total-variance form
   $\sigma_{\text{loc}}^2=\dfrac{\partial_Tw}{1-\frac kw\partial_kw+\frac14\left(-\frac14-\frac1w+\frac{k^2}{w^2}\right)(\partial_kw)^2+\frac12\partial_{kk}w}$.
7. **Validation** (`montecarlo.py`): simulate $dX_t=-\tfrac12\sigma_{\text{loc}}^2dt+\sigma_{\text{loc}}dW_t$ with $X_t=\ln(S_t/F(t))$, reprice every quote, compare implied vols.

## Limits

Local vol fits today's smile exactly but implies forward smiles that flatten over time, so it misprices forward-start and cliquet options. The short-dated wings have no quotes and are extrapolation.

## Quick start

```bash
pip install -e ".[dev]"
pytest                      # 10 tests
jupyter lab notebooks/      # set FETCH_LIVE = True to pull a fresh snapshot
```

## Layout

```
src/dupire_btc/   data, forwards, cleaning, black, svi, surface, dupire, montecarlo
notebooks/        dupire_btc_local_vol.ipynb (executed)
data/snapshots/   raw Deribit snapshot used for all results
figures/          charts shown above
tests/            unit tests
```

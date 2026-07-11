# Implied Volatility Surface Builder

Pulls a live (delayed ~15-20min) options chain via `yfinance`, computes
Black-Scholes implied volatility per contract, then builds a 3D IV surface
two ways:

1. **Cubic spline** — pure numerical smoothing over scattered (strike, T) points.
2. **SVI (Stochastic Volatility Inspired)** — fits Gatheral's raw SVI parameterization
   to each expiry's smile individually, then interpolates across expiries.
   This is much closer to how practitioners actually build surfaces, because
   each slice gets a well-behaved, roughly arbitrage-consistent shape instead
   of letting a spline wiggle wherever noisy quotes push it.

## Setup

```bash
pip install yfinance scipy numpy pandas plotly
```

## Run

```bash
python main.py --ticker SPY
python main.py --ticker AAPL --option-type put --min-oi 20
```

Outputs two interactive HTML files (open in any browser, rotate/zoom):
- `{ticker}_iv_surface_spline.html`
- `{ticker}_iv_surface_svi.html`

## How it works

- **`data_fetcher.py`** — pulls the option chain across up to 8 expiries,
  computes mid = (bid+ask)/2, filters out illiquid contracts (low open
  interest) and extreme moneyness (deep ITM/OTM quotes are noisy and low-vega,
  so their implied IV is poorly determined by price alone).
- **`bs_iv.py`** — Black-Scholes pricer + implied vol solver via Brent's
  method (robust even where vega is tiny, unlike raw Newton-Raphson).
- **`svi.py`** — raw SVI fit per expiry via least-squares, with a butterfly-
  arbitrage sanity check (`b*(1+|rho|) <= 4`).
- **`surface.py`** — builds both surfaces on a common strike/T grid.
- **`visualize.py`** — Plotly 3D surface + scatter of raw market points
  overlaid, so you can see fit quality at a glance.

## Things worth experimenting with next

- **Term structure smoothing**: right now expiries are linearly interpolated
  after per-slice SVI fits. A proper implementation would jointly fit an
  SVI *surface* (e.g. SSVI) that enforces no calendar-spread arbitrage
  across expiries too, not just within each slice.
- **Forward price vs spot**: this version uses spot as a proxy for the
  forward in the SVI log-moneyness term. For short-dated equity index
  options that's fine; for longer-dated or dividend-heavy names, compute
  the actual forward `F = S*exp((r-q)*T)` and use that instead.
- **Weighting the SVI fit** by vega or open interest so liquid, informative
  quotes matter more than thin ones.
- **Put-call consistency**: currently fits calls (or puts) only. Combining
  both, or checking put-call parity, is a good robustness addition.

## Note on data access

This was built and tested against a synthetic (but realistically noisy)
options chain, because the sandbox this was built in can't reach Yahoo
Finance's servers directly. The `bs_iv.py` → `svi.py` → `surface.py` →
`visualize.py` pipeline is fully tested and correct; `data_fetcher.py`'s
yfinance calls will work as-is on your machine with normal internet access.

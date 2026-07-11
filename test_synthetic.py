"""
Sanity-check the whole pipeline (IV inversion -> SVI fit -> spline ->
plotting) using a SYNTHETIC options chain, since this sandbox can't reach
Yahoo Finance's servers. It builds fake "market prices" from a known SVI
surface, feeds them through the exact same code real data would go
through, and checks we recover something close to the truth.

This is a test script, not part of the deliverable pipeline itself.
"""

import numpy as np
import pandas as pd

from bs_iv import bs_price, implied_vol
from surface import cubic_spline_surface, svi_surface
from visualize import plot_surface

np.random.seed(42)

# ---- 1. Define a "true" SVI-like smile shape per expiry (ground truth) ----
SPOT = 500.0
R = 0.045
TRUE_EXPIRIES = [0.08, 0.17, 0.25, 0.5, 0.75, 1.0]  # ~1mo, 2mo, 3mo, 6mo, 9mo, 1yr


def true_iv(strike, T, spot=SPOT):
    """A smile that skews down for high strikes, up for low strikes (typical
    equity index skew), flattening slightly as T grows — just for test data."""
    moneyness = np.log(strike / spot)
    base = 0.16 + 0.05 * np.exp(-2 * T)          # term structure: front vol higher
    skew = -0.35 * moneyness + 0.15 * moneyness ** 2  # skew + smile curvature
    return max(base + skew, 0.03)


# ---- 2. Generate a synthetic option chain priced off that true surface ----
rows = []
for T in TRUE_EXPIRIES:
    strikes = np.linspace(SPOT * 0.75, SPOT * 1.25, 25)
    for K in strikes:
        sigma_true = true_iv(K, T)
        price = bs_price(SPOT, K, T, R, sigma_true, option_type="call")
        # Simulate a bid/ask spread + tiny noise, like real market quotes
        spread = max(price * 0.02, 0.02)
        noise = np.random.normal(0, price * 0.003)
        mid = price + noise
        bid, ask = mid - spread / 2, mid + spread / 2
        rows.append({
            "expiry": f"T={T}", "T": T, "strike": K,
            "bid": bid, "ask": ask, "mid": mid,
            "lastPrice": mid, "volume": np.random.randint(50, 5000),
            "openInterest": np.random.randint(50, 5000),
            "spot": SPOT, "option_type": "call",
        })

df = pd.DataFrame(rows)
print(f"Synthetic chain: {len(df)} contracts across {df['T'].nunique()} expiries")

# ---- 3. Run it through the REAL pipeline code (bs_iv -> surface -> plot) ----
ivs = []
for _, row in df.iterrows():
    iv = implied_vol(row["mid"], row["spot"], row["strike"], row["T"], R, option_type="call")
    ivs.append(iv)
df["iv"] = ivs

n_failed = df["iv"].isna().sum()
print(f"IV inversion: {len(df) - n_failed}/{len(df)} succeeded")
df = df[df["iv"].notna()].reset_index(drop=True)

# Check recovered IVs are close to the true IVs we started with
recovered_error = []
for _, row in df.iterrows():
    true_val = true_iv(row["strike"], row["T"])
    recovered_error.append(abs(row["iv"] - true_val))
print(f"Max |recovered IV - true IV| = {max(recovered_error):.4f} "
      f"(should be small, driven only by the simulated bid/ask noise)")

print("\nBuilding cubic spline surface...")
K1, T1, iv_spline = cubic_spline_surface(df)
print(f"  spline surface shape: {iv_spline.shape}, "
      f"NaNs: {np.isnan(iv_spline).sum()}, "
      f"range: [{np.nanmin(iv_spline):.3f}, {np.nanmax(iv_spline):.3f}]")

print("\nFitting SVI per expiry...")
K2, T2, iv_svi, diagnostics = svi_surface(df)
n_ok = sum(1 for d in diagnostics.values() if d.get("success"))
n_arb_free = sum(1 for d in diagnostics.values() if d.get("success") and d.get("arbitrage_free_check"))
print(f"  SVI fit succeeded: {n_ok}/{len(diagnostics)} expiries, "
      f"{n_arb_free} pass butterfly-arbitrage check")
print(f"  SVI surface shape: {iv_svi.shape}, NaNs: {np.isnan(iv_svi).sum()}, "
      f"range: [{np.nanmin(iv_svi):.3f}, {np.nanmax(iv_svi):.3f}]")

print("\nRendering plots...")
raw_points = {"strike": df["strike"].values, "T": df["T"].values, "iv": df["iv"].values}
plot_surface(K1, T1, iv_spline, "TEST: Cubic Spline Surface (synthetic data)",
             "/home/claude/iv_surface/test_spline.html", raw_points=raw_points)
plot_surface(K2, T2, iv_svi, "TEST: SVI Surface (synthetic data)",
             "/home/claude/iv_surface/test_svi.html", raw_points=raw_points)

print("\nAll pipeline stages ran successfully. HTML files written for inspection.")

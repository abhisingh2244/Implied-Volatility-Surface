"""
End-to-end pipeline: live options chain -> cleaned data -> implied vols
-> cubic-spline surface + SVI surface -> interactive 3D plots.

Usage:
    python main.py --ticker SPY
"""

import argparse
import numpy as np
import pandas as pd

from data_fetcher import fetch_option_chain, clean_chain, get_risk_free_rate
from bs_iv import implied_vol
from surface import cubic_spline_surface, svi_surface
from visualize import plot_surface


def compute_ivs(df, r, q=0.0):
    """Add a computed 'iv' column via Black-Scholes inversion on the mid price."""
    ivs = []
    for _, row in df.iterrows():
        iv = implied_vol(
            market_price=row["mid"],
            S=row["spot"],
            K=row["strike"],
            T=row["T"],
            r=r,
            q=q,
            option_type=row["option_type"],
        )
        ivs.append(iv)
    df = df.copy()
    df["iv"] = ivs
    return df[df["iv"].notna() & (df["iv"] > 0.01) & (df["iv"] < 3.0)].reset_index(drop=True)


def run(ticker_symbol, option_type="call", min_open_interest=10,
        moneyness_bounds=(0.7, 1.3), out_prefix=None):

    out_prefix = out_prefix or ticker_symbol.lower()

    print(f"Fetching risk-free rate...")
    r = get_risk_free_rate()
    print(f"  r = {r:.4%}")

    print(f"Fetching option chain for {ticker_symbol}...")
    raw = fetch_option_chain(ticker_symbol, option_type=option_type)
    print(f"  {len(raw)} raw contracts across {raw['expiry'].nunique()} expiries")

    print("Cleaning (liquidity + moneyness filters)...")
    clean = clean_chain(raw, min_open_interest=min_open_interest,
                         moneyness_bounds=moneyness_bounds)
    print(f"  {len(clean)} contracts after cleaning")

    if len(clean) < 20:
        raise ValueError(
            "Too few liquid contracts after cleaning — try a more liquid "
            "ticker (SPY, QQQ, AAPL) or loosen min_open_interest/moneyness_bounds."
        )

    print("Computing Black-Scholes implied vols...")
    priced = compute_ivs(clean, r=r)
    print(f"  {len(priced)} valid IVs computed")

    print("Building cubic-spline surface...")
    K1, T1, iv_spline = cubic_spline_surface(priced)

    print("Fitting SVI per expiry and building SVI surface...")
    K2, T2, iv_svi, diagnostics = svi_surface(priced)

    n_ok = sum(1 for d in diagnostics.values() if d.get("success"))
    n_arb_free = sum(
        1 for d in diagnostics.values()
        if d.get("success") and d.get("arbitrage_free_check")
    )
    print(f"  SVI fit succeeded for {n_ok}/{len(diagnostics)} expiries "
          f"({n_arb_free} pass the butterfly-arbitrage check)")

    raw_points = {
        "strike": priced["strike"].values,
        "T": priced["T"].values,
        "iv": priced["iv"].values,
    }

    plot_surface(K1, T1, iv_spline,
                 f"{ticker_symbol} Implied Vol Surface — Cubic Spline",
                 f"/mnt/user-data/outputs/{out_prefix}_iv_surface_spline.html",
                 raw_points=raw_points)

    plot_surface(K2, T2, iv_svi,
                 f"{ticker_symbol} Implied Vol Surface — SVI Fit",
                 f"/mnt/user-data/outputs/{out_prefix}_iv_surface_svi.html",
                 raw_points=raw_points)

    print("Done. Surfaces saved to /mnt/user-data/outputs/")
    return priced, diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--option-type", default="call", choices=["call", "put"])
    parser.add_argument("--min-oi", type=int, default=10)
    args = parser.parse_args()

    run(args.ticker, option_type=args.option_type, min_open_interest=args.min_oi)

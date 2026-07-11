"""
Black-Scholes pricing and implied volatility (IV) inversion.

We use Brent's method (bisection-style, guaranteed to converge if a root
exists in the bracket) rather than raw Newton-Raphson, because option
vega can be tiny for deep ITM/OTM strikes and Newton can blow up there.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def bs_price(S, K, T, r, sigma, q=0.0, option_type="call"):
    """
    Black-Scholes price for a European option.

    S : spot price
    K : strike
    T : time to expiry in years
    r : risk-free rate (annualized, continuously compounded)
    sigma : volatility (annualized)
    q : continuous dividend yield
    option_type : 'call' or 'put'
    """
    if T <= 0 or sigma <= 0:
        # Degenerate case: return intrinsic value
        if option_type == "call":
            return max(S - K, 0.0)
        else:
            return max(K - S, 0.0)

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

    return price


def implied_vol(
    market_price, S, K, T, r, q=0.0, option_type="call",
    lo=1e-4, hi=5.0
):
    """
    Solve for the implied volatility that reproduces market_price under
    Black-Scholes, via Brent's method on [lo, hi].

    Returns np.nan if no solution exists in the bracket (e.g. price
    violates no-arbitrage bounds, which happens with noisy/stale quotes).
    """
    if market_price <= 0 or T <= 0:
        return np.nan

    # No-arbitrage sanity check: price must exceed intrinsic value bound
    intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    if market_price < intrinsic * 0.999:
        return np.nan

    def objective(sigma):
        return bs_price(S, K, T, r, sigma, q, option_type) - market_price

    try:
        f_lo, f_hi = objective(lo), objective(hi)
        if f_lo * f_hi > 0:
            # No sign change in bracket -> can't solve reliably
            return np.nan
        return brentq(objective, lo, hi, xtol=1e-6, maxiter=100)
    except (ValueError, RuntimeError):
        return np.nan


def vega(S, K, T, r, sigma, q=0.0):
    """Black-Scholes vega, used for weighting/quality filtering."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

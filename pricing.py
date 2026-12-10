"""Black-Scholes prices and Greeks, and a Monte Carlo pricer, for European options.

Conventions (used in the whole project)
---------------------------------------
S      spot price
K      strike
tau    time to maturity T - t, in years
r      risk-free rate, continuously compounded (0.02 means 2%)
sigma  annual volatility (0.20 means 20%)

Prices are per option on one share, in the currency of S. No dividends.
"""
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr as norm_cdf  # standard normal CDF

OPTION_TYPES = ("call", "put")
Z_95 = 1.96  # two-sided 95% quantile of N(0, 1)


def norm_pdf(x):
    return np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)


def _check_inputs(S, K, tau, r, sigma, option, greeks=False):
    """Convert to arrays and reject inputs outside the model's domain."""
    if option not in OPTION_TYPES:
        raise ValueError(f"option must be 'call' or 'put', got {option!r}")
    S, K, tau, r, sigma = (np.asarray(x, dtype=float) for x in (S, K, tau, r, sigma))
    if not all(np.all(np.isfinite(x)) for x in (S, K, tau, r, sigma)):
        raise ValueError("inputs must be finite numbers")
    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("spot and strike must be positive")
    if np.any(sigma <= 0):
        raise ValueError("volatility must be positive")
    if np.any(tau < 0):
        raise ValueError("time to maturity must be non-negative")
    if greeks and np.any(tau == 0):
        # At maturity the value is the payoff, which has a kink at K:
        # delta jumps from 0 to 1 and gamma is not a number there.
        raise ValueError("Greeks are only defined before maturity (tau > 0)")
    return S, K, tau, r, sigma


def d1_d2(S, K, tau, r, sigma):
    vol_sqrt_tau = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / vol_sqrt_tau
    return d1, d1 - vol_sqrt_tau


def payoff(S_T, K, option="call"):
    if option == "call":
        return np.maximum(S_T - K, 0.0)
    return np.maximum(K - S_T, 0.0)


def bs_price(S, K, tau, r, sigma, option="call"):
    """Black-Scholes price. At tau = 0 it returns the payoff."""
    S, K, tau, r, sigma = _check_inputs(S, K, tau, r, sigma, option)
    alive = tau > 0
    tau_ = np.where(alive, tau, 1.0)  # dummy value at maturity, overwritten below
    d1, d2 = d1_d2(S, K, tau_, r, sigma)
    discounted_K = K * np.exp(-r * tau_)
    if option == "call":
        value = S * norm_cdf(d1) - discounted_K * norm_cdf(d2)
    else:
        value = discounted_K * norm_cdf(-d2) - S * norm_cdf(-d1)
    return np.where(alive, value, payoff(S, K, option))[()]  # [()] gives a float for scalar inputs


def bs_delta(S, K, tau, r, sigma, option="call"):
    """dV/dS: number of shares held by a delta hedge of one long option."""
    S, K, tau, r, sigma = _check_inputs(S, K, tau, r, sigma, option, greeks=True)
    d1, _ = d1_d2(S, K, tau, r, sigma)
    return norm_cdf(d1) if option == "call" else norm_cdf(d1) - 1.0


def bs_gamma(S, K, tau, r, sigma):
    """d2V/dS2, the same for a call and a put: change in delta per unit move of S."""
    S, K, tau, r, sigma = _check_inputs(S, K, tau, r, sigma, "call", greeks=True)
    d1, _ = d1_d2(S, K, tau, r, sigma)
    return norm_pdf(d1) / (S * sigma * np.sqrt(tau))


def bs_greeks(S, K, tau, r, sigma, option="call"):
    """All five Greeks in raw units.

    delta  dV/dS              shares per option
    gamma  d2V/dS2            shares per option, per unit of spot
    vega   dV/dsigma          per 1.00 of volatility (divide by 100 for one vol point)
    theta  dV/dt = -dV/dtau   per year of calendar time (divide by 365 for one day)
    rho    dV/dr              per 1.00 of rate (divide by 100 for one percentage point)
    """
    S, K, tau, r, sigma = _check_inputs(S, K, tau, r, sigma, option, greeks=True)
    d1, d2 = d1_d2(S, K, tau, r, sigma)
    discounted_K = K * np.exp(-r * tau)
    vega = S * norm_pdf(d1) * np.sqrt(tau)
    decay = -S * norm_pdf(d1) * sigma / (2.0 * np.sqrt(tau))  # same for call and put
    if option == "call":
        theta = decay - r * discounted_K * norm_cdf(d2)
        rho = tau * discounted_K * norm_cdf(d2)
    else:
        theta = decay + r * discounted_K * norm_cdf(-d2)
        rho = -tau * discounted_K * norm_cdf(-d2)
    return {
        "delta": bs_delta(S, K, tau, r, sigma, option),
        "gamma": bs_gamma(S, K, tau, r, sigma),
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def fd_greeks(S, K, tau, r, sigma, option="call", rel_bump=1e-4):
    """Central finite differences of bs_price, in the same units as bs_greeks.

    Bumps are relative for S, tau and sigma (rel_bump * value) and absolute for r,
    which can be zero or negative. The truncation error is O(bump**2).
    """
    def price(**change):
        args = {"S": S, "K": K, "tau": tau, "r": r, "sigma": sigma} | change
        return bs_price(option=option, **args)

    h_S, h_tau, h_sigma, h_r = rel_bump * S, rel_bump * tau, rel_bump * sigma, rel_bump
    up, mid, down = price(S=S + h_S), price(), price(S=S - h_S)
    return {
        "delta": (up - down) / (2 * h_S),
        "gamma": (up - 2 * mid + down) / h_S**2,
        "vega": (price(sigma=sigma + h_sigma) - price(sigma=sigma - h_sigma)) / (2 * h_sigma),
        # theta is a derivative in calendar time t; t goes up when tau goes down
        "theta": -(price(tau=tau + h_tau) - price(tau=tau - h_tau)) / (2 * h_tau),
        "rho": (price(r=r + h_r) - price(r=r - h_r)) / (2 * h_r),
    }


class MCResult(NamedTuple):
    price: float
    std_error: float
    ci_low: float
    ci_high: float


def mc_discounted_payoffs(S0, K, T, r, sigma, n_paths, rng, option="call"):
    """Discounted payoffs e^{-rT} h(S_T) with S_T drawn exactly under the risk-neutral measure:
    S_T = S0 exp((r - sigma^2/2) T + sigma sqrt(T) Z), Z ~ N(0, 1)."""
    _check_inputs(S0, K, T, r, sigma, option)
    Z = rng.standard_normal(n_paths)
    S_T = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    return np.exp(-r * T) * payoff(S_T, K, option)


def mc_price(S0, K, T, r, sigma, n_paths, rng, option="call"):
    """Monte Carlo price, standard error and 95% confidence interval (normal approximation)."""
    samples = mc_discounted_payoffs(S0, K, T, r, sigma, n_paths, rng, option)
    price = samples.mean()
    std_error = samples.std(ddof=1) / np.sqrt(n_paths)
    return MCResult(price, std_error, price - Z_95 * std_error, price + Z_95 * std_error)

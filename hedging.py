"""Spot simulation and cash-flow accounting for a discretely rebalanced delta hedge.

Point of view: the desk SELLS one European call on one share and hedges it with shares,
financing everything through a cash account that earns (or pays) the rate r.
"""
import math
from dataclasses import dataclass

import numpy as np

from .pricing import bs_delta, bs_gamma, bs_price


def union_grid(frequencies, T=1.0):
    """Union of the uniform grids {k T / n : k = 0..n} for n in `frequencies`.

    Returns the union dates and, for each n, the columns of the union that form its grid.
    Integer ticks on the grid of step T / lcm(frequencies) avoid floating-point duplicates.
    """
    L = math.lcm(*frequencies)
    ticks = sorted({k * (L // n) for n in frequencies for k in range(n + 1)})
    times = np.array(ticks) * T / L
    columns = {n: np.searchsorted(ticks, [k * (L // n) for k in range(n + 1)]) for n in frequencies}
    return times, columns


def simulate_gbm(S0, r, sigma, times, n_paths, rng):
    """Exact simulation of S_t = S0 exp((r - sigma^2/2) t + sigma W_t) on `times` (times[0] = 0).

    The Brownian increments over unequal steps are drawn as N(0, t_{i+1} - t_i),
    so there is no discretisation error at the simulated dates.
    """
    dW = rng.standard_normal((n_paths, len(times) - 1)) * np.sqrt(np.diff(times))
    W = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)
    return S0 * np.exp((r - 0.5 * sigma**2) * times + sigma * W)


@dataclass
class HedgeResult:
    """Every array has one column per trading date t_0, ..., t_N (t_N = T)."""
    times: np.ndarray      # trading dates
    holdings: np.ndarray   # shares held after trading at t_k (0 after the liquidation at T)
    trades: np.ndarray     # shares bought (+) or sold (-) at t_k
    fees: np.ndarray       # transaction cost paid at t_k
    cash: np.ndarray       # cash balance after trading at t_k
    payoff: np.ndarray     # (S_T - K)^+ paid to the option holder at T
    pnl: np.ndarray        # seller's P&L at T after settlement (negative = loss)
    fees_at_T: np.ndarray  # sum of fees, each compounded to T at the rate r


def hedge_short_call(spots, times, deltas, premium, K, r, cost_rate=0.0):
    """Cash flows of the seller of one call who holds deltas[:, k] shares on [t_k, t_{k+1}).

    spots   (n_paths, N + 1)  spot at t_0, ..., t_N
    deltas  (n_paths, N)      shares held after trading at t_0, ..., t_{N-1}

    With D_{-1} = 0 and D_N = 0 (everything is sold at T), the trade at t_k is
    q_k = D_k - D_{k-1}, the fee is cost_rate * |q_k| * S_k, and the cash follows
        B_0 = premium - q_0 S_0 - fee_0
        B_k = B_{k-1} exp(r (t_k - t_{k-1})) - q_k S_k - fee_k,   k = 1, ..., N.
    The P&L at T is B_N - (S_T - K)^+. The seller starts with no money of their own,
    so this is also the value of the whole operation at T.
    """
    n_paths, n_dates = spots.shape
    holdings = np.zeros((n_paths, n_dates))
    holdings[:, :-1] = deltas
    trades = np.diff(holdings, axis=1, prepend=0.0)
    fees = cost_rate * np.abs(trades) * spots
    growth = np.exp(r * np.diff(times))

    cash = np.empty((n_paths, n_dates))
    cash[:, 0] = premium - trades[:, 0] * spots[:, 0] - fees[:, 0]
    for k in range(1, n_dates):
        cash[:, k] = cash[:, k - 1] * growth[k - 1] - trades[:, k] * spots[:, k] - fees[:, k]

    final_payoff = np.maximum(spots[:, -1] - K, 0.0)
    pnl = cash[:, -1] - final_payoff
    fees_at_T = fees @ np.exp(r * (times[-1] - times))
    return HedgeResult(times, holdings, trades, fees, cash, final_payoff, pnl, fees_at_T)


def bs_delta_hedge(spots, times, K, r, sigma, cost_rate=0.0):
    """Sell the call at its Black-Scholes price and hedge with the Black-Scholes delta.

    The delta at t_k uses only the spot observed at t_k and the time left T - t_k,
    with the same sigma as the one used for the premium.
    """
    T = times[-1]
    premium = bs_price(spots[0, 0], K, T, r, sigma)
    deltas = np.column_stack(
        [bs_delta(spots[:, k], K, T - times[k], r, sigma) for k in range(len(times) - 1)]
    )
    return hedge_short_call(spots, times, deltas, premium, K, r, cost_rate)


def hedge_error_by_step(spots, times, K, r, sigma):
    """P&L of the hedged short call over each interval [t_k, t_{k+1}], without costs.

    exact_k  = D_k (S_{k+1} - g S_k) - (C_{k+1} - g C_k),  with g = exp(r (t_{k+1} - t_k))
               and C the Black-Scholes value (C = payoff at T).
    approx_k = 0.5 Gamma_k S_k^2 (sigma^2 (t_{k+1} - t_k) - R_k^2),  R_k = S_{k+1} / S_k - 1.

    exact_k is the change in value of (shares + cash - option) beyond interest. Compounding
    each exact_k to T and summing gives the P&L of bs_delta_hedge without costs.
    """
    tau = times[-1] - times
    value = bs_price(spots, K, tau, r, sigma)
    delta = bs_delta(spots[:, :-1], K, tau[:-1], r, sigma)
    gamma = bs_gamma(spots[:, :-1], K, tau[:-1], r, sigma)
    dt = np.diff(times)
    g = np.exp(r * dt)
    exact = delta * (spots[:, 1:] - g * spots[:, :-1]) - (value[:, 1:] - g * value[:, :-1])
    R = spots[:, 1:] / spots[:, :-1] - 1.0
    approx = 0.5 * gamma * spots[:, :-1] ** 2 * (sigma**2 * dt - R**2)
    return exact, approx

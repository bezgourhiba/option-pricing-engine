import math

import numpy as np
import pytest

from option_hedging import bs_delta, bs_greeks, bs_price, fd_greeks, mc_price

S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.02, 0.20

# Spots around the strike, short and long maturities, low and high volatility.
GRID = [(S, tau, sigma) for S in (70.0, 100.0, 130.0) for tau in (0.05, 0.5, 2.0) for sigma in (0.1, 0.4)]


def normal_cdf(x):
    """Standard normal CDF from math.erf, so the reference does not use scipy."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_reference_contract_by_hand():
    # S0 = K so log(S0/K) = 0: d1 = (r + sigma^2/2) T / (sigma sqrt(T)) = 0.04 / 0.2 = 0.2, d2 = 0.
    expected = 100 * normal_cdf(0.2) - 100 * math.exp(-0.02) * normal_cdf(0.0)
    assert bs_price(S0, K, T, R, SIGMA) == pytest.approx(expected, abs=1e-12)
    # With N(0.2) = 0.5793 from a normal table: 57.93 - 49.01 = 8.92.
    assert expected == pytest.approx(8.9160, abs=5e-5)


def test_textbook_prices():
    # Hull, Options, Futures, and Other Derivatives, worked example of the Black-Scholes-Merton
    # chapter: S0 = 42, K = 40, r = 10%, sigma = 20%, T = 0.5 gives c = 4.76 and p = 0.81.
    assert bs_price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.76, abs=0.005)
    assert bs_price(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.81, abs=0.005)


def test_textbook_greeks():
    # Hull, same book, chapter on the Greek letters: S0 = 49, K = 50, r = 5%, sigma = 20%,
    # T = 20 weeks = 0.3846. Published values, rounded: delta 0.522, gamma 0.066, vega 12.1,
    # theta -4.31 per year, rho 8.91. Tolerance: half a unit of the last published digit.
    g = bs_greeks(49, 50, 0.3846, 0.05, 0.20, "call")
    assert g["delta"] == pytest.approx(0.522, abs=5e-4)
    assert g["gamma"] == pytest.approx(0.066, abs=5e-4)
    assert g["vega"] == pytest.approx(12.1, abs=0.05)
    assert g["theta"] == pytest.approx(-4.31, abs=0.005)
    assert g["rho"] == pytest.approx(8.91, abs=0.005)


@pytest.mark.parametrize("S, tau, sigma", GRID)
def test_put_call_parity_and_bounds(S, tau, sigma):
    call = bs_price(S, K, tau, R, sigma, "call")
    put = bs_price(S, K, tau, R, sigma, "put")
    forward_intrinsic = S - K * math.exp(-R * tau)
    assert call - put == pytest.approx(forward_intrinsic, abs=1e-10)
    assert max(forward_intrinsic, 0.0) - 1e-12 <= call <= S


def test_price_at_maturity_is_the_payoff():
    S = np.array([80.0, 100.0, 120.0])
    np.testing.assert_allclose(bs_price(S, K, 0.0, R, SIGMA, "call"), [0.0, 0.0, 20.0])
    np.testing.assert_allclose(bs_price(S, K, 0.0, R, SIGMA, "put"), [20.0, 0.0, 0.0])
    # Just before maturity the price is already very close to the payoff.
    np.testing.assert_allclose(bs_price(S, K, 1e-10, R, SIGMA, "call"), [0.0, 0.0, 20.0], atol=1e-4)


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("S, tau, sigma", GRID)
def test_greeks_match_finite_differences(option, S, tau, sigma):
    # Central differences with bumps of 1e-4 (relative) have an O(bump^2) truncation error.
    # The error grows where a Greek varies fast (short maturity, low volatility, far from
    # the strike): on this grid the largest relative gap is about 2e-6 (1e-8 on the reference
    # contract). rel=2e-5 keeps a factor 10 of margin, while a wrong sign, a missing factor or
    # a unit slip (per day instead of per year) would create gaps of order 1.
    # abs=1e-8 covers Greeks that are almost zero, where only rounding is left.
    exact = bs_greeks(S, K, tau, R, sigma, option)
    approx = fd_greeks(S, K, tau, R, sigma, option)
    for name in exact:
        assert approx[name] == pytest.approx(exact[name], rel=2e-5, abs=1e-8), name


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("S, tau, sigma", GRID)
def test_greeks_satisfy_black_scholes_pde(option, S, tau, sigma):
    # theta + 1/2 sigma^2 S^2 gamma + r S delta - r V = 0 ties the five formulas together.
    g = bs_greeks(S, K, tau, R, sigma, option)
    value = bs_price(S, K, tau, R, sigma, option)
    residual = g["theta"] + 0.5 * sigma**2 * S**2 * g["gamma"] + R * S * g["delta"] - R * value
    assert residual == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "bad",
    [{"S": 0.0}, {"S": -5.0}, {"K": 0.0}, {"sigma": 0.0}, {"sigma": -0.2}, {"tau": -0.1}, {"r": float("nan")}],
)
def test_inputs_outside_the_domain_are_rejected(bad):
    args = {"S": S0, "K": K, "tau": T, "r": R, "sigma": SIGMA} | bad
    with pytest.raises(ValueError):
        bs_price(**args)
    with pytest.raises(ValueError):
        bs_greeks(**args)


def test_unknown_option_type_is_rejected():
    with pytest.raises(ValueError):
        bs_price(S0, K, T, R, SIGMA, option="digital")


def test_greeks_are_not_defined_at_maturity():
    with pytest.raises(ValueError):
        bs_greeks(S0, K, 0.0, R, SIGMA)
    with pytest.raises(ValueError):
        bs_delta(S0, K, 0.0, R, SIGMA)


@pytest.mark.parametrize("option", ["call", "put"])
def test_monte_carlo_agrees_with_closed_form(option):
    result = mc_price(S0, K, T, R, SIGMA, 200_000, np.random.default_rng(1), option)
    exact = bs_price(S0, K, T, R, SIGMA, option)
    assert abs(result.price - exact) < 3 * result.std_error


def test_monte_carlo_interval_has_the_right_coverage():
    # 400 independent runs of 2,000 paths: the 95% interval should contain the exact price
    # in about 95% of runs (binomial standard deviation 1.1 points, so 92%-98% is +-2.7 sd).
    rng = np.random.default_rng(2)
    exact = bs_price(S0, K, T, R, SIGMA)
    runs = [mc_price(S0, K, T, R, SIGMA, 2_000, rng) for _ in range(400)]
    coverage = np.mean([run.ci_low <= exact <= run.ci_high for run in runs])
    assert 0.92 <= coverage <= 0.98

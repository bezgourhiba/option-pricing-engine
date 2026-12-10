import numpy as np
import pytest

from option_hedging import (
    bs_delta_hedge,
    bs_price,
    hedge_error_by_step,
    hedge_short_call,
    simulate_gbm,
    union_grid,
)

S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.02, 0.20


@pytest.mark.parametrize(
    "final_spot, final_cash, payoff, pnl_with_fees, pnl_without_fees, fees_at_T",
    [
        # Final spot 90: sell 0.8 at 90 = +72, fee 0.072, the call expires worthless.
        (90.0, -1.380426, 0.0, -1.380426, -1.225, 0.155426),
        # Final spot 120: sell 0.8 at 120 = +96, fee 0.096, pay the payoff 20.
        (120.0, 22.595574, 20.0, 2.595574, 2.775, 0.179426),
    ],
)
def test_two_step_hedge_computed_by_hand(final_spot, final_cash, payoff, pnl_with_fees, pnl_without_fees, fees_at_T):
    """Simple numbers, and deltas given directly, so the check does not use the pricing code.

    Dates 0, 0.5, 1 and spots 100, 110, then final_spot. The seller receives 10, holds 0.6 then
    0.8 shares, pays 10 bp of each traded amount, and cash grows by 1% per step (r = 2 ln 1.01).
      t = 0    buy 0.6 at 100: -60, fee 0.06          cash = 10 - 60 - 0.06          = -50.06
      t = 0.5  -50.06 * 1.01 = -50.5606; buy 0.2 at 110: -22, fee 0.022    cash  = -72.5826
      t = 1    -72.5826 * 1.01 = -73.308426; sell 0.8 at final_spot, pay the payoff.
    Fees compounded to T: 0.06 * 1.01^2 + 0.022 * 1.01 + final fee.
    """
    spots = np.array([[100.0, 110.0, final_spot]])
    times = np.array([0.0, 0.5, 1.0])
    deltas = np.array([[0.6, 0.8]])
    r = 2 * np.log(1.01)

    res = hedge_short_call(spots, times, deltas, premium=10.0, K=100.0, r=r, cost_rate=0.001)
    np.testing.assert_allclose(res.trades[0], [0.6, 0.2, -0.8])
    np.testing.assert_allclose(res.fees[0], [0.06, 0.022, 0.0008 * final_spot])
    np.testing.assert_allclose(res.cash[0], [-50.06, -72.5826, final_cash], atol=1e-12)
    assert res.payoff[0] == pytest.approx(payoff)
    assert res.pnl[0] == pytest.approx(pnl_with_fees, abs=1e-12)
    assert res.fees_at_T[0] == pytest.approx(fees_at_T, abs=1e-12)

    no_fees = hedge_short_call(spots, times, deltas, premium=10.0, K=100.0, r=r, cost_rate=0.0)
    assert no_fees.pnl[0] == pytest.approx(pnl_without_fees, abs=1e-12)


def test_union_grid_contains_each_schedule():
    times, columns = union_grid((12, 52, 252), T)
    assert len(times) == 301  # 13 + 53 + 253 dates, minus the dates shared by several grids
    for n, cols in columns.items():
        np.testing.assert_allclose(times[cols], np.linspace(0.0, T, n + 1), atol=1e-14)
        assert cols[0] == 0 and cols[-1] == len(times) - 1  # same S_0 and same S_T for every schedule


def test_simulated_spots_are_risk_neutral():
    times = np.array([0.0, 0.25, 0.6, 1.0])  # unequal steps on purpose
    spots = simulate_gbm(S0, R, SIGMA, times, 200_000, np.random.default_rng(3))
    discounted = spots * np.exp(-R * times)
    std_error = discounted.std(axis=0, ddof=1) / np.sqrt(len(spots))
    assert np.all(np.abs(discounted.mean(axis=0) - S0) <= 4 * std_error + 1e-12)
    log_returns = np.diff(np.log(spots), axis=1)
    np.testing.assert_allclose(log_returns.var(axis=0, ddof=1), SIGMA**2 * np.diff(times), rtol=0.02)


def _weekly_paths(n_paths, seed):
    times = np.linspace(0.0, T, 53)
    return simulate_gbm(S0, R, SIGMA, times, n_paths, np.random.default_rng(seed)), times


def test_every_trade_is_self_financing():
    spots, times = _weekly_paths(500, seed=4)
    res = bs_delta_hedge(spots, times, K, R, SIGMA, cost_rate=5e-4)
    H, B, F = res.holdings, res.cash, res.fees
    premium = bs_price(S0, K, T, R, SIGMA)
    growth = np.exp(R * np.diff(times))
    # Opening: the premium pays for the shares, the fee and the initial cash balance.
    np.testing.assert_allclose(H[:, 0] * spots[:, 0] + B[:, 0] + F[:, 0], premium, rtol=0, atol=1e-10)
    # Later dates: value just before trading = value just after trading + fee.
    before = H[:, :-1] * spots[:, 1:] + B[:, :-1] * growth
    after = H[:, 1:] * spots[:, 1:] + B[:, 1:] + F[:, 1:]
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-10)
    assert np.all(H[:, -1] == 0.0)  # nothing left at T


def test_no_future_information_is_used():
    spots, times = _weekly_paths(200, seed=5)
    k = 20
    shocked = spots.copy()
    shocked[:, k + 1:] *= 1.3  # change every spot after t_k
    a = bs_delta_hedge(spots, times, K, R, SIGMA, cost_rate=5e-4)
    b = bs_delta_hedge(shocked, times, K, R, SIGMA, cost_rate=5e-4)
    for name in ("holdings", "trades", "fees", "cash"):
        np.testing.assert_array_equal(getattr(a, name)[:, : k + 1], getattr(b, name)[:, : k + 1])
    assert not np.allclose(a.pnl, b.pnl)  # the shock does change what happens later


@pytest.mark.parametrize("n_steps", [12, 52, 252])
def test_fee_identity(n_steps):
    # Same path, same deltas: the two P&Ls differ only by the fees, each compounded to T.
    times = np.linspace(0.0, T, n_steps + 1)
    spots = simulate_gbm(S0, R, SIGMA, times, 2_000, np.random.default_rng(6))
    gross = bs_delta_hedge(spots, times, K, R, SIGMA, cost_rate=0.0)
    net = bs_delta_hedge(spots, times, K, R, SIGMA, cost_rate=5e-4)
    np.testing.assert_array_equal(gross.holdings, net.holdings)
    np.testing.assert_allclose(gross.pnl - net.pnl, net.fees_at_T, rtol=0, atol=1e-10)


def test_mean_pnl_without_costs_is_zero():
    # Under the risk-neutral measure the discounted hedge gains have zero mean and the premium is
    # the expected discounted payoff, so E[P&L] = 0 whatever the rebalancing frequency.
    spots, times = _weekly_paths(20_000, seed=7)
    pnl = bs_delta_hedge(spots, times, K, R, SIGMA).pnl
    assert abs(pnl.mean()) < 3 * pnl.std(ddof=1) / np.sqrt(len(pnl))


def test_step_errors_add_up_to_the_pnl():
    spots, times = _weekly_paths(1_000, seed=8)
    exact, approx = hedge_error_by_step(spots, times, K, R, SIGMA)
    pnl = bs_delta_hedge(spots, times, K, R, SIGMA).pnl
    np.testing.assert_allclose(exact @ np.exp(R * (T - times[1:])), pnl, rtol=0, atol=1e-9)
    # The gamma term explains most of each weekly error.
    assert np.corrcoef(exact.ravel(), approx.ravel())[0, 1] > 0.9

# European option pricing, Greeks and dynamic delta hedging

**Question.** A desk sells a one-year at-the-money European call at its Black–Scholes price and hedges the delta at discrete dates. How does the rebalancing frequency change the risk of the final P&L and the transaction costs?

**Main result** (100,000 simulated paths, amounts per option, premium 8.92). Going from weekly to daily rebalancing cuts the standard deviation of the hedged P&L, measured before transaction costs, from 0.96 to 0.44 (−54%). With a cost of 5 bp on every share traded, daily hedging costs 0.14 more per option on average (0.17 → 0.31), and the 5% quantile of the net P&L still improves, from −1.80 to −1.11. Daily hedging keeps the better 5% quantile as long as costs stay below about 22 bp.

Notebook: [`delta_hedging.ipynb`](delta_hedging.ipynb) (executed, figures visible on GitHub) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bezgourhiba/option-pricing-engine/blob/main/delta_hedging.ipynb)

![Distribution of the net P&L for weekly and daily hedging, and risk against cost for monthly, weekly and daily hedging](figures/hedging_tradeoff.png)

## Setup

- **Contract.** European call on a non-dividend-paying share: S0 = 100, K = 100, T = 1 year, r = 2% (continuously compounded), σ = 20%. All amounts are per option on one share.
- **Hedge.** The desk receives the Black–Scholes premium (8.9160) and holds the Black–Scholes delta, computed from the current spot and the time left. Every trade goes through a cash account that earns or pays r. At maturity the desk sells its shares and pays the payoff in cash. The P&L is what is left in the account; a negative number is a loss.
- **Paths.** Geometric Brownian motion under the risk-neutral measure, with the same σ = 20% as the hedge. The Brownian motion is simulated exactly on the union of the monthly, weekly and daily grids, so on each path the three schedules share the same terminal spot and payoff.
- **Costs.** 0 or 5 bp of every traded amount, on purchases and sales, opening and liquidation included. Each fee is compounded to maturity.

The volatility used for hedging is the one that generates the paths, so the remaining P&L comes only from rebalancing at discrete dates and from costs.

## Results

| Rebalancing | Costs | Mean P&L | Std of P&L | 5% quantile | Mean cost at T |
|---|---|---:|---:|---:|---:|
| monthly (N = 12) | none | −0.002 | 1.940 | −3.227 | 0 |
| monthly (N = 12) | 5 bp | −0.114 | 1.946 | −3.353 | 0.111 |
| weekly (N = 52) | none | −0.003 | 0.957 | −1.586 | 0 |
| weekly (N = 52) | 5 bp | −0.176 | 0.964 | −1.795 | 0.173 |
| daily (N = 252) | none | −0.001 | 0.440 | −0.721 | 0 |
| daily (N = 252) | 5 bp | −0.313 | 0.455 | −1.107 | 0.311 |

- The standard error of each mean is 0.006 or less. Without costs the mean is zero up to simulation error, as expected under the risk-neutral measure: the frequency changes the dispersion of the P&L, not its average.
- Weekly to daily, the 95% paired-bootstrap intervals of the changes are [−0.522, −0.512] for the standard deviation (no costs), [+0.138, +0.139] for the mean cost and [+0.671, +0.706] for the 5% quantile (5 bp).
- The standard deviation falls like 1/√N: the daily/weekly ratio is 0.460, against √(52/252) = 0.454. The notebook explains it with the gamma term of the hedging error, ½ Γ S² (σ²Δt − R²), which accounts for 96% of the variance of the weekly step P&L.

## What is checked

`pytest` runs 117 tests in about a second.

- **Prices:** the reference contract by hand (d1 = 0.2, d2 = 0, C = 8.9160), worked examples from Hull's *Options, Futures, and Other Derivatives*, put–call parity and no-arbitrage bounds, payoff at maturity.
- **Greeks:** central finite differences on 18 contracts with a justified tolerance, the Black–Scholes equation, Hull's worked example, errors at maturity and for inputs outside the domain.
- **Monte Carlo:** agreement with the closed form within 3 standard errors, and 95% coverage of the confidence interval over 400 runs.
- **Hedge:** a two-step hedge computed by hand, self-financing at every date, no use of future spots, P&L without costs − P&L with costs = fees compounded to maturity on every path, zero mean P&L without costs, step P&Ls that add up to the total P&L.

## Repository

| File | Content |
|---|---|
| `delta_hedging.ipynb` | executed notebook: experiment defined in Section 8, main figure produced in Section 9 |
| `option_hedging/pricing.py` | Black–Scholes price (`bs_price`), Greeks, finite differences, Monte Carlo price |
| `option_hedging/hedging.py` | path simulation, cash-flow accounting of the hedge (`hedge_short_call`), Black–Scholes delta hedge |
| `tests/` | the tests listed above |
| `figures/hedging_tradeoff.png` | main figure, written by the notebook |

## Reproduce

Locally, with Python 3.9 or later:

```bash
git clone https://github.com/bezgourhiba/option-pricing-engine.git
cd option-pricing-engine
pip install -r requirements.txt
pytest
jupyter nbconvert --to notebook --execute --inplace delta_hedging.ipynb
```

On Google Colab, use the "Open in Colab" link above and run all cells: the first cell clones this repository so that the notebook can import `option_hedging`. The full run takes about ten seconds on a CPU.

The seed is fixed. The numbers above come from Python 3.12 with NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. NumPy does not guarantee identical random streams across versions, so another version could change the last digits.

## Limits

The desk knows the true volatility and it is constant; costs are proportional and only apply to the shares; the desk rebalances on a fixed calendar; there is a single contract. Section 11 of the notebook discusses each point.

<img src="assets/banner.png" alt="ETF Monte Carlo" width="100%">

Python version of the simulation model from my master's thesis, *Clean energy ETFs - a new sustainable trend* (2022). It projects the long-term value of an investment plan in an ETF (an initial amount plus a yearly contribution) with a Geometric Brownian Motion-style model, repeated many times with Monte Carlo, and compares each fund with a benchmark.

> **What this shows:** Turning a thesis model from Excel into reproducible Python: Monte Carlo simulation of an investment plan, with a fixed seed so every run can be checked.

The thesis model lived in Excel. This repository reproduces its logic step by step, so the same method can be run on any set of monthly prices.

![Projection](docs/projection.png)

The chart above and the sample data are **synthetic** (fictional funds). The original thesis used Bloomberg price histories, which are not included.

## The method

1. **Annual log returns.** From monthly prices, take ln(P_t / P_{t-12}) every 12 months, counting back from the latest price (non-overlapping years, December to December). If the history does not divide into whole years, the leftover oldest months form one shorter window that is treated as a year, as in the workbook.
2. **Calibration.** mu is the mean and sigma the sample standard deviation (n-1) of those annual log returns.
3. **Simulation.** Each year draws r from a Normal(mu, sigma) and updates `value = previous_value * (1 + r) + annual_contribution`. Defaults: 1,000 initial, 2,400 a year (200 a month), 30 years, 255 iterations.
4. **Summaries per year:** average, median, standard deviation and the 0.3%, 5%, 10%, 25% and 50% percentiles.
5. **CAGR** that makes the contributions grow to the final value (the Excel `RATE` function), for the average and for the median final value.
6. **Probability** that a fund ends at or above the benchmark's median final value.

Kept as in the original model, on purpose: the drawn value is applied as a simple return in step 3 even though mu and sigma come from log returns; and the number of iterations is 255, the size of the Excel data table. Both are simple to change in `src/montecarlo.py`.

## Check against the thesis

The thesis calibration for all six series (the MSCI World index and five ETFs) was reproduced to four decimals (for example mu 0.0848 and sigma 0.1135 for the MSCI World). Run with many iterations, the simulated medians and CAGRs converge to the thesis results; with only 255 iterations they move a few percent from run to run, as expected from Monte Carlo noise. This check was run privately on the original data.

### Thesis results (30 years, 1,000 initial + 2,400 a year, 255 iterations)

| Fund | Mean (geometric) | Std. deviation | Median CAGR | Median final value | Probability of beating the benchmark median |
|---|---|---|---|---|---|
| MSCI World Index | 8.48% | 11.35% | 7.97% | 280,156 | - |
| iShares Global Clean Energy (ICLN) | -0.42% | 39.81% | -6.25% | 33,005 | 5.9% |
| Invesco Solar (TAN) | -2.39% | 64.65% | -22.48% | 10,672 | 1.2% |
| First Trust Global Wind (FAN) | 2.49% | 27.33% | -0.09% | 72,093 | 7.1% |
| Invesco Water Resources (PHO) | 10.69% | 16.21% | 10.04% | 415,105 | 72.2% |
| Global X Lithium & Battery (LIT) | 7.74% | 36.06% | 2.38% | 105,454 | 22.0% |

The thesis conclusion was that water resources and the world index gave positive, steady results over the period studied, while solar and the broad clean energy fund underperformed the broad market. These figures come from one random run of the Excel model and describe a method applied to 2010-2021 data, not a forecast.

## Use it

```
pip install -r requirements.txt
python src/run.py data/sample_prices.csv --benchmark WORLD --seed 42
python -m pytest -q tests
```

Input is a CSV with a `date` column and one column of **consecutive monthly** prices per asset (a fund that launched later can start with empty cells). Results are written to `output/results.csv` and `output/projection.png`. Options: `--initial`, `--annual`, `--years`, `--iterations`, `--seed`.

## Files

| Path | Content |
|---|---|
| `src/montecarlo.py` | The model: returns, calibration, simulation, CAGR, summaries |
| `src/run.py` | Command line and chart |
| `data/sample_prices.csv` | Synthetic monthly prices for six fictional funds |
| `tests/` | Tests for each step (returns, simulation, CAGR, probability) |

## Limits

- The model assumes normally distributed yearly returns that are independent from year to year, and constant mu and sigma. Real markets show fat tails and changing volatility.
- With few observations (12 yearly returns in the thesis), mu and sigma are uncertain, and so are 30-year projections. The 255 iterations also leave visible sampling noise.
- Educational and research code. Not investment advice.

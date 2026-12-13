"""Monte Carlo projection of an ETF with a Geometric Brownian Motion-style model.

This is a faithful port of the Excel model used in the master's thesis
"Clean energy ETFs - a new sustainable trend" (2022). The steps are kept as in the workbook:

1. Annual log returns from monthly prices: ln(P_t / P_{t-12}) taken every 12 months, counting
   back from the latest price (non-overlapping calendar years, December to December).
2. mu = mean and sigma = sample standard deviation (n-1) of those annual log returns.
3. Each simulated year draws r ~ Normal(mu, sigma) and updates
       value = previous_value * (1 + r) + annual_contribution
   (the workbook applies the drawn value as a simple return; that is kept on purpose).
4. Repeat for N iterations (the workbook data table runs 255) over 30 years.
5. Summaries: average, median, standard deviation and percentiles per year,
   the CAGR that equates the contributions to the final value (Excel RATE), and the
   probability of finishing above the benchmark's median final value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

PERCENTILES = (0.003, 0.05, 0.10, 0.25, 0.50)  # 1 - 0.997, 5%, 10%, 25%, 50% as in the workbook


def annual_log_returns(prices: pd.Series, step: int = 12, include_partial: bool = True) -> pd.Series:
    """ln(P_t / P_{t-12}) every 12 months, counting back from the latest price (non-overlapping years).

    `prices` must be monthly and consecutive (no gaps). Missing values at the start (for example a fund
    that launched later) are dropped first. As in the workbook, if the history does not divide into whole
    years, the oldest leftover months form one extra, shorter window that is treated as a year
    (`include_partial=False` drops it).
    """
    p = pd.to_numeric(prices, errors="coerce").dropna().sort_index()
    rev = p.iloc[::-1]
    sel = rev.iloc[::step]                    # latest price, then one every `step` months going back
    rets = list(np.log(sel.values[:-1] / sel.values[1:]))
    if include_partial and len(rev) > 1 and sel.index[-1] != rev.index[-1]:
        rets.append(float(np.log(sel.values[-1] / rev.values[-1])))
    return pd.Series(rets, dtype=float)


def calibrate(prices: pd.Series) -> tuple[float, float]:
    """Return (mu, sigma): mean and sample standard deviation of the annual log returns."""
    r = annual_log_returns(prices)
    return float(r.mean()), float(r.std(ddof=1))


def simulate(mu: float, sigma: float, *, initial: float = 1000.0, annual: float = 2400.0,
             years: int = 30, iterations: int = 255, seed: int | None = None) -> np.ndarray:
    """Simulate portfolio values. Returns an array (iterations, years); column k is the end of year k+1."""
    rng = np.random.default_rng(seed)
    draws = rng.normal(mu, sigma, size=(iterations, years))
    values = np.empty((iterations, years))
    prev = np.full(iterations, float(initial))
    for t in range(years):
        prev = prev * (1.0 + draws[:, t]) + annual
        values[:, t] = prev
    return values


def cagr(final_value: float, *, initial: float, annual: float, years: int) -> float:
    """Excel RATE(years, annual, initial, -final_value): rate that makes the contributions grow to final_value."""
    def f(r: float) -> float:
        if abs(r) < 1e-12:
            return initial + annual * years - final_value
        g = (1 + r) ** years
        return initial * g + annual * (g - 1) / r - final_value
    return brentq(f, -0.99, 10.0)


def summarize(values: np.ndarray) -> pd.DataFrame:
    """Per-year average, median, standard deviation and percentiles across iterations."""
    out = {"average": values.mean(axis=0), "median": np.median(values, axis=0),
           "std": values.std(axis=0, ddof=1)}
    for q in PERCENTILES:
        out[f"p{q*100:g}"] = np.percentile(values, q * 100, axis=0)
    df = pd.DataFrame(out)
    df.index = range(1, values.shape[1] + 1)
    df.index.name = "year"
    return df


def probability_above(values: np.ndarray, benchmark_median_final: float) -> float:
    """Share of iterations whose final value is >= the benchmark's median final value."""
    return float((values[:, -1] >= benchmark_median_final).mean())


def run_all(prices: pd.DataFrame, benchmark: str, *, initial=1000.0, annual=2400.0, years=30,
            iterations=255, seed=None) -> pd.DataFrame:
    """Run the model for every column of `prices`; the probability is measured against `benchmark`."""
    sims, rows = {}, []
    for k, name in enumerate(prices.columns):
        mu, sigma = calibrate(prices[name].dropna())
        sims[name] = simulate(mu, sigma, initial=initial, annual=annual, years=years,
                              iterations=iterations, seed=None if seed is None else seed + k)
        rows.append({"asset": name, "mu_geometric": mu, "sigma": sigma})
    bench_median = float(np.median(sims[benchmark][:, -1]))
    for row in rows:
        v = sims[row["asset"]][:, -1]
        row.update({
            "final_average": float(v.mean()), "final_median": float(np.median(v)),
            "cagr_average": cagr(float(v.mean()), initial=initial, annual=annual, years=years),
            "cagr_median": cagr(float(np.median(v)), initial=initial, annual=annual, years=years),
            "contributions": initial + annual * years,
            "prob_above_benchmark_median": None if row["asset"] == benchmark else probability_above(sims[row["asset"]], bench_median),
        })
        row["cost_of_opportunity"] = row["final_median"] - row["contributions"]
    result = pd.DataFrame(rows).set_index("asset")
    result.attrs["simulations"] = sims
    return result

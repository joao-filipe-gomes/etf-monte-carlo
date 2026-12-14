"""Command line: python src/run.py data/sample_prices.csv --benchmark WORLD --seed 42"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from montecarlo import run_all, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description="Monte Carlo projection of ETFs (thesis model).")
    ap.add_argument("prices", help="CSV: first column 'date', then one column of monthly prices per asset")
    ap.add_argument("--benchmark", required=True, help="column used as benchmark")
    ap.add_argument("--initial", type=float, default=1000.0)
    ap.add_argument("--annual", type=float, default=2400.0, help="contribution added at the end of each year")
    ap.add_argument("--years", type=int, default=30)
    ap.add_argument("--iterations", type=int, default=255)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="output")
    a = ap.parse_args()

    prices = pd.read_csv(a.prices, parse_dates=["date"]).set_index("date").sort_index()
    res = run_all(prices, a.benchmark, initial=a.initial, annual=a.annual, years=a.years,
                  iterations=a.iterations, seed=a.seed)
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    res.drop(columns=[], errors="ignore").to_csv(out / "results.csv")
    print(res.round(4).to_string())

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for ax, (name, sim) in zip(axes.flat, res.attrs["simulations"].items()):
        s = summarize(sim)
        ax.fill_between(s.index, s["p5"], s["p50"], alpha=.25, color="#005966", label="5th to 50th percentile")
        ax.plot(s.index, s["median"], color="#005966", label="median")
        ax.plot(s.index, s["average"], "--", color="#e69f00", label="average")
        ax.set_title(name); ax.set_yscale("log"); ax.grid(alpha=.3)
    axes.flat[0].legend(); fig.supxlabel("Year"); fig.supylabel("Portfolio value (log scale)")
    fig.tight_layout(); fig.savefig(out / "projection.png", dpi=130)


if __name__ == "__main__":
    main()

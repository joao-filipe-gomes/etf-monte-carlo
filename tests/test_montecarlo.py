import sys, pathlib
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from montecarlo import annual_log_returns, calibrate, simulate, cagr, probability_above, run_all


def monthly(prices, start="2020-01-31"):
    return pd.Series(prices, index=pd.date_range(start, periods=len(prices), freq="ME"), dtype=float)


def test_annual_returns_count_back_from_latest():
    s = monthly([100] * 12 + [110] + [110] * 11 + [121])   # 25 months: 2 full years
    r = annual_log_returns(s)
    assert len(r) == 2
    np.testing.assert_allclose(r.values, [np.log(121 / 110), np.log(110 / 100)])


def test_partial_first_window_is_kept_like_the_workbook():
    s = monthly([50] * 5 + [60] * 12 + [66])            # 18 months: one full year + 5-month leftover
    assert len(annual_log_returns(s)) == 2
    assert len(annual_log_returns(s, include_partial=False)) == 1


def test_calibrate_uses_sample_std():
    s = monthly([100] * 12 + [110] + [110] * 11 + [121])
    mu, sigma = calibrate(s)
    r = annual_log_returns(s)
    assert mu == pytest.approx(r.mean()) and sigma == pytest.approx(r.std(ddof=1))


def test_simulation_with_zero_volatility_is_deterministic():
    v = simulate(0.05, 0.0, initial=1000, annual=100, years=3, iterations=4, seed=1)
    expected = []
    x = 1000.0
    for _ in range(3):
        x = x * 1.05 + 100
        expected.append(x)
    np.testing.assert_allclose(v, np.tile(expected, (4, 1)))


def test_simulation_is_reproducible_with_a_seed():
    a = simulate(0.05, 0.2, seed=7); b = simulate(0.05, 0.2, seed=7)
    np.testing.assert_array_equal(a, b)


def test_cagr_matches_closed_form():
    r = 0.07
    fv = 1000 * (1 + r) ** 30 + 2400 * ((1 + r) ** 30 - 1) / r
    assert cagr(fv, initial=1000, annual=2400, years=30) == pytest.approx(r, abs=1e-9)


def test_cagr_with_no_growth_is_zero():
    assert cagr(1000 + 2400 * 30, initial=1000, annual=2400, years=30) == pytest.approx(0.0, abs=1e-6)


def test_probability_is_share_at_or_above_threshold():
    v = np.array([[0, 10], [0, 20], [0, 30], [0, 40]])
    assert probability_above(v, 25) == 0.5
    assert probability_above(v, 30) == 0.5       # ">=" as in the workbook's COUNTIF


def test_run_all_on_sample_data():
    p = pd.read_csv(pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_prices.csv", parse_dates=["date"]).set_index("date")
    res = run_all(p, "WORLD", seed=1, iterations=500)
    assert list(res.index) == list(p.columns)
    assert np.isnan(res.loc["WORLD", "prob_above_benchmark_median"]) or res.loc["WORLD", "prob_above_benchmark_median"] is None
    assert (res["final_median"] > 0).all()

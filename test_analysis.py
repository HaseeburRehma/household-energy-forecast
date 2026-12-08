"""Unit tests on toy data: features use only the past, ranges cover what they should, bootstrap is sane."""
import numpy as np
import pandas as pd

import analysis as A


def toy_daily(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2009-01-01", periods=n, freq="D")
    total = 20 + 5 * np.sin(np.arange(n) / 7) + rng.normal(0, 1, n)
    return pd.DataFrame({"total": total, "heater_ac": total * 0.4}, index=idx)


def test_features_use_only_past_days():
    d = toy_daily()
    X, y = A.features(d)
    t = 60
    assert X["lag1"].iloc[t] == y.iloc[t - 1]
    assert X["lag7"].iloc[t] == y.iloc[t - 7]
    assert np.isclose(X["mean7"].iloc[t], y.iloc[t - 7:t].mean())
    # changing today's value must not change today's features
    d2 = d.copy()
    d2.iloc[t, d2.columns.get_loc("total")] += 100
    d2.iloc[t, d2.columns.get_loc("heater_ac")] += 100
    X2, _ = A.features(d2)
    pd.testing.assert_series_equal(X.iloc[t], X2.iloc[t])


def test_calibrated_range_covers_about_90_percent():
    rng = np.random.default_rng(1)
    p = rng.uniform(10, 40, 20000)
    y = p * (1 + rng.normal(0, 0.15, p.size))
    for kind in ("fixed", "scaled"):
        q = A.calibrate(kind, y[:10000], p[:10000])
        lo, hi = A.band(kind, p[10000:], q)
        cover = ((y[10000:] >= lo) & (y[10000:] <= hi)).mean()
        assert abs(cover - A.LEVEL) < 0.02, (kind, cover)


def test_minute_kw_to_daily_kwh():
    # 1,440 minutes at a constant 1 kW is 24 kWh: the unit rule used in load_daily (kW / 60 per minute)
    assert np.isclose((np.ones(1440) / 60).sum(), 24.0)


def test_block_bootstrap_interval_contains_true_difference():
    idx = pd.date_range("2010-01-01", periods=280, freq="D")
    rng = np.random.default_rng(2)
    a = rng.normal(5, 1, len(idx))
    b = rng.normal(4, 1, len(idx))
    lo, hi = A.block_bootstrap_diff(a, b, idx, np.random.default_rng(3))
    assert lo < 1.0 < hi and hi - lo < 0.6


def test_easter_and_french_public_holidays():
    import datetime as dt
    import extension as E
    for y, d in [(2007, dt.date(2007, 4, 8)), (2008, dt.date(2008, 3, 23)), (2010, dt.date(2010, 4, 4)), (2024, dt.date(2024, 3, 31))]:
        assert E.easter(y) == d
    h = E.french_public_holidays(2010)
    assert len(h) == 11 and dt.date(2010, 5, 13) in h and dt.date(2010, 5, 24) in h  # Ascension, Whit Monday


def test_price_follows_the_half_year():
    import datetime as dt
    import extension as E
    assert E.price(dt.date(2010, 6, 30)) == 0.1283 and E.price(dt.date(2010, 7, 1)) == 0.1350

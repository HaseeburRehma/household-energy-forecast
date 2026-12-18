"""Unit tests for the REFIT message check: days from raw readings, no look-ahead, and the checks themselves."""
import numpy as np
import pandas as pd

import analysis as A
import message_check as M

DAY0 = 1_400_000_000 // 86400 * 86400  # a midnight on the file's clock


def readings(seconds, watts=1000.0):
    return np.asarray(seconds) + DAY0, pd.DataFrame({"total": np.full(len(seconds), watts)})


def test_a_steady_kilowatt_for_a_day_is_24_kwh():
    d = M.daily_from_samples(*readings(np.arange(0, 3 * 86400, 8)))
    assert np.isclose(d["total"].iloc[1], 24.0) and np.isclose(d["coverage"].iloc[1], 1.0)


def test_a_short_gap_is_scaled_up_and_a_long_gap_drops_the_day():
    s = np.arange(0, 3 * 86400, 8)
    one_hour = s[(s < 86400 + 3600) | (s >= 86400 + 7200)]    # day 2 misses 1 hour: 95.8% recorded
    four_hours = s[(s < 86400 + 3600) | (s >= 86400 + 18000)]  # day 2 misses 4 hours: 83.3% recorded
    assert np.isclose(M.daily_from_samples(*readings(one_hour))["total"].iloc[1], 24.0)
    assert np.isnan(M.daily_from_samples(*readings(four_hours))["total"].iloc[1])


def test_a_reading_is_held_for_two_minutes_at_most():
    d = M.daily_from_samples(*readings([0, 100, 200, 1000, 1100]))  # the 800 s silence is not counted
    assert np.isclose(d["coverage"].iloc[0], 300 / 86400)


def test_still_hours_finds_a_frozen_plug_but_not_a_working_one():
    t = np.arange(0, 86400, 8) + DAY0
    frozen = np.where((t - DAY0 >= 3600) & (t - DAY0 < 6 * 3600), 1987, 0)        # 5 hours at exactly 1,987 W
    working = np.where((t - DAY0 >= 3600) & (t - DAY0 < 6 * 3600), 1987 + (t // 8) % 3, 0)  # same load, readings move
    assert np.isclose(M.still_hours(t, frozen).iloc[0], 5.0, atol=0.01)
    assert M.still_hours(t, working).max() < 0.01
    assert M.still_hours(t, np.full(len(t), 80)).empty  # a steady fridge-sized load is not counted


def toy_home(n=420, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2014-01-01", periods=n, freq="D")
    d = pd.DataFrame({p: rng.gamma(2.0, 0.4, n) for p in M.PARTS}, index=idx)
    d["total"] = d[M.PARTS].sum(axis=1)
    return d.assign(**{f"{p}_still_h": 0.0 for p in M.PARTS[:9]})


def test_walk_forward_never_uses_later_days():
    d = toy_home()
    T = M.walk_forward(d)
    cut = 330
    d2 = d.copy()
    d2.iloc[cut:] *= 5
    T2 = M.walk_forward(d2)
    cols = ["gradient_boosting", "low", "high"]
    pd.testing.assert_frame_equal(T[cols].iloc[:cut + 1], T2[cols].iloc[:cut + 1])
    assert T["gradient_boosting"].iloc[:M.WARMUP].isna().all()
    assert T["low"].iloc[:M.WARMUP + M.MIN_CAL].isna().all() and T["low"].iloc[M.WARMUP + M.MIN_CAL:].notna().all()


def test_name_part_follows_the_flag_and_the_30_percent_rule():
    diffs = {"plug1": 3.0, "plug2": -4.0, "other": 0.5}
    assert A.name_part(diffs, "high", gap=9.0) == ("plug1", True)     # 3.0 is at least 30% of 9
    assert A.name_part(diffs, "high", gap=11.0) == ("plug1", False)   # 3.0 is under 30% of 11
    assert A.name_part(diffs, "low", gap=-9.0) == ("plug2", True)


def test_beyond_recent_is_strict():
    recent = pd.Series([0.0, 1.2, 0.8])
    assert M.beyond_recent(1.3, recent, "high") and not M.beyond_recent(1.2, recent, "high")
    assert not M.beyond_recent(0.0, recent, "low")  # the appliance was also off on an earlier weekday


def test_explain_flags_an_ordinary_appliance_day():
    d = toy_home()
    day = d.index[400]
    d.loc[day, "plug3"] = 6.0
    for k in range(1, 9):                       # ... but plug 3 was just as high on two earlier same weekdays
        d.loc[day - pd.Timedelta(days=7 * k), "plug3"] = 7.0 if k in (2, 5) else 0.1
    d["total"] = d[M.PARTS].sum(axis=1)
    T = pd.DataFrame({"actual": d["total"], "gradient_boosting": d["total"] - 5.0, "flag": ""}, index=d.index)
    T.loc[day, "flag"] = "high"
    e = M.explain(d, T, house=1).iloc[0]
    assert e["part"] == "plug3" and e["named"] and e["part_label"] == "upright freezer"
    assert not e["part_beyond_last_8_weekdays"] and e["part_bigger_than_surprise"] and not e["reading_cannot_be_right"]
    d.loc[day, "plug3_still_h"] = 5.0
    assert M.explain(d, T, house=1).iloc[0]["reading_cannot_be_right"]

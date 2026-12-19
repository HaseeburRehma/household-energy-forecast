"""Unit tests for the PRECON test: stuck readings, the new naming rule, and the outcome neither rule uses."""
import numpy as np
import pandas as pd

import precon_check as P
from test_message_check import toy_home


def minutes(total, start="2018-06-01", **parts):
    idx = pd.date_range(start, periods=len(total), freq="min")
    df = pd.DataFrame({"total": total, **parts}, index=idx)
    return df.assign(other=df["total"] - df.drop(columns="total").sum(axis=1))


def moving(n, level=1.0):
    return level + 0.001 * (np.arange(n) % 2)


def test_a_stuck_hour_is_not_counted_and_the_day_is_scaled_up():
    u = moving(2 * 1440)
    u[300:360] = 5.0  # the meter repeats one high reading for an hour
    d = P.daily_from_minutes(minutes(u))
    assert d["stuck_min"].tolist() == [60, 0]
    assert np.isclose(d["total"].iloc[0], d["total"].iloc[1], rtol=1e-3)


def test_ten_equal_minutes_are_kept_and_four_stuck_hours_drop_the_day():
    u = moving(2 * 1440)
    u[300:310] = 5.0
    u[1440 + 300:1440 + 540] = 0.0
    d = P.daily_from_minutes(minutes(u))
    assert d["stuck_min"].tolist() == [0, 240]
    assert d["total"].notna().tolist() == [True, False]


def test_a_part_stuck_while_the_home_moves_is_seen():
    u = moving(1440, 3.0)
    ac = moving(1440, 0.1)
    ac[:300] = 1.5
    d = P.daily_from_minutes(minutes(u, AC=ac))
    assert np.isclose(d["AC_still_h"].iloc[0], 5.0) and d["stuck_min"].iloc[0] == 0


def flagged_home(**on_the_day):
    d = toy_home()
    day = d.index[400]
    for k, v in on_the_day.items():
        d.loc[day, k] = v
    parts = [c for c in P.parts_of(d)]
    d["total"] = d[parts].sum(axis=1)
    T = pd.DataFrame({"actual": d["total"], "gradient_boosting": d["total"] - 6.0, "low": d["total"] - 10, "high": d["total"] - 4, "flag": ""}, index=d.index)
    T.loc[day, "flag"] = "high"
    return d, T, day


def test_the_new_rule_never_names_everything_else_but_the_old_one_does():
    d, T, _ = flagged_home(other=20.0, plug3=0.1)
    e = P.messages(d, T, 1).iloc[0]
    assert e["old_names"] == "other" and e["new_names"] != "other"


def test_the_new_rule_names_a_part_that_stood_out_and_explains_the_day():
    d, T, _ = flagged_home(plug3=8.0)
    e = P.messages(d, T, 1).iloc[0]
    assert e["new_names"] == "plug3" and e["new_explains"]


def test_the_new_rule_stays_silent_on_a_frozen_or_ordinary_part():
    d, T, day = flagged_home(plug3=8.0, plug3_still_h=5.0)
    assert P.messages(d, T, 1).iloc[0]["new_names"] == ""
    d, T, day = flagged_home(plug3=8.0)
    d.loc[day - pd.Timedelta(days=14), "plug3"] = 9.0
    e = P.messages(d, T, 1).iloc[0]
    assert e["new_names"] == "" and e["old_names"] == "plug3"


def test_score_counts_by_hand():
    E = pd.DataFrame({"old_names": ["other", "", "a", "a"], "old_explains": [True, True, True, False], "old_possible": True, "old_stood_out": True,
                      "new_names": ["", "", "a", ""], "new_explains": True, "new_possible": True, "new_stood_out": True})
    s = P.score(E)
    assert (s["old"]["metered_part"], s["old"]["explains_the_alarm"], s["old"]["everything_else"]) == (2, 1, 1)
    assert (s["new"]["metered_part"], s["new"]["explains_pct_of_named"], s["new"]["no_part"]) == (1, 100.0, 3)


def test_a_tiny_meter_mismatch_is_impossible_as_planned_but_allowed_with_the_tolerance():
    d, T, day = flagged_home(plug3=8.0, other=-0.05)
    assert P.messages(d, T, 1).iloc[0]["new_names"] == ""
    assert P.messages(d, T, 1, tolerance=0.02).iloc[0]["new_names"] == "plug3"

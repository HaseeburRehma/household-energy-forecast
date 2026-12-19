"""Unit tests for the rewritten messages: what may be named, what must not be, and what the text says."""
import numpy as np
import pandas as pd

import analysis as A
import message_check as M
import message_rewrite as W

QUIET = {p: pd.Series([0.2] * 8) for p in W.PLUGS}
STILL = {p: 0.0 for p in W.PLUGS}


def today(other=5.0, **plugs):
    return pd.Series({**{p: 0.2 for p in W.PLUGS}, "other": other, **plugs})


def test_an_appliance_is_named_even_when_the_rest_of_the_home_moved_more():
    recent = {**QUIET, "plug4": pd.Series([0.0, 0.5, 1.0, 0.0, 0.3, 0.0, 0.2, 0.4])}
    assert W.decide("high", 8.0, today(other=12.0, plug4=4.0), recent, STILL) == ("appliance", "plug4")


def test_an_appliance_that_was_as_high_on_an_earlier_weekday_is_not_named():
    recent = {**QUIET, "plug4": pd.Series([0.0, 0.5, 4.0, 0.0, 0.3, 0.0, 0.2, 0.4])}
    assert W.decide("high", 8.0, today(plug4=4.0), recent, STILL) == ("none", None)


def test_an_appliance_under_30_percent_of_the_surprise_is_not_named():
    assert W.decide("high", 8.0, today(plug4=2.5), QUIET, STILL) == ("none", None)      # +2.3 of 8
    assert W.decide("high", 7.0, today(plug4=2.5), QUIET, STILL) == ("appliance", "plug4")  # +2.3 of 7


def test_a_wrong_reading_is_said_and_no_cause_is_named():
    assert W.decide("high", 8.0, today(other=-0.1, plug4=9.0), QUIET, STILL) == ("reading", None)
    assert W.decide("high", 8.0, today(other=-0.1, plug4=9.0), QUIET, {**STILL, "plug7": 5.0}) == ("reading", "plug7")
    assert W.decide("high", 8.0, today(plug4=9.0), QUIET, {**STILL, "plug4": 3.0}) == ("reading", "plug4")
    assert W.decide("high", 8.0, today(plug4=9.0), QUIET, {**STILL, "plug4": 2.9}) == ("appliance", "plug4")
    # a frozen plug that would not have been named anyway changes nothing
    assert W.decide("high", 8.0, today(plug4=1.0), QUIET, {**STILL, "plug4": 9.0}) == ("none", None)


def test_low_days_need_an_appliance_below_every_recent_weekday():
    recent = {**QUIET, "plug2": pd.Series([5.0, 6.0, 4.0, 5.5, 5.0, 6.5, 4.5, 5.0])}
    assert W.decide("low", -6.0, today(plug2=1.0), recent, STILL) == ("appliance", "plug2")
    recent["plug2"].iloc[3] = 1.0                                   # it was that low once before
    assert W.decide("low", -6.0, today(plug2=1.0), recent, STILL) == ("none", None)
    off = {**QUIET, "plug2": pd.Series([0.0] * 8)}                   # an appliance that is always off cannot be "lower"
    assert W.decide("low", -6.0, today(plug2=0.0), off, STILL) == ("none", None)


def test_every_good_old_message_is_kept():
    """Whatever the v2.6 rule named rightly (a plug, beyond its recent weekdays, on a possible reading) the new rule names too."""
    rng = np.random.default_rng(0)
    kept = 0
    for _ in range(3000):
        flag = "high" if rng.random() < 0.5 else "low"
        sign = 1 if flag == "high" else -1
        recent = {s: pd.Series(rng.gamma(1.0, 2.0, 8)) for s in M.PARTS}
        t = pd.Series({s: max(0.0, rng.gamma(1.0, 3.0)) for s in M.PARTS})
        gap = sign * rng.uniform(1, 12)
        key, clear = A.name_part({s: t[s] - recent[s].median() for s in M.PARTS}, flag, gap)
        if clear and key != "other" and M.beyond_recent(t[key], recent[key], flag):
            kept += 1
            assert W.decide(flag, gap, t, recent, STILL) == ("appliance", key)
    assert kept > 100


def test_the_text_says_what_it_compares_with_and_never_names_everything_else():
    a = W.write("high", "Monday", 20.44, 9.0, 16.2, 8, True, "appliance", "tumble dryer", 3.7, 0.4)
    assert "above the range expected for that day (9.0 to 16.2 kWh)" in a and "higher than each of the last 8 Mondays" in a
    assert "tumble dryer used 3.7 kWh, more than on each of those Mondays (usually 0.4)" in a
    b = W.write("low", "Friday", 4.0, 6.0, 14.0, 6, False, "none", rest_moved=True)
    assert "below the range" in b and "has had a Friday this low before, within the last 6 Fridays" in b
    assert "No single appliance on a plug stands out. The change is in the part of the home that has no plug." in b
    c = W.write("high", "Sunday", 33.6, 12.0, 30.0, 8, True, "reading", "tumble dryer", hours=24.0)
    d = W.write("high", "Sunday", 33.6, 12.0, 30.0, 8, True, "reading")
    assert "one unchanged value for 24 hours" in c and "plugs together read more than the whole home" in d
    e = W.write("low", "Friday", 4.0, 6.0, 14.0, 8, True, "appliance", "tumble dryer", 0.0, 4.2)
    assert "The tumble dryer was not used; it was used on each of those Fridays (usually 4.2 kWh)." in e
    assert not any("everything else" in s for s in (a, b, c, d, e)) and "used" not in c.split("kWh).")[1]


def test_rewrite_on_a_toy_home():
    d = pd.DataFrame(0.3, index=pd.date_range("2014-01-01", periods=420, freq="D"), columns=M.PARTS)
    d["other"] = 5.0
    for p in W.PLUGS:
        d[f"{p}_still_h"] = 0.0
    day = d.index[400]
    d.loc[day, ["plug4", "other"]] = [4.0, 9.0]
    d["total"] = d[M.PARTS].sum(axis=1)
    T = pd.DataFrame({"actual": d["total"], "gradient_boosting": d["total"] - 7.0, "low": 5.0, "high": 12.0, "flag": ""}, index=d.index)
    T.loc[day, "flag"] = "high"
    n = W.rewrite(d, T, house=1).iloc[0]
    assert n["old_message"] == "named everything else" and n["new_message"] == "appliance" and n["plug_label"] == M.PLUGS[1][3]
    assert n["plug_also_beyond_its_last_28_days"] and n["plug_share_of_gap_pct"] == 53
    d.loc[day, "plug4_still_h"] = 6.0
    n = W.rewrite(d, T, house=1).iloc[0]
    assert n["new_message"] == "reading" and "cannot be trusted" in n["text"]

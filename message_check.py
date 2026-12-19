"""v2.6 (19 Dec 2026): do the "unusual day" messages hold up in other homes?

analysis.py writes its messages for one French house with three sub-meters. This script runs the same forecast
settings and the same naming rule on REFIT (Murray, Stankovic & Stankovic 2017, CC BY 4.0), where UK homes have a
whole-home meter and nine appliance plugs each. No setting is tuned here: the model setup, the range type, the 90%
level and the 30% naming rule are the ones analysis.py chose on the French house in 2009.

For every day a home would have received a message, it counts:
  1. how often a home gets a message at all;
  2. how often no single part can be named ("No single part of the home stands out");
  3. how often the named part is "everything else", which tells the family nothing;
  4. how often the named part really changed: was it higher (lower) than on every one of the last 8 same weekdays?
  5. how often the named part moved by more than the whole surprise;
  6. how often a "high" or "low" day was ordinary for that weekday: inside what the home did on the last 8 same
     weekdays, or even on the other side of the usual weekday;
  7. how often the message rests on a plug reading that cannot be right (found while checking the first run:
     some plugs freeze at one value for hours, and then "use" more than the whole home).

Walk-forward: day d is forecast by a model fitted on days before d (refit every 28 days), and its range comes
from the forecast's own misses on earlier days. Nothing after midnight of day d is used.

  python message_check.py --from-raw   reads data/refit/CLEAN_House*.csv (not in the repo), writes results/refit_daily.csv
  python message_check.py              reads results/refit_daily.csv, writes results/message_check*.{json,csv}
"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import analysis as A

RAW_DIR = os.path.join(A.HERE, "data", "refit")
DAILY = os.path.join(A.RES, "refit_daily.csv")
# md5 of each file on Zenodo record 5063428 (the six houses that record holds), from the Zenodo API on 19 Dec 2026
MD5 = {1: "f5336d80c700f866af0d997ea8d39146", 2: "13957fd139bf8f6ba8bceea36e85bb3d", 3: "ab6e34ea386eb4563bfcb9762619dc8f",
       4: "efbfab2b04a61fbf7595422f15cacfb1", 5: "03938c844fdb09d787eb637bcf65f956", 11: "5b41bae97ab28871fcfe5167b41c0347"}
SOLAR = {3, 11, 21}  # the whole-home meter also counted solar generation as use (dataset paper, "Known issues")
# Plug labels at the start of the study, from the dataset's own readme. Occupants may have moved plugs later.
PLUGS = {
    1: ["fridge", "chest freezer", "upright freezer", "tumble dryer", "washing machine", "dishwasher", "computer", "television", "electric heater"],
    2: ["fridge-freezer", "washing machine", "dishwasher", "television", "microwave", "toaster", "hi-fi", "kettle", "oven extractor fan"],
    3: ["toaster", "fridge-freezer", "freezer", "tumble dryer", "dishwasher", "washing machine", "television", "microwave", "kettle"],
    4: ["fridge", "freezer", "fridge-freezer", "washing machine (1)", "washing machine (2)", "computer", "television", "microwave", "kettle"],
    5: ["fridge-freezer", "tumble dryer", "washing machine", "dishwasher", "computer", "television", "combination microwave", "kettle", "toaster"],
    11: ["fridge", "fridge-freezer", "washing machine", "dishwasher", "computer", "microwave", "kettle", "router", "hi-fi"],
}
PARTS = [f"plug{k}" for k in range(1, 10)] + ["other"]
MAX_GAP_S = 120    # the dataset holds a reading for up to 2 minutes; a longer silence is missing data
WARMUP = 168       # days of history before the first forecast
REFIT_EVERY = 28   # days between refits
MIN_CAL = 84       # earlier forecast days needed before a range, and so a message, is given
WEEKS = 8          # "usual" = the same weekday over the previous 8 weeks, as in analysis.py
MIN_WEEKS = 4      # a day is explained only if at least 4 of those 8 weekdays were recorded
STILL_W, STILL_H = 1000, 3  # a plug that stays at one unchanged value of 1 kW or more for 3 hours is treated as frozen
SETUP, RANGE_TYPE = "shallow", "scaled"  # what analysis.py chose on the French house (results/facts.json)


# ---------- 1. readings every few seconds -> days ----------
def daily_from_samples(unix, watts):
    """kWh per day and column. Each reading counts until the next one, if that comes within 2 minutes.
    Days follow the file's own clock. Same rule as analysis.py: a day is kept if at least 90% of it was
    recorded, and is then scaled up at its own average rate."""
    unix = np.asarray(unix, dtype=np.int64)
    dt = np.append(np.diff(unix), 0)
    held = (dt > 0) & (dt <= MAX_GAP_S)
    day = pd.to_datetime(unix[held] // 86400 * 86400, unit="s")
    kwh = watts[held].mul(dt[held], axis=0).div(3.6e6).groupby(day).sum()
    coverage = pd.Series(dt[held], index=day).groupby(level=0).sum() / 86400
    kwh = kwh.reindex(pd.date_range(kwh.index.min(), kwh.index.max(), freq="D"))
    coverage = coverage.reindex(kwh.index).fillna(0)
    kept = coverage >= A.MIN_COVERAGE
    kwh.loc[kept] = kwh.loc[kept].div(coverage[kept], axis=0)
    kwh.loc[~kept] = np.nan
    return kwh.assign(coverage=coverage)


def still_hours(unix, watts):
    """Per day: the longest time (hours) a plug stayed at exactly one value of at least STILL_W.
    The dataset stores a reading only when it changes, so a steady small load is normal; a heating
    appliance that does not move by one watt for hours is a plug that stopped reporting."""
    unix, watts = np.asarray(unix, dtype=np.int64), np.asarray(watts)
    day = unix // 86400
    ends = np.flatnonzero((np.diff(watts) != 0) | (np.diff(day) != 0) | (np.diff(unix) > MAX_GAP_S))
    a, b = np.r_[0, ends + 1], np.r_[ends, len(unix) - 1]
    hot = watts[a] >= STILL_W
    hours = pd.Series((unix[b] - unix[a])[hot] / 3600, index=pd.to_datetime(day[a][hot] * 86400, unit="s"))
    return hours.groupby(level=0).max()


def build_daily():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "CLEAN_House*.csv")), key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0]))
    if not files:
        raise SystemExit(f"no CLEAN_House*.csv in {RAW_DIR}. Download them first (README, Reproduce).")
    out = []
    for f in files:
        house = int(re.findall(r"\d+", os.path.basename(f))[0])
        h = hashlib.md5(open(f, "rb").read()).hexdigest()
        if h != MD5.get(house):
            raise SystemExit(f"{f}: md5 {h} differs from the Zenodo file this check was run on")
        df = pd.read_csv(f, usecols=["Unix", "Aggregate"] + [f"Appliance{k}" for k in range(1, 10)] + ["Issues"])
        assert df["Unix"].is_monotonic_increasing
        w = df[["Aggregate"] + [f"Appliance{k}" for k in range(1, 10)]].astype(float)
        w.columns = ["total"] + PARTS[:9]
        w["other"] = w["total"] - w[PARTS[:9]].sum(axis=1)
        w["plugs_above_total"] = (w["other"] < 0) * 3.6e6 / 86400  # so its daily "kWh" is the share of the day
        d = daily_from_samples(df["Unix"].values, w)
        for p in PARTS[:9]:
            d[f"{p}_still_h"] = still_hours(df["Unix"].values, w[p].values).reindex(d.index).fillna(0)
        d.insert(0, "house", house)
        out.append(d)
        print(f"house {house}: {len(df):,} readings, {int(d['total'].notna().sum())} of {len(d)} days kept")
    pd.concat(out).round(4).to_csv(DAILY, index_label="date")


# ---------- 2. forecast and range, using earlier days only ----------
def walk_forward(d):
    X, y = A.features(d.assign(heater_ac=np.nan))
    X = X.drop(columns="heater_ac_lag1")  # the French house's water-heater meter has no counterpart here
    kw, on_change = A.CONFIGS[SETUP]
    assert not on_change
    T = pd.DataFrame({"actual": y, "same_day_last_week": X["lag7"], "last_7_day_average": X["mean7"]})
    T["gradient_boosting"] = np.nan
    for start in range(WARMUP, len(d), REFIT_EVERY):
        seen = y.iloc[:start].notna().values
        m = HistGradientBoostingRegressor(categorical_features=[X.columns.get_loc("weekday")], random_state=A.SEED, **kw)
        m.fit(X.iloc[:start][seen], y.iloc[:start][seen])
        T.iloc[start:start + REFIT_EVERY, T.columns.get_loc("gradient_boosting")] = m.predict(X.iloc[start:start + REFIT_EVERY])
    T["low"], T["high"] = np.nan, np.nan
    scored = (T["actual"].notna() & T["gradient_boosting"].notna()).values
    for i in np.where(T["gradient_boosting"].notna())[0]:
        past = scored[:i]
        if past.sum() >= MIN_CAL:
            q = A.calibrate(RANGE_TYPE, T["actual"].values[:i][past], T["gradient_boosting"].values[:i][past])
            T.iloc[i, [T.columns.get_loc("low"), T.columns.get_loc("high")]] = A.band(RANGE_TYPE, T["gradient_boosting"].iloc[i], q)
    ranged = T["low"].notna() & T["actual"].notna()
    T["flag"] = np.where(ranged & (T["actual"] > T["high"]), "high", np.where(ranged & (T["actual"] < T["low"]), "low", ""))
    return T


# ---------- 3. the message for each flagged day, and the checks on it ----------
def beyond_recent(value, recent, flag):
    """Was today higher (for a high day) or lower (for a low day) than every one of the recent values?"""
    return bool(value > recent.max()) if flag == "high" else bool(value < recent.min())


def explain(d, T, house):
    past = {s: pd.concat([d[s].shift(7 * k) for k in range(1, WEEKS + 1)], axis=1) for s in PARTS + ["total"]}
    usual = {s: past[s].median(axis=1) for s in past}
    rows = []
    for day, r in T[T["flag"] != ""].iterrows():
        diffs = {s: d.at[day, s] - usual[s].at[day] for s in PARTS}
        weekdays = past["total"].loc[day].dropna()
        if any(np.isnan(v) for v in diffs.values()) or len(weekdays) < MIN_WEEKS:
            continue
        sign = 1 if r["flag"] == "high" else -1
        gap = r["actual"] - r["gradient_boosting"]
        key, clear = A.name_part(diffs, r["flag"], gap)
        label = "everything else" if key == "other" else PLUGS.get(house, PARTS)[PARTS.index(key)]
        still = 0.0 if key == "other" else float(d.at[day, f"{key}_still_h"])
        rows.append({
            "house": house, "date": day.date().isoformat(), "weekday": day.day_name(), "flag": r["flag"],
            "actual_kWh": round(r["actual"], 2), "expected_kWh": round(r["gradient_boosting"], 2),
            "usual_weekday_kWh": round(usual["total"].at[day], 2),
            "named": clear, "part": key, "part_label": label,
            "part_kWh": round(d.at[day, key], 2), "part_usual_kWh": round(usual[key].at[day], 2),
            "part_share_of_gap_pct": round(100 * sign * diffs[key] / abs(gap)),
            # the checks
            "part_beyond_last_8_weekdays": beyond_recent(d.at[day, key], past[key].loc[day].dropna(), r["flag"]),
            "part_bigger_than_surprise": bool(sign * diffs[key] > abs(gap)),
            "day_beyond_last_8_weekdays": beyond_recent(r["actual"], weekdays, r["flag"]),
            "day_on_other_side_of_usual": bool(sign * (r["actual"] - usual["total"].at[day]) <= 0),
            "other_kWh": round(d.at[day, "other"], 2), "part_longest_unchanged_h": round(still, 1),
            # the plugs together read more than the whole home that day, or the named plug was frozen
            "reading_cannot_be_right": bool(d.at[day, "other"] < 0 or still >= STILL_H),
        })
    return pd.DataFrame(rows)


def shares(E):
    """The counts behind every sentence in the README, for one set of messages."""
    N = E[E["named"]]
    stood_out = (E["part"] != "other") & E["named"] & E["part_beyond_last_8_weekdays"]
    pct = lambda a, b: round(float(100 * a / b), 1) if b else None
    return {
        "messages": int(len(E)), "high": int((E["flag"] == "high").sum()), "low": int((E["flag"] == "low").sum()),
        "no_part_named_pct": pct(len(E) - len(N), len(E)),
        "named": int(len(N)),
        "named_part_is_everything_else_pct": pct((N["part"] == "other").sum(), len(N)),
        "named_part_beyond_its_last_8_weekdays_pct": pct(N["part_beyond_last_8_weekdays"].sum(), len(N)),
        "named_part_bigger_than_the_surprise_pct": pct(N["part_bigger_than_surprise"].sum(), len(N)),
        "day_inside_its_last_8_weekdays_pct": pct((~E["day_beyond_last_8_weekdays"]).sum(), len(E)),
        "day_on_other_side_of_usual_weekday_pct": pct(E["day_on_other_side_of_usual"].sum(), len(E)),
        # a message a family can act on: names one of their own appliances, and that appliance really stood out
        "names_an_appliance_that_stood_out_pct": pct(stood_out.sum(), len(E)),
        "rests_on_a_reading_that_cannot_be_right_pct": pct(E["reading_cannot_be_right"].sum(), len(E)),
        "names_an_appliance_that_stood_out_and_reading_is_possible_pct": pct((stood_out & ~E["reading_cannot_be_right"]).sum(), len(E)),
    }


def week_block_ci(E, rng, shares=shares):
    """95% intervals for shares(E), resampling whole home-weeks so that neighbouring days stay together."""
    weeks = E["house"].astype(str) + "/" + pd.to_datetime(E["date"]).dt.to_period("W").astype(str)
    groups = [g for _, g in E.groupby(weeks)]
    draws = [shares(pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])) for _ in range(2000)]
    out = {}
    for k in draws[0]:
        if k.endswith("_pct"):
            v = [x[k] for x in draws if x[k] is not None]
            out[k] = [round(float(x), 1) for x in np.percentile(v, [2.5, 97.5])]
    return out


def main():
    daily = pd.read_csv(DAILY, index_col="date", parse_dates=True)
    rng = np.random.default_rng(A.SEED)
    homes, messages = {}, []
    for house, d in daily.groupby("house"):
        d = d.asfreq("D")
        T = walk_forward(d)
        E = explain(d, T, house)
        messages.append(E)
        ranged = T["low"].notna() & T["actual"].notna()
        C = T[ranged].dropna(subset=["same_day_last_week", "last_7_day_average"])
        err = {m: (C[m] - C["actual"]).abs().values for m in A.MODELS}
        homes[str(house)] = {
            "solar_on_the_meter": bool(house in SOLAR),
            "first_day": d.index.min().date().isoformat(), "last_day": d.index.max().date().isoformat(),
            "days_kept": int(d["total"].notna().sum()), "days_dropped": int(d["total"].isna().sum()),
            "mean_daily_kWh": round(float(d["total"].mean()), 1),
            "plugs_share_of_use_pct": round(float(100 * d[PARTS[:9]].sum().sum() / d["total"].sum()), 1),
            "days_with_a_range": int(ranged.sum()),
            "range_coverage_pct": round(float(100 * ((T["actual"] >= T["low"]) & (T["actual"] <= T["high"]))[ranged].mean()), 1),
            "flagged_days": int((T["flag"] != "").sum()),
            "messages_per_30_days": round(float(30 * (T["flag"] != "").sum() / ranged.sum()), 1),
            "MAE_kWh": {m: round(float(err[m].mean()), 2) for m in A.MODELS}, "scored_days": int(len(C)),
            "gb_minus_7day_ci95": A.block_bootstrap_diff(err["gradient_boosting"], err["last_7_day_average"], C.index, rng),
            **shares(E),
        }
    all_messages = pd.concat(messages)
    all_messages.to_csv(os.path.join(A.RES, "message_check_days.csv"), index=False)
    main_set = all_messages[~all_messages["house"].isin(SOLAR)]
    out = {
        "data": "REFIT cleaned (Murray, Stankovic & Stankovic 2017, CC BY 4.0), the six houses on Zenodo record 5063428",
        "settings_from_the_French_house": {"setup": SETUP, "range_type": RANGE_TYPE, "level": A.LEVEL, "naming_share": A.CLEAR_SHARE},
        "walk_forward": {"warmup_days": WARMUP, "refit_every_days": REFIT_EVERY, "min_earlier_forecasts_for_a_range": MIN_CAL},
        "homes_without_solar_on_the_meter": sorted(int(h) for h in main_set["house"].unique()),
        "pooled": shares(main_set), "pooled_ci95": week_block_ci(main_set, rng),
        "high_days_only": shares(main_set[main_set["flag"] == "high"]), "low_days_only": shares(main_set[main_set["flag"] == "low"]),
        "named_parts": main_set[main_set["named"]]["part_label"].value_counts().to_dict(),
        "homes": homes,
    }
    json.dump(out, open(os.path.join(A.RES, "message_check.json"), "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("pooled", "pooled_ci95", "named_parts")}, indent=2))
    print(pd.DataFrame(homes).T[["days_kept", "days_with_a_range", "range_coverage_pct", "messages_per_30_days", "messages", "MAE_kWh"]].to_string())


if __name__ == "__main__":
    if "--from-raw" in sys.argv:
        build_daily()
    main()

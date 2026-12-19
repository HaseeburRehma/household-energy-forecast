"""v2.8 (19 Dec 2026): the v2.7 naming rule, written on the French and English homes, tested on homes in Lahore.

PRECON_PLAN.md was written before any message was computed on PRECON. It fixes the old and the new rule, the
main outcome and the data handling. PRECON: Nadeem & Arshad 2019, 42 homes in Lahore, one reading a minute from
June 2018 to May 2019, CC0 on Open Data Pakistan (one home, House 35, is missing from the archives there).

  python precon_check.py --from-raw   reads data/precon/csv/House*.csv (not in the repo), writes results/precon_daily.csv
  python precon_check.py              reads results/{refit,precon}_daily.csv, writes results/precon_check.{json,csv}
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

import analysis as A
import message_check as M

RAW_DIR = os.path.join(A.HERE, "data", "precon", "csv")
DAILY = os.path.join(A.RES, "precon_daily.csv")
STUCK_MIN = 15       # a whole-home reading unchanged for this many minutes means the meter was not recording
STUCK_KW = 0.00005   # readings carry 0.1 W, so half of that is "unchanged"
BOOT = 4000
TOLERANCE = 0.02     # only for the after-the-fact run: parts may add up to 2% more than the home (meter tolerance)


# ---------- 1. minutes -> days ----------
def run_lengths(unchanged):
    """For each reading, how many readings its unchanged run holds (1 = it moved on both sides)."""
    group = np.cumsum(~unchanged)
    return np.bincount(group)[group]


def daily_from_minutes(df):
    """df: one row a minute, 'total' and parts in kW. Stuck minutes are dropped for every part, then the
    analysis.py rule: a day is kept if 90% was recorded, and is scaled up at its own average rate."""
    stuck = run_lengths(np.r_[False, np.abs(np.diff(df["total"].values)) < STUCK_KW]) >= STUCK_MIN
    day = df.index.normalize()
    coverage = pd.Series(~stuck, index=day).groupby(level=0).sum() / 1440
    kwh = df[~stuck].div(60).groupby(day[~stuck]).sum().reindex(coverage.index)
    kept = coverage >= A.MIN_COVERAGE
    kwh.loc[kept] = kwh.loc[kept].div(coverage[kept], axis=0)
    kwh.loc[~kept] = np.nan
    for p in [c for c in df.columns if c not in ("total", "other")]:
        v = df[p].values
        run = run_lengths(np.r_[False, (np.diff(v) == 0) & (np.diff(day.values).astype(int) == 0)])
        kwh[f"{p}_still_h"] = pd.Series(np.where((v >= M.STILL_W / 1000) & ~stuck, run / 60, 0), index=day).groupby(level=0).max()
    return kwh.assign(coverage=coverage, stuck_min=pd.Series(stuck, index=day).groupby(level=0).sum())


def build_daily():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "House*.csv")), key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0]))
    if not files:
        raise SystemExit(f"no House*.csv in {RAW_DIR}. Download and unpack them first (README, Reproduce).")
    out = []
    for f in files:
        df = pd.read_csv(f)
        df.index = pd.to_datetime(df.pop("Date_Time"))
        assert (np.diff(df.index.values) == np.timedelta64(60, "s")).all()
        df = df.rename(columns=lambda c: re.sub(r"_kW", "", c)).rename(columns={"Usage": "total"}).astype(float)
        df = df.drop(columns=[c for c in df if c.startswith("Non_UPS")])  # = everything not on the UPS, so "everything else"
        df["other"] = df["total"] - df.drop(columns="total").sum(axis=1)
        d = daily_from_minutes(df)
        d.insert(0, "house", int(re.findall(r"\d+", os.path.basename(f))[0]))
        out.append(d)
    pd.concat(out).round(4).to_csv(DAILY, index_label="date")


# ---------- 2. the two naming rules on the same flagged days ----------
def parts_of(d):
    """Metered parts of this home (they have a _still_h column) and 'other'."""
    return [c[:-8] for c in d.columns if c.endswith("_still_h") and d[c[:-8]].notna().any()] + ["other"]


def messages(d, T, house, tolerance=0.0):
    parts = parts_of(d)
    past = {s: pd.concat([d[s].shift(7 * k) for k in range(1, M.WEEKS + 1)], axis=1) for s in parts + ["total"]}
    usual = {s: past[s].median(axis=1) for s in past}
    rows = []
    for day, r in T[T["flag"] != ""].iterrows():
        diffs = {s: d.at[day, s] - usual[s].at[day] for s in parts}
        weekdays = past["total"].loc[day].dropna()
        if any(np.isnan(v) for v in diffs.values()) or len(weekdays) < M.MIN_WEEKS:
            continue
        gap = r["actual"] - r["gradient_boosting"]

        def facts(key):
            still = 0.0 if key == "other" else d.at[day, f"{key}_still_h"]
            return {"stood_out": M.beyond_recent(d.at[day, key], past[key].loc[day].dropna(), r["flag"]),
                    "possible": not (d.at[day, "other"] < -tolerance * d.at[day, "total"] or still >= M.STILL_H),
                    # neither rule uses this: with the part back at its usual value, is the day inside the range?
                    "explains": bool(r["low"] <= r["actual"] - diffs[key] <= r["high"])}

        old_key, old_named = A.name_part(diffs, r["flag"], gap)
        new_key, new_named = A.name_part({s: v for s, v in diffs.items() if s != "other"}, r["flag"], gap)
        old, new = facts(old_key), facts(new_key)
        new_named = new_named and new["stood_out"] and new["possible"]
        rows.append({
            "house": house, "date": day.date().isoformat(), "weekday": day.day_name(), "flag": r["flag"],
            "actual_kWh": round(r["actual"], 2), "expected_kWh": round(r["gradient_boosting"], 2),
            "low_kWh": round(r["low"], 2), "high_kWh": round(r["high"], 2), "usual_weekday_kWh": round(usual["total"].at[day], 2),
            "day_inside_last_8_weekdays": not M.beyond_recent(r["actual"], weekdays, r["flag"]),
            "old_names": old_key if old_named else "", "old_stood_out": old["stood_out"], "old_possible": old["possible"], "old_explains": old["explains"],
            "new_names": new_key if new_named else "", "new_stood_out": new["stood_out"], "new_possible": new["possible"], "new_explains": new["explains"],
        })
    return pd.DataFrame(rows)


def score(E):
    """Counts for both rules. A part counts as metered when it is not 'everything else'."""
    out = {"messages": int(len(E))}
    for rule in ("old", "new"):
        metered = (E[f"{rule}_names"] != "") & (E[f"{rule}_names"] != "other")
        good = metered & E[f"{rule}_explains"] & E[f"{rule}_possible"]
        out[rule] = {"everything_else": int((E[f"{rule}_names"] == "other").sum()), "no_part": int((E[f"{rule}_names"] == "").sum()),
                     "metered_part": int(metered.sum()), "explains_the_alarm": int(good.sum()),
                     "stood_out_and_possible": int((metered & E[f"{rule}_stood_out"] & E[f"{rule}_possible"]).sum()),
                     "explains_pct_of_named": round(100 * good.sum() / metered.sum(), 1) if metered.any() else None,
                     "explains_pct_of_all": round(100 * good.sum() / len(E), 1) if len(E) else None}
    return out


def intervals(E, units, rng):
    """95% intervals, resampling whole units (homes, or home-weeks when there are too few homes)."""
    groups = [g for _, g in E.groupby(units)]
    draws = []
    for _ in range(BOOT):
        s = score(pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))]))
        o, n = s["old"], s["new"]
        if o["metered_part"] and n["metered_part"]:
            draws.append([o["explains_pct_of_named"], n["explains_pct_of_named"], n["explains_pct_of_named"] - o["explains_pct_of_named"],
                          o["explains_pct_of_all"], n["explains_pct_of_all"], n["explains_pct_of_all"] - o["explains_pct_of_all"]])
    q = np.percentile(np.array(draws), [2.5, 97.5], axis=0).round(1)
    names = ["old_pct_of_named", "new_pct_of_named", "new_minus_old_of_named", "old_pct_of_all", "new_pct_of_all", "new_minus_old_of_all"]
    return {k: [float(q[0, i]), float(q[1, i])] for i, k in enumerate(names)}


def run(daily, rng, tolerance=0.0):
    homes, found = {}, []
    for house, d in daily.groupby("house"):
        d = d.asfreq("D")
        if len(parts_of(d)) < 2:
            homes[str(house)] = {"used": False, "why": "only the whole home is metered"}
            continue
        T = M.walk_forward(d)
        ranged = T["low"].notna() & T["actual"].notna()
        if not ranged.any():
            homes[str(house)] = {"used": False, "why": "too few recorded days for a range", "days_kept": int(d["total"].notna().sum())}
            continue
        found.append(messages(d, T, house, tolerance))
        C = T[ranged].dropna(subset=["last_7_day_average"])
        err = {m: (C[m] - C["actual"]).abs().values for m in ("gradient_boosting", "last_7_day_average")}
        homes[str(house)] = {
            "used": True, "days_kept": int(d["total"].notna().sum()), "days_dropped": int(d["total"].isna().sum()),
            "mean_daily_kWh": round(float(d["total"].mean()), 1), "metered_parts": len(parts_of(d)) - 1,
            "metered_share_pct": round(float(100 * (1 - d["other"].sum() / d["total"].sum())), 1),
            "days_with_a_range": int(ranged.sum()),
            "range_coverage_pct": round(float(100 * ((T["actual"] >= T["low"]) & (T["actual"] <= T["high"]))[ranged].mean()), 1),
            "flagged_days": int((T["flag"] != "").sum()), "messages_per_30_days": round(float(30 * (T["flag"] != "").sum() / ranged.sum()), 1),
            "MAE_kWh": {m: round(float(e.mean()), 2) for m, e in err.items()},
            "gb_minus_7day_ci95": A.block_bootstrap_diff(err["gradient_boosting"], err["last_7_day_average"], C.index, rng),
        }
    return homes, pd.concat([e for e in found if len(e)])


def main():
    rng = np.random.default_rng(A.SEED)
    out = {"plan": "PRECON_PLAN.md"}
    sets = [("REFIT_written_on", M.DAILY, [1, 2, 4, 5])] + ([("PRECON_tested_on", DAILY, None)] if "--refit-only" not in sys.argv else [])
    kept = []
    for name, path, only in sets:
        daily = pd.read_csv(path, index_col="date", parse_dates=True)
        homes, E = run(daily if only is None else daily[daily["house"].isin(only)], rng)
        units = E["house"].astype(str) if only is None else E["house"].astype(str) + "/" + pd.to_datetime(E["date"]).dt.to_period("W").astype(str)
        out[name] = {**score(E), "day_inside_last_8_weekdays": int(E["day_inside_last_8_weekdays"].sum()), "ci95": intervals(E, units, rng), "homes": homes}
        kept.append(E.assign(data=name))
        if only is None:
            # Not in the plan: found after the result, in House 8, whose parts add up to about 0.5% more than its main meter.
            _, E2 = run(daily, rng, TOLERANCE)
            out["PRECON_after_the_fact_2pct_tolerance"] = {**score(E2), "ci95": intervals(E2, E2["house"].astype(str), rng)}
            print("after the fact, 2% tolerance", json.dumps(out["PRECON_after_the_fact_2pct_tolerance"], indent=1))
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "homes"}, indent=1))
    if "--refit-only" not in sys.argv:
        pd.concat(kept).to_csv(os.path.join(A.RES, "precon_check_days.csv"), index=False)
        json.dump(out, open(os.path.join(A.RES, "precon_check.json"), "w"), indent=2)


if __name__ == "__main__":
    if "--from-raw" in sys.argv:
        build_daily()
    main()

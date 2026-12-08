"""Extra checks added after the second review (8 Dec 2026). They don't change any result of analysis.py.

1. Stronger baselines on the same 2010 days: weekly Holt-Winters (tuned on 2009), ridge regression on the same
   features, and gradient boosting without the time-of-year features.
2. Does a flag catch a real event, and is the right part named? Known extra use is added to real 2010 days:
   one-day events in the laundry room or kitchen, and 30-day lasting rises on the water heater.
3. Is each month's range coverage below 90% by more than chance? (binomial probability)
4. Smaller review points: how firm the 2009 choice of range type was, whether the flags depend on the model,
   what the low flags look like, and how often the named part's change exceeds the whole miss.

Output: results/checks.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

import analysis as A

RNG_SEED = 0


def holt_winters(y, alpha, gamma):
    """Additive level + weekly season, one-step-ahead; missing days keep the last state."""
    v = y.to_numpy(float)
    level = np.nanmean(v[:28])
    season = np.array([np.nanmean(v[i:28:7]) - level for i in range(7)])
    pred = np.full(len(v), np.nan)
    for t in range(len(v)):
        s = season[t % 7]
        pred[t] = level + s
        if np.isnan(v[t]):
            continue
        new_level = alpha * (v[t] - s) + (1 - alpha) * level
        season[t % 7] = gamma * (v[t] - new_level) + (1 - gamma) * s
        level = new_level
    return pd.Series(pred, index=y.index)


def one_hot(X):
    Z = X.drop(columns=["weekday"]).copy()
    for d in range(7):
        Z[f"wd{d}"] = (X["weekday"] == d).astype(float)
    return Z


def main():
    if not os.path.exists(os.path.join(A.RES, "validation_2009.csv")):
        raise SystemExit("results/ is missing: run analysis.py first.")
    out = {"note": "added after review; analysis.py results unchanged"}
    daily, _ = A.load_daily()
    X, y = A.features(daily)
    train = (X.index < A.TEST_START) & y.notna()
    test = (X.index >= A.TEST_START) & y.notna()
    fit_part, val = train & (X.index < A.VAL_START), train & (X.index >= A.VAL_START)
    setup = pd.read_csv(os.path.join(A.RES, "validation_2009.csv")).sort_values("val_MAE_kWh")["setup"].iloc[0]

    # ---- 1. baselines ----
    gb = A.Model(setup).fit(X[train], y[train])
    T = pd.DataFrame({"actual": y[test], "gb": gb.predict(X[test]), "lag7": X.loc[test, "lag7"],
                      "mean7": X.loc[test, "mean7"]})
    best = min(((float((holt_winters(y, a, g) - y)[val].abs().mean()), a, g)
                for a in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4] for g in [0.02, 0.05, 0.1, 0.2]))
    T["holt_winters"] = holt_winters(y, best[1], best[2])[test]
    Ztr = one_hot(X[train]).dropna()
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(Ztr, y[Ztr.index])
    Zte = one_hot(X[test])
    ok = Zte.notna().all(axis=1)
    T["ridge"] = np.nan
    T.loc[ok[ok].index, "ridge"] = ridge.predict(Zte[ok])
    cols = [c for c in X.columns if c not in ("season_sin", "season_cos")]
    kw = A.CONFIGS[setup][0]
    m = HistGradientBoostingRegressor(categorical_features=[cols.index("weekday")], random_state=A.SEED, **kw)
    T["gb_no_time_of_year"] = m.fit(X.loc[train, cols], y[train]).predict(X.loc[test, cols])
    C = T.dropna()
    eg = (C.gb - C.actual).abs().values
    rng = np.random.default_rng(RNG_SEED)
    out["baselines"] = {"days": int(len(C)), "holt_winters_params_2009": {"alpha": best[1], "gamma": best[2]}}
    for c in ["lag7", "mean7", "holt_winters", "ridge", "gb_no_time_of_year", "gb"]:
        e = (C[c] - C.actual).abs().values
        row = {"MAE_kWh": round(float(e.mean()), 2)}
        if c != "gb":
            row["gb_minus_this"] = round(float(eg.mean() - e.mean()), 2)
            row["gb_minus_this_ci95"] = A.block_bootstrap_diff(eg, e, C.index, rng)
        out["baselines"][c] = row

    # ---- 2. injected events (same frozen model and range as analysis.py) ----
    mv = A.Model(setup).fit(X[fit_part], y[fit_part])
    kind = json.load(open(os.path.join(A.RES, "facts.json")))["range_type"]
    q = A.calibrate(kind, y[val].values, mv.predict(X[val]))

    def flags(d):
        Xd, yd = A.features(d)
        p = gb.predict(Xd[test])
        lo, hi = A.band(kind, p, q)
        a = yd[test].values
        return pd.Series(np.where(a > hi, "high", np.where(a < lo, "low", "")), index=Xd.index[test]), \
            pd.Series(p, index=Xd.index[test])

    base, _ = flags(daily)
    out["events"] = {"normal_days_flagged_high_pct": round(float((base == "high").mean() * 100), 1)}
    usual = lambda d, s: pd.concat([d[s].shift(7 * k) for k in range(1, 9)], axis=1).median(axis=1)
    candidates = base[base == ""].index
    rng = np.random.default_rng(RNG_SEED)
    one_day = {}
    for part in ("laundry", "kitchen"):
        for extra in (3, 6, 10):
            caught = named = 0
            days = rng.choice(candidates, 40, replace=False)
            for day in days:
                d = daily.copy()
                d.loc[day, ["total", part]] += extra
                f, p = flags(d)
                if f[day] == "high":
                    caught += 1
                    diffs = {s: d.at[day, s] - usual(d, s).at[day] for s in A.SUBS}
                    key = max(diffs, key=diffs.get)
                    named += key == part and diffs[key] >= A.CLEAR_SHARE * abs(d.at[day, "total"] - p[day])
            one_day[f"{part}_+{extra}kWh"] = {"days": 40, "flagged": caught, "right_part_named": int(named)}
    out["events"]["one_day"] = one_day
    lasting = {}
    for extra in (3, 5, 8):
        rates = []
        for start in pd.date_range("2010-01-20", "2010-10-20", freq="15D"):
            d = daily.copy()
            w = (d.index >= start) & (d.index < start + pd.Timedelta(days=30))
            d.loc[w, ["total", "heater_ac"]] += extra
            f, _ = flags(d)
            later = f[(f.index >= start + pd.Timedelta(days=7)) & (f.index < start + pd.Timedelta(days=30))]
            rates.append((later == "high").mean())
        lasting[f"water_heater_+{extra}kWh_per_day_30_days"] = {
            "starts": len(rates), "days_8_to_30_flagged_high_pct": round(float(np.mean(rates) * 100), 1)}
    out["events"]["lasting"] = lasting

    # ---- 3. monthly coverage vs chance ----
    cov = json.load(open(os.path.join(A.RES, "range_coverage.json")))[kind]["by_month_pct"]
    T2 = pd.read_csv(os.path.join(A.RES, "test_predictions.csv"), parse_dates=["date"])
    n_by_month = T2.dropna(subset=["actual"]).groupby(T2.date.dt.month).size()
    out["monthly_coverage_vs_chance"] = {}
    for mo, pct in cov.items():
        n = int(n_by_month[int(mo)])
        hits = round(pct / 100 * n)
        out["monthly_coverage_vs_chance"][mo] = {"days": n, "covered_pct": pct,
                                                  "p_this_low_if_true_90pct": round(float(stats.binom.cdf(hits, n, A.LEVEL)), 3)}
    # ---- 4. smaller review points ----
    rev = {}
    pv = mv.predict(X[val])
    yv, iv = y[val].values, X.index[val]
    weeks = iv.to_period("W")
    groups = [np.where(weeks == w)[0] for w in weeks.unique()]
    rng = np.random.default_rng(RNG_SEED)
    wins = 0
    for _ in range(1000):
        take = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        wins += A.monthly_gap("scaled", yv[take], pv[take], iv[take]) < A.monthly_gap("fixed", yv[take], pv[take], iv[take])
    rev["range_type_scaled_wins_pct_of_2009_week_resamples"] = round(wins / 10, 1)
    # Same range method around the 7-day average instead of the model: which days get flagged?
    m7v = X.loc[val, "mean7"].values
    ok = ~np.isnan(m7v)
    q7 = A.calibrate(kind, yv[ok], m7v[ok])
    lo7, hi7 = A.band(kind, T2.set_index("date").loc[base.index, "last_7_day_average"].values, q7)
    a = T2.set_index("date").loc[base.index, "actual"].values
    f7 = pd.Series(np.where(a > hi7, "high", np.where(a < lo7, "low", "")), index=base.index)
    rev["flags_model"] = int((base != "").sum())
    rev["flags_7_day_average"] = int((f7 != "").sum())
    rev["flags_shared"] = int(((base != "") & (f7 != "")).sum())
    U = pd.read_csv(os.path.join(A.RES, "unusual_days.csv"))
    low = U[U.flag == "low"]
    rev["low_flags"] = int(len(low))
    rev["low_flags_with_no_kitchen_use"] = int((low.kitchen_kWh < 0.05).sum())
    rev["flags_named_part_change_above_whole_miss"] = int((U.part_share_of_gap_pct > 100).sum())
    rev["largest_part_share_of_miss_pct"] = int(U.part_share_of_gap_pct.max())
    out["review_points"] = rev
    json.dump(out, open(os.path.join(A.RES, "checks.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

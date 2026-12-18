"""Next-day household electricity forecast, a calibrated expected range, and unusual days explained by sub-meter.

Reads data/household_power_consumption.txt (UCI dataset 235), writes results/*.csv|json and report/fig_*.svg.
Every number in the report is read from results/, so the report can be rebuilt from scratch.

Time rule: a forecast for day d is made at midnight, from data up to the end of day d-1.
Split: fit on Dec 2006 - Dec 2008, choose and calibrate on 2009, refit on Dec 2006 - Dec 2009, score on 2010
(the 2010 test year was opened more than once during development; see the report's limitations).
"""
import hashlib
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "household_power_consumption.txt")
RAW_SHA256 = "4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7"
RES = os.path.join(HERE, "results")
REP = os.path.join(HERE, "report")
VAL_START, TEST_START = "2009-01-01", "2010-01-01"
MIN_COVERAGE = 0.9  # a day is used only if at least 90% of its minutes were recorded
LEVEL = 0.90  # nominal coverage of the expected range
SEED = 0
BOOT = 5000
CLEAR_SHARE = 0.3  # a part "explains" a flagged day only if it moved by at least 30% of the forecast miss

# Palette: validated with the dataviz validator (light surface #fcfcfb, worst adjacent CVD dE 24.7).
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, VIOLET, BAND, NEUTRAL = "#2a78d6", "#eb6834", "#6250d6", "#cde2fb", "#b9b8b1"
SUBS = {"kitchen": "Kitchen", "laundry": "Laundry room", "heater_ac": "Water heater + air con", "other": "Everything else"}
MODELS = {"same_day_last_week": "Same weekday last week", "last_7_day_average": "Average of the last 7 days",
          "gradient_boosting": "Gradient boosting"}

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9,
                     "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "svg.fonttype": "none",
                     "svg.hashsalt": "household-energy"})  # same SVG bytes on every run


# ---------- 1. minutes -> days ----------
def load_daily():
    if not os.path.exists(RAW):
        raise SystemExit(f"{RAW} not found. Download and unzip the UCI file first (README, Reproduce).")
    h = hashlib.sha256(open(RAW, "rb").read()).hexdigest()
    if h != RAW_SHA256:
        raise SystemExit(f"data file checksum {h} differs from the one this analysis was run on")
    df = pd.read_csv(RAW, sep=";", na_values="?", low_memory=False)
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    assert ts.is_monotonic_increasing and not ts.duplicated().any()
    df = df.drop(columns=["Date", "Time"]).set_index(ts).astype(float)
    # Global_active_power is a 1-minute average in kW, so kWh per minute = kW / 60.
    # The sub-meters are already energy, in Wh per minute (UCI dataset description).
    m = pd.DataFrame(index=df.index)
    m["total"] = df["Global_active_power"] / 60
    m["kitchen"] = df["Sub_metering_1"] / 1000
    m["laundry"] = df["Sub_metering_2"] / 1000
    m["heater_ac"] = df["Sub_metering_3"] / 1000
    m["other"] = m["total"] - m["kitchen"] - m["laundry"] - m["heater_ac"]
    present = m["total"].notna().resample("D").sum()
    rows = m["total"].resample("D").size()
    coverage = present / 1440  # the logger keeps one clock all year, so every full day has 1440 rows
    daily = m.resample("D").sum(min_count=1)
    # Kept days that miss a few minutes are scaled up at that day's own average rate, so they aren't understated.
    kept = coverage >= MIN_COVERAGE
    daily.loc[kept] = daily.loc[kept].mul(1 / coverage[kept], axis=0)
    daily.loc[~kept] = np.nan
    daily["coverage"] = coverage
    first, last = rows[rows == 1440].index.min(), rows[rows == 1440].index.max()  # the file starts and ends mid-day
    daily = daily.loc[first:last]
    info = {"minutes_in_file": int(len(df)), "minutes_missing": int(df["Global_active_power"].isna().sum()),
            "negative_other_minutes": int((m["other"] < 0).sum()), "worst_negative_other_Wh": round(float(m["other"].min() * 1000), 1),
            "days_scaled_for_missing_minutes": int((kept & (coverage < 1)).loc[first:last].sum()),
            "max_scale_pct": round(float((1 / coverage[kept & (coverage < 1)].min() - 1) * 100), 1)}
    return daily, info


# ---------- 2. features known at midnight ----------
def features(daily):
    y = daily["total"]
    X = pd.DataFrame(index=daily.index)
    X["lag1"] = y.shift(1)
    X["lag2"] = y.shift(2)
    X["lag7"] = y.shift(7)
    X["lag14"] = y.shift(14)
    X["mean7"] = y.shift(1).rolling(7, min_periods=5).mean()
    X["mean28"] = y.shift(1).rolling(28, min_periods=20).mean()
    X["heater_ac_lag1"] = daily["heater_ac"].shift(1)
    X["weekday"] = daily.index.day_of_week
    doy = daily.index.day_of_year
    X["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return X, y


CONFIGS = {
    # name: (model settings, predict the change from the 7-day average instead of the level)
    "deep": (dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0), False),
    "shallow": (dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=1.0), False),
    "shallow_on_change": (dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=1.0), True),
}


class Model:
    def __init__(self, name):
        kw, self.on_change = CONFIGS[name]
        self.m = HistGradientBoostingRegressor(categorical_features=[7], random_state=SEED, **kw)

    def fit(self, X, y):
        ok = y.notna() & (X["mean7"].notna() if self.on_change else True)
        self.m.fit(X[ok], (y - X["mean7"])[ok] if self.on_change else y[ok])
        return self

    def predict(self, X):
        p = self.m.predict(X)
        return p + X["mean7"].values if self.on_change else p


# ---------- 3. expected range (split-conformal) ----------
# "fixed": forecast + a constant kWh band. "scaled": forecast x a constant % band, so the band
# widens in winter when use is high and more variable. Both are calibrated on 2009 errors only.
def band(kind, pred, q):
    return (pred + q[0], pred + q[1]) if kind == "fixed" else (pred * (1 + q[0]), pred * (1 + q[1]))


def calibrate(kind, y, p):
    r = (y - p) if kind == "fixed" else (y - p) / p
    a = (1 - LEVEL) / 2
    return np.quantile(r, [a, 1 - a])


def monthly_gap(kind, y, p, idx):
    """Choose the range type on 2009 alone: calibrate on odd ISO weeks, test on even ones and vice versa,
    and measure how far monthly coverage strays from 90%."""
    wk = idx.isocalendar().week.values % 2
    hit = np.zeros(len(y), bool)
    for f in (0, 1):
        q = calibrate(kind, y[wk != f], p[wk != f])
        lo, hi = band(kind, p[wk == f], q)
        hit[wk == f] = (y[wk == f] >= lo) & (y[wk == f] <= hi)
    by_month = pd.Series(hit, index=idx).groupby(idx.month).mean()
    return float(np.abs(by_month - LEVEL).mean())


def metrics(name, actual, pred):
    e = pred - actual
    return {"model": name, "days": int(len(e)), "MAE_kWh": round(float(e.abs().mean()), 2),
            "RMSE_kWh": round(float(np.sqrt((e ** 2).mean())), 2),
            "MAPE_pct": round(float((e.abs() / actual).mean() * 100), 1),
            "bias_kWh": round(float(e.mean()), 2)}


def block_bootstrap_diff(a, b, idx, rng):
    """95% interval for mean(a) - mean(b), resampling whole weeks so that neighbouring days stay together."""
    weeks = idx.to_period("W")
    groups = [np.where(weeks == w)[0] for w in weeks.unique()]
    out = np.empty(BOOT)
    for i in range(BOOT):
        take = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out[i] = a[take].mean() - b[take].mean()
    return [round(float(x), 2) for x in np.percentile(out, [2.5, 97.5])]


def name_part(diffs, flag, gap):
    """The part that moved most in the flag's direction, and whether to name it in the message.
    A part is named only if its own change covers a real share of the surprise; otherwise nothing stands out."""
    sign = 1 if flag == "high" else -1
    key = max(diffs, key=lambda s: sign * diffs[s])
    return key, bool(sign * diffs[key] >= CLEAR_SHARE * abs(gap))


def main():
    os.makedirs(RES, exist_ok=True)
    os.makedirs(REP, exist_ok=True)
    rng = np.random.default_rng(SEED)
    daily, info = load_daily()
    X, y = features(daily)

    train = (X.index < TEST_START) & y.notna()
    test = (X.index >= TEST_START) & y.notna()
    fit_part, val = train & (X.index < VAL_START), train & (X.index >= VAL_START)

    # Model choice: 2009 only.
    val_rows = []
    for name in CONFIGS:
        pv = Model(name).fit(X[fit_part], y[fit_part]).predict(X[val])
        ok = ~np.isnan(pv)
        val_rows.append({"setup": name, "val_MAE_kWh": round(float(np.abs(pv[ok] - y[val].values[ok]).mean()), 3)})
    best = min(val_rows, key=lambda r: r["val_MAE_kWh"])["setup"]

    # Range choice and calibration: 2009 only.
    pv = Model(best).fit(X[fit_part], y[fit_part]).predict(X[val])
    yv, iv = y[val].values, X.index[val]
    gaps = {k: round(monthly_gap(k, yv, pv, iv), 3) for k in ("fixed", "scaled")}
    kind = min(gaps, key=gaps.get)
    q = {k: calibrate(k, yv, pv) for k in ("fixed", "scaled")}
    pd.DataFrame(val_rows).assign(range_type_monthly_gap=str(gaps)).to_csv(os.path.join(RES, "validation_2009.csv"), index=False)

    point = Model(best).fit(X[train], y[train])
    T = pd.DataFrame(index=X.index[test])
    T["actual"] = y[test]
    T["same_day_last_week"] = X.loc[test, "lag7"]
    T["last_7_day_average"] = X.loc[test, "mean7"]
    T["gradient_boosting"] = point.predict(X[test])
    for k in ("fixed", "scaled"):
        T[f"{k}_low"], T[f"{k}_high"] = band(k, T["gradient_boosting"], q[k])
    T["low"], T["high"] = T[f"{kind}_low"], T[f"{kind}_high"]
    T["flag"] = np.where(T["actual"] > T["high"], "high", np.where(T["actual"] < T["low"], "low", ""))

    # ---- accuracy, all models on the same days ----
    C = T.dropna(subset=["same_day_last_week", "last_7_day_average"])
    rows = [metrics(m, C["actual"], C[m]) for m in MODELS]
    err = {m: (C[m] - C["actual"]).abs().values for m in MODELS}
    for r in rows:
        r["MAE_vs_last_week_pct"] = round((r["MAE_kWh"] / rows[0]["MAE_kWh"] - 1) * 100, 1)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "metrics.csv"), index=False)
    gains = {"gb_minus_last_week": round(float(err["gradient_boosting"].mean() - err["same_day_last_week"].mean()), 2),
             "gb_minus_last_week_ci95": block_bootstrap_diff(err["gradient_boosting"], err["same_day_last_week"], C.index, rng),
             "gb_minus_7day": round(float(err["gradient_boosting"].mean() - err["last_7_day_average"].mean()), 2),
             "gb_minus_7day_ci95": block_bootstrap_diff(err["gradient_boosting"], err["last_7_day_average"], C.index, rng)}
    monthly = pd.DataFrame({m: (C[m] - C["actual"]).abs() for m in MODELS}).groupby(C.index.month).mean().round(2)
    monthly.index.name = "month"
    monthly.to_csv(os.path.join(RES, "monthly_mae.csv"))

    cover = {}
    for k in ("fixed", "scaled"):
        hit = (T["actual"] >= T[f"{k}_low"]) & (T["actual"] <= T[f"{k}_high"])
        cover[k] = {"overall_pct": round(float(hit.mean() * 100), 1),
                    "by_month_pct": {int(mo): round(float(v * 100), 1) for mo, v in hit.groupby(T.index.month).mean().items()}}
    json.dump(cover, open(os.path.join(RES, "range_coverage.json"), "w"), indent=2)

    # ---- explain each flagged day by sub-meter ----
    # "Usual" = median of the same weekday over the previous 8 weeks, so nothing after midnight is used.
    usual = {s: pd.concat([daily[s].shift(7 * k) for k in range(1, 9)], axis=1).median(axis=1) for s in SUBS}
    expl = []
    for d, r in T[T["flag"] != ""].iterrows():
        diffs = {s: daily.at[d, s] - usual[s].at[d] for s in SUBS}
        if any(np.isnan(v) for v in diffs.values()):
            continue
        sign = 1 if r["flag"] == "high" else -1
        moved = sum(v for v in diffs.values() if sign * v > 0)  # total change in the flag's direction
        gap = r["actual"] - r["gradient_boosting"]
        key, clear = name_part(diffs, r["flag"], gap)
        expl.append({"date": d.date().isoformat(), "weekday": d.day_name(), "flag": r["flag"],
                     "actual_kWh": round(r["actual"], 1), "expected_kWh": round(r["gradient_boosting"], 1),
                     "range_low": round(r["low"], 1), "range_high": round(r["high"], 1),
                     "main_part": key if clear else "none", "part_change_kWh": round(diffs[key], 1),
                     "part_share_of_gap_pct": round(100 * sign * diffs[key] / abs(gap)),
                     **{f"{s}_kWh": round(daily.at[d, s], 1) for s in SUBS},
                     **{f"{s}_usual_kWh": round(usual[s].at[d], 1) for s in SUBS}})
    pd.DataFrame(expl).to_csv(os.path.join(RES, "unusual_days.csv"), index=False)
    T.round(2).to_csv(os.path.join(RES, "test_predictions.csv"), index_label="date")

    Xi = X[test].dropna(subset=["mean7"])
    imp = permutation_importance_mae(point, Xi, y[Xi.index], rng)
    pd.Series(imp).round(2).to_csv(os.path.join(RES, "feature_importance.csv"), header=["MAE_increase_kWh"], index_label="feature")

    share = daily.loc[daily.index < TEST_START, list(SUBS)].sum()
    facts = {
        **info,
        "days_total": int(len(daily)), "days_dropped_low_coverage": int(daily["total"].isna().sum()),
        "first_day": daily.index.min().date().isoformat(), "last_day": daily.index.max().date().isoformat(),
        "train_days": int(train.sum()), "test_days": int(test.sum()), "scored_days": int(len(C)),
        "chosen_setup": best, "range_type": kind, "range_type_monthly_gap_2009": gaps,
        "range_fixed_kWh": [round(float(v), 2) for v in q["fixed"]],
        "range_scaled_pct": [round(float(v) * 100, 1) for v in q["scaled"]],
        "coverage_pct": cover[kind]["overall_pct"],
        "flag_high": int((T["flag"] == "high").sum()), "flag_low": int((T["flag"] == "low").sum()),
        "flags_with_clear_part": int(sum(e["main_part"] != "none" for e in expl)), "flags_explained": len(expl),
        "mean_daily_kWh_train": round(float(y[train].mean()), 1),
        "share_pct_train": {s: round(float(share[s] / share.sum() * 100), 1) for s in SUBS},
        **gains,
    }
    json.dump(facts, open(os.path.join(RES, "facts.json"), "w"), indent=2)

    pick = pick_example(expl)
    json.dump(pick, open(os.path.join(RES, "resident_example.json"), "w"), indent=2)
    plot_forecast(T, kind, expl)
    plot_accuracy(monthly, cover)
    plot_resident(T, pick)
    print(json.dumps(facts, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))


def permutation_importance_mae(model, X, y, rng, reps=10):
    base = np.abs(model.predict(X) - y).mean()
    groups = {"time of year": ["season_sin", "season_cos"]}  # the two seasonal terms are one idea; shuffle them together
    cols = [c for c in X.columns if c not in sum(groups.values(), [])]
    out = {}
    for name, cs in [(c, [c]) for c in cols] + list(groups.items()):
        inc = []
        for _ in range(reps):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            for c in cs:
                Xp[c] = Xp[c].values[perm]
            inc.append(np.abs(model.predict(Xp) - y).mean() - base)
        out[name] = float(np.mean(inc))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def pick_example(expl):
    high = [e for e in expl if e["flag"] == "high" and e["main_part"] != "none"]
    pool = high or expl
    return max(pool, key=lambda e: abs(e["actual_kWh"] - e["expected_kWh"])) if pool else None


# ---------- figures ----------
def style(ax, grid="y"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def title(fig, text, sub):
    fig.text(0.01, 0.985, text, fontsize=11, color=INK, weight="bold", va="top")
    fig.text(0.01, 0.92, sub, fontsize=8.5, color=INK2, va="top")


def plot_forecast(T, kind, expl):
    fig, ax = plt.subplots(figsize=(10, 3.9), dpi=150)
    ax.fill_between(T.index, T["low"], T["high"], color=BAND, linewidth=0, label=f"Expected range ({LEVEL:.0%})")
    ax.plot(T.index, T["actual"], color=INK, linewidth=0.9, label="Actual use")
    ax.plot(T.index, T["gradient_boosting"], color=BLUE, linewidth=2, label="Forecast (made at midnight)")
    for f, c, mk in (("high", ORANGE, "^"), ("low", VIOLET, "v")):
        s = T[T["flag"] == f]
        ax.scatter(s.index, s["actual"], color=c, marker=mk, s=46, zorder=4, edgecolor=SURFACE, linewidth=1.5,
                   label=f"Unusually {f} ({len(s)} days)")
    notes = [("2010-01-01", "New Year"), ("2010-08-10", "August: much lower use (likely a holiday)")]
    for d, t in notes:
        d = pd.Timestamp(d)
        if d in T.index:
            ax.annotate(t, xy=(d, T.at[d, "actual"]), xytext=(0, -26), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
    ax.set_ylabel("kWh per day", color=INK2, fontsize=8.5)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.02), handlelength=1.6, columnspacing=1.4)
    title(fig, "Daily electricity use in the 2010 test year",
          f"Forecast for each day made at midnight from the meter's history; the band is the {kind} {LEVEL:.0%} range calibrated on 2009")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.8, bottom=0.08)
    fig.savefig(os.path.join(REP, "fig_forecast_2010.svg"), metadata={"Date": None})
    plt.close(fig)


def plot_accuracy(monthly, cover):
    months = [pd.Timestamp(2010, m, 1).strftime("%b") for m in monthly.index]
    x = np.arange(len(months))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), dpi=150)
    for m, c in (("same_day_last_week", VIOLET), ("last_7_day_average", ORANGE), ("gradient_boosting", BLUE)):
        a1.plot(x, monthly[m], color=c, linewidth=2 if m == "gradient_boosting" else 1.4, marker="o", markersize=4,
                markeredgecolor=SURFACE, label=MODELS[m])
    a1.set_xticks(x, months)
    a1.set_ylim(0, None)
    a1.set_ylabel("Average error, kWh per day", color=INK2, fontsize=8.5)
    a1.set_title("Forecast error by month (lower is better)", loc="left", fontsize=9.5, color=INK, pad=24)
    a1.legend(frameon=False, fontsize=7.8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13), handlelength=1.4)
    style(a1)
    w = 0.38
    for i, (k, c, lab) in enumerate((("fixed", NEUTRAL, "Fixed width"), ("scaled", BLUE, "Scaled to the forecast"))):
        vals = [cover[k]["by_month_pct"].get(int(m), np.nan) for m in monthly.index]
        a2.bar(x + (i - 0.5) * w, vals, width=w - 0.04, color=c, label=f"{lab}: {cover[k]['overall_pct']:.0f}% overall")
    a2.axhline(LEVEL * 100, color=INK2, linewidth=1)
    a2.text(len(x) - 0.5, LEVEL * 100 + 1.5, f"target {LEVEL:.0%}", ha="right", fontsize=7.8, color=INK2)
    a2.set_xticks(x, months)
    a2.set_ylim(0, 108)
    a2.set_ylabel("Days inside the range, %", color=INK2, fontsize=8.5)
    a2.set_title("Is the expected range honest every month?", loc="left", fontsize=9.5, color=INK, pad=24)
    a2.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.13), handlelength=1.2)
    style(a2)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.08, wspace=0.22)
    fig.savefig(os.path.join(REP, "fig_accuracy_by_month.svg"), metadata={"Date": None})
    plt.close(fig)


def plot_resident(T, pick):
    if pick is None:
        return
    d = pd.Timestamp(pick["date"])
    M = T[(T.index >= d - pd.Timedelta(days=14)) & (T.index <= d + pd.Timedelta(days=14))]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.7), dpi=150, gridspec_kw={"width_ratios": [1.9, 1]})
    colors = [ORANGE if f == "high" else VIOLET if f == "low" else NEUTRAL for f in M["flag"]]
    a1.fill_between(M.index, M["low"], M["high"], step="mid", color=BAND, linewidth=0, zorder=1)
    a1.bar(M.index, M["actual"], width=0.72, color=colors, zorder=2)
    a1.annotate(f"{d.strftime('%a %-d %b')}: {pick['actual_kWh']:.0f} kWh\n(expected {pick['expected_kWh']:.0f})",
                xy=(d, pick["actual_kWh"]), xytext=(9, 2), textcoords="offset points", fontsize=8, color=INK, va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=AXIS, lw=0.6), zorder=5)
    a1.set_ylabel("kWh per day", color=INK2, fontsize=8.5)
    a1.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    a1.set_title("Four weeks of daily use against the expected range", loc="left", fontsize=9.5, color=INK, pad=22)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (NEUTRAL, ORANGE, VIOLET, BAND)]
    a1.legend(handles, ["Within range", "Unusually high", "Unusually low", "Expected range"], frameon=False, fontsize=7.8,
              ncol=4, loc="upper left", bbox_to_anchor=(0, 1.11), handlelength=1)
    style(a1)
    parts = list(SUBS)
    yy = np.arange(len(parts))
    typ = [pick[f"{s}_usual_kWh"] for s in parts]
    now = [pick[f"{s}_kWh"] for s in parts]
    a2.barh(yy - 0.19, typ, height=0.36, color=NEUTRAL, label=f"A usual {pick['weekday']}")
    a2.barh(yy + 0.19, now, height=0.36, color=ORANGE, label=d.strftime("%a %-d %b"))
    for i, (u, n) in enumerate(zip(typ, now)):
        a2.text(n + 0.3, i + 0.19, f"{n:.1f}", va="center", fontsize=7.8, color=INK)
        a2.text(u + 0.3, i - 0.19, f"{u:.1f}", va="center", fontsize=7.8, color=INK2)
    a2.set_yticks(yy, [SUBS[s] for s in parts], fontsize=8.3)
    a2.invert_yaxis()
    a2.set_xlim(0, max(now + typ) * 1.18)
    a2.set_xlabel("kWh", color=INK2, fontsize=8.5)
    a2.set_title("Which part of the home changed", loc="left", fontsize=9.5, color=INK, pad=22)
    a2.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.11), handlelength=1)
    style(a2, grid="x")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.12, wspace=0.42)
    fig.savefig(os.path.join(REP, "fig_resident_view.svg"), metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

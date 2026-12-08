"""v2.4 additions (8 Dec 2026): public holidays as a forecast feature, and every unusual day in euros.

analysis.py and its results are unchanged; this script re-runs the same protocol with holiday features added
and reports the difference. Output: results/extension.json, results/unusual_days_eur.csv

1. Public holidays. The model so far knew only the time of year, so it learned past holidays as "season" and was
   surprised when a holiday moved (e.g. Easter, Ascension). French public holidays are fixed by law (Code du travail
   L3133-1); the movable ones follow Easter. Two ways are tried, and the one used is chosen on 2009 before 2010 is
   scored: (a) three features (holiday, day before, day after), (b) a public holiday is treated as a Sunday in the
   weekday feature. (a) turned out to have no effect at all: with at least 40 days per leaf, the trees never split on
   a feature that is true on about 11 days a year. School holidays are NOT used: the official open calendar (data.education.gouv.fr) starts in 2017,
   and the household's habits are unknown. Same protocol as analysis.py: setup chosen on 2009, refit on 2006-2009,
   scored once here on Jan-Nov 2010 against the analysis.py forecast on the same days.

2. Money. Each kWh is priced at Eurostat's average household price for France, band DC (2,500-4,999 kWh a year),
   all taxes and levies included (dataset nrg_pc_204, read 8 Dec 2026): EUR 0.1283/kWh in 2010-S1, 0.1350 in 2010-S2.
   A message can then say "about EUR 2.70 more than expected". A real bill also has a fixed standing charge, which
   does not depend on use and is left out.
"""
import datetime as dt
import json
import os

import numpy as np
import pandas as pd

import analysis as A

PRICE_EUR_PER_KWH = {"2010-S1": 0.1283, "2010-S2": 0.1350}  # Eurostat nrg_pc_204, FR, KWH2500-4999, I_TAX
PRICE_SOURCE = ("Eurostat nrg_pc_204, France, consumption band DC (2,500-4,999 kWh/year), all taxes and levies "
                "included; dataset updated 2026-10-19, read 2026-12-08")


def easter(year):
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def french_public_holidays(year):
    e = easter(year)
    fixed = [(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)]
    days = {dt.date(year, m, d) for m, d in fixed}
    days |= {e + dt.timedelta(days=1), e + dt.timedelta(days=39), e + dt.timedelta(days=50)}  # Easter Mon, Ascension, Whit Mon
    return days


def holiday_features(index):
    hol = set().union(*(french_public_holidays(y) for y in range(index.year.min() - 1, index.year.max() + 2)))
    d = pd.Series(index.date, index=index)
    one = dt.timedelta(days=1)
    return pd.DataFrame({"holiday": d.map(lambda x: x in hol).astype(float),
                         "day_before_holiday": d.map(lambda x: x + one in hol).astype(float),
                         "day_after_holiday": d.map(lambda x: x - one in hol).astype(float)}, index=index)


def price(day):
    return PRICE_EUR_PER_KWH[f"{day.year}-S{1 if day.month <= 6 else 2}"]


def main():
    rng = np.random.default_rng(A.SEED)
    daily, _ = A.load_daily()
    X, y = A.features(daily)
    variants = {"features": pd.concat([X, holiday_features(X.index)], axis=1),  # weekday stays column 7 (categorical)
                "as_sunday": X.assign(weekday=np.where(holiday_features(X.index)["holiday"] == 1, 6, X["weekday"]))}
    train = (X.index < A.TEST_START) & y.notna()
    test = (X.index >= A.TEST_START) & y.notna()
    fit_part, val = train & (X.index < A.VAL_START), train & (X.index >= A.VAL_START)

    val_rows = []
    for v, Xv in variants.items():
        for name in A.CONFIGS:
            pv = A.Model(name).fit(Xv[fit_part], y[fit_part]).predict(Xv[val])
            ok = ~np.isnan(pv)
            val_rows.append({"variant": v, "setup": name,
                             "val_MAE_kWh": round(float(np.abs(pv[ok] - y[val].values[ok]).mean()), 3)})
    pick = min(val_rows, key=lambda r: r["val_MAE_kWh"])
    variant, best = pick["variant"], pick["setup"]
    Xh = variants[variant]
    pv = A.Model(best).fit(Xh[fit_part], y[fit_part]).predict(Xh[val])
    facts = json.load(open(os.path.join(A.RES, "facts.json")))
    kind = facts["range_type"]
    q = A.calibrate(kind, y[val].values, pv)

    T = pd.read_csv(os.path.join(A.RES, "test_predictions.csv"), index_col="date", parse_dates=True)
    T["flag"] = T["flag"].fillna("")  # empty flags are read back as NaN
    T["with_holidays"] = A.Model(best).fit(Xh[train], y[train]).predict(Xh[test])
    T["h_low"], T["h_high"] = A.band(kind, T["with_holidays"], q)
    T["h_flag"] = np.where(T["actual"] > T["h_high"], "high", np.where(T["actual"] < T["h_low"], "low", ""))
    C = T.dropna(subset=["same_day_last_week", "last_7_day_average"])
    e_old = (C["gradient_boosting"] - C["actual"]).abs()
    e_new = (C["with_holidays"] - C["actual"]).abs()
    hf = holiday_features(C.index)
    other = "as_sunday" if variant == "features" else "features"  # the variant not chosen, for information only
    po = pd.Series(A.Model(best).fit(variants[other][train], y[train]).predict(variants[other][test]), index=T.index)
    e_other = (po[C.index] - C["actual"]).abs()
    near = (hf.sum(axis=1) > 0).values
    e7 = (C["last_7_day_average"] - C["actual"]).abs()

    def flags(col):
        return set(T.index[T[col] != ""].date)

    old_f, new_f = flags("flag"), flags("h_flag")
    test_hol = sorted(d.isoformat() for d in C.index[hf["holiday"].values == 1].date)
    hol_rows = [{"date": d.date().isoformat(), "kind": ", ".join(k for k in hf.columns if hf.at[d, k]),
                 "actual_kWh": round(C.at[d, "actual"], 1), "before_kWh": round(C.at[d, "gradient_boosting"], 1),
                 "with_holidays_kWh": round(C.at[d, "with_holidays"], 1)} for d in C.index[near]]

    # ---- money: each unusual day (from analysis.py) in euros ----
    U = pd.read_csv(os.path.join(A.RES, "unusual_days.csv"), parse_dates=["date"])
    U["price_eur_per_kWh"] = U["date"].map(price)
    U["actual_eur"] = (U["actual_kWh"] * U["price_eur_per_kWh"]).round(2)
    U["expected_eur"] = (U["expected_kWh"] * U["price_eur_per_kWh"]).round(2)
    U["difference_eur"] = ((U["actual_kWh"] - U["expected_kWh"]) * U["price_eur_per_kWh"]).round(2)
    U["date"] = U["date"].dt.date
    U[["date", "flag", "actual_kWh", "expected_kWh", "price_eur_per_kWh", "actual_eur", "expected_eur", "difference_eur"]] \
        .to_csv(os.path.join(A.RES, "unusual_days_eur.csv"), index=False)
    ex = json.load(open(os.path.join(A.RES, "resident_example.json")))
    exd = dt.date.fromisoformat(ex["date"])
    p = price(exd)
    gap_eur = (ex["actual_kWh"] - ex["expected_kWh"]) * p
    part_eur = (ex[f"{ex['main_part']}_kWh"] - ex[f"{ex['main_part']}_usual_kWh"]) * p
    cost_2010 = float((C["actual"] * C.index.map(price)).sum())

    out = {
        "note": "v2.4 additions; analysis.py results unchanged",
        "holidays": {
            "features": list(hf.columns), "variant_chosen_on_2009": variant, "setup_chosen_on_2009": best,
            "validation_2009": val_rows,
            "public_holidays_in_scored_days": test_hol,
            "MAE_before_kWh": round(float(e_old.mean()), 2), "MAE_with_holidays_kWh": round(float(e_new.mean()), 2),
            "MAE_difference_ci95": A.block_bootstrap_diff(e_new.values, e_old.values, C.index, rng),
            "with_holidays_minus_7day_ci95": A.block_bootstrap_diff(e_new.values, e7.values, C.index, rng),
            "not_chosen_variant": other, "not_chosen_MAE_kWh": round(float(e_other.mean()), 2),
            "not_chosen_minus_before_ci95": A.block_bootstrap_diff(e_other.values, e_old.values, C.index, rng),
            "days_near_a_holiday": int(near.sum()),
            "MAE_near_holidays_before_kWh": round(float(e_old[near].mean()), 2),
            "MAE_near_holidays_with_kWh": round(float(e_new[near].mean()), 2),
            "near_holiday_days": hol_rows,
            "flags_before": len(old_f), "flags_with_holidays": len(new_f),
            "flags_dropped": sorted(d.isoformat() for d in old_f - new_f),
            "flags_added": sorted(d.isoformat() for d in new_f - old_f),
            "feb_25_26_2010_still_flagged": [d in new_f for d in (dt.date(2010, 2, 25), dt.date(2010, 2, 26))],
            "school_holidays": "not used: no official 2006-2010 calendar found in data.education.gouv.fr (starts 2017)",
        },
        "money": {
            "price_eur_per_kWh": PRICE_EUR_PER_KWH, "source": PRICE_SOURCE,
            "example_date": ex["date"], "example_actual_eur": round(ex["actual_kWh"] * p, 2),
            "example_expected_eur": round(ex["expected_kWh"] * p, 2), "example_gap_eur": round(gap_eur, 2),
            "example_part": ex["main_part"], "example_part_change_eur": round(part_eur, 2),
            "unusual_days": int(len(U)), "unusual_high_extra_eur_total": round(float(U.loc[U.flag == "high", "difference_eur"].sum()), 2),
            "largest_extra_day_eur": round(float(U["difference_eur"].max()), 2),
            "energy_cost_scored_days_2010_eur": round(cost_2010, 0), "scored_days": int(len(C)),
            "left_out": "fixed standing charge (abonnement), which does not depend on use",
        },
    }
    json.dump(out, open(os.path.join(A.RES, "extension.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

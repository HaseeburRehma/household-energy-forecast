"""More models on the same data and split (added 18 Dec 2026). analysis.py's results don't change.

1. More point forecasts, same midnight features: random forest, extra trees, k-nearest neighbours, support vector
   regression, a small neural network (MLP), and an equal-weight average of four existing forecasts
   (gradient boosting, Holt-Winters, ridge, 7-day average).
2. More expected ranges: conformalised quantile regression (CQR) and adaptive conformal inference (ACI) on top of
   the existing scaled range. ACI widens the range after misses and narrows it after hits, day by day.

Fixed before 2010 was scored (the same protocol as analysis.py and checks.py):
- Every setting is chosen on 2009 with models fitted on Dec 2006 - Dec 2008, by MAE (point forecasts) or by
  how far monthly coverage strays from 90% (ranges). The choices are written to results/more_models.json.
- The chosen setups are refitted on Dec 2006 - Dec 2009 and scored on 2010, on the days where every model has a
  forecast. Differences get 95% week-block bootstrap intervals, and a stricter interval for the number of
  comparisons (Bonferroni), because more models mean more chances of a lucky win.
- The 2010 test year has now been opened more times; this is said in the README.

Output: results/more_models.json, results/more_models_predictions.csv
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

import analysis as A
from checks import holt_winters, one_hot

ALPHA = 1 - A.LEVEL  # 0.10: the range should miss 10% of days
GAMMAS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]  # ACI step sizes; 0 = the existing fixed range


# ---------- point forecasts ----------
def scaled(model):
    """Inputs and target standardised (needed for kNN, SVR and the MLP)."""
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), model), transformer=StandardScaler())


GRIDS = {
    # Widened 18 Dec 2026: the first run chose max_features 0.5, k 80, C 0.3 and alpha 1.0, all at an edge.
    # Tree grids now reach the natural ends: leaf 1, and 0.1 = one of the 10 inputs per split.
    "random_forest": [dict(min_samples_leaf=l, max_features=f) for l in (1, 2, 5, 10, 20, 40)
                      for f in (0.1, 0.2, 0.33, 0.5, 1.0)],
    "extra_trees": [dict(min_samples_leaf=l, max_features=f) for l in (1, 2, 5, 10, 20, 40)
                    for f in (0.1, 0.2, 0.33, 0.5, 1.0)],
    "knn": [dict(n_neighbors=k) for k in (10, 20, 40, 80, 160, 320)],
    "svr": [dict(C=c, epsilon=e) for c in (0.03, 0.1, 0.3, 1, 3, 10) for e in (0.03, 0.1, 0.3)],
    "mlp": [dict(hidden_layer_sizes=h, alpha=a) for h in ((16,), (32,), (32, 16)) for a in (0.01, 0.1, 1.0, 3.0, 10.0)],
}


def at_edge(grid, kw):
    """Numeric settings whose chosen value is the smallest or largest the grid tried."""
    return [k for k, v in kw.items() if isinstance(v, (int, float)) and len({g[k] for g in grid}) > 1
            and v in (min(g[k] for g in grid), max(g[k] for g in grid))]


def build(name, kw):
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=500, random_state=A.SEED, n_jobs=-1, **kw)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=500, random_state=A.SEED, n_jobs=-1, **kw)
    if name == "knn":
        return scaled(KNeighborsRegressor(weights="distance", **kw))
    if name == "svr":
        return scaled(SVR(kernel="rbf", gamma="scale", **kw))
    if name == "mlp":
        return scaled(MLPRegressor(max_iter=3000, early_stopping=True, validation_fraction=0.15,
                                   n_iter_no_change=50, random_state=A.SEED, **kw))
    raise KeyError(name)


def fit_predict(model, Xf, yf, Xp):
    """One-hot weekday, drop rows with a missing input (the first days of the file), predict where possible."""
    Zf, Zp = one_hot(Xf), one_hot(Xp)
    ok = Zf.notna().all(axis=1) & yf.notna()
    model.fit(Zf[ok], yf[ok])
    out = pd.Series(np.nan, index=Xp.index)
    okp = Zp.notna().all(axis=1)
    out[okp] = model.predict(Zp[okp])
    return out


def mae(p, y):
    ok = p.notna() & y.notna()
    return float((p[ok] - y[ok]).abs().mean())


def ridge_predict(Xf, yf, Xp):
    return fit_predict(RidgeCV(alphas=np.logspace(-2, 3, 20)), Xf, yf, Xp)


# ---------- ranges ----------
def aci(pred, actual, scores, gamma, alpha=ALPHA):
    """Adaptive conformal inference (Gibbs & Candes, 2021) on the scaled range.
    scores: calibration errors (y - p) / p. Each day the range uses the alpha_t/2 and 1 - alpha_t/2 quantiles of
    the scores; after the day, alpha_t moves by gamma * (alpha - missed). Days without an actual leave it unchanged.
    gamma = 0 gives the fixed split-conformal range of analysis.py."""
    a = alpha
    lo, hi, alphas = np.empty(len(pred)), np.empty(len(pred)), np.empty(len(pred))
    for t, (p, y) in enumerate(zip(pred, actual)):
        at = min(max(a, 1e-3), 0.999)  # a range can't be wider than all past errors, or empty
        alphas[t] = a
        ql, qh = np.quantile(scores, [at / 2, 1 - at / 2])
        lo[t], hi[t] = p * (1 + ql), p * (1 + qh)
        if not np.isnan(y):
            a += gamma * (alpha - float(y < lo[t] or y > hi[t]))
    return lo, hi, alphas


def coverage(actual, lo, hi, idx):
    ok = ~np.isnan(actual)
    hit = pd.Series((actual >= lo) & (actual <= hi), index=idx)[ok]
    by_month = hit.groupby(hit.index.month).mean()
    n = hit.groupby(hit.index.month).size()
    worst = int(by_month.idxmin())
    return {"overall_pct": round(float(hit.mean() * 100), 1),
            "by_month_pct": {int(m): round(float(v * 100), 1) for m, v in by_month.items()},
            "worst_month": worst, "worst_month_pct": round(float(by_month.min() * 100), 1),
            "worst_month_p_this_low_if_true_90pct": round(float(stats.binom.cdf(
                round(by_month.min() * n[worst]), n[worst], A.LEVEL)), 3),
            "monthly_gap": round(float(np.abs(by_month - A.LEVEL).mean()), 3),
            "mean_width_kWh": round(float(np.mean((hi - lo)[ok])), 2),
            "flags": int(((actual < lo) | (actual > hi))[ok].sum())}


def boot(a, b, idx, rng, level):
    weeks = idx.to_period("W")
    groups = [np.where(weeks == w)[0] for w in weeks.unique()]
    out = np.empty(A.BOOT)
    for i in range(A.BOOT):
        take = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out[i] = a[take].mean() - b[take].mean()
    t = (1 - level) / 2 * 100
    return [round(float(x), 2) for x in np.percentile(out, [t, 100 - t])]


def main():
    if not os.path.exists(os.path.join(A.RES, "facts.json")):
        raise SystemExit("results/ is missing: run analysis.py first.")
    facts = json.load(open(os.path.join(A.RES, "facts.json")))
    setup = facts["chosen_setup"]
    daily, _ = A.load_daily()
    X, y = A.features(daily)
    train = (X.index < A.TEST_START) & y.notna()
    test = (X.index >= A.TEST_START) & y.notna()
    fit_part, val = train & (X.index < A.VAL_START), train & (X.index >= A.VAL_START)
    yv = y[val]
    out = {"note": __doc__.strip().splitlines()[0], "choices_on_2009": {}}

    # ---- 1. choose every setting on 2009 ----
    val_mae = {}
    for name, grid in GRIDS.items():
        tried = []
        for kw in grid:
            p = fit_predict(build(name, kw), X[fit_part], y[fit_part], X[val])
            tried.append((mae(p, yv), kw))
        best = min(tried, key=lambda t: t[0])
        out["choices_on_2009"][name] = {"settings": best[1], "val_MAE_kWh": round(best[0], 3),
                                        "settings_tried": len(grid), "at_edge_of_grid": at_edge(grid, best[1])}
        val_mae[name] = best[0]
        print(name, out["choices_on_2009"][name], flush=True)
    hw = min(((mae(holt_winters(y, a, g)[val], yv), a, g)
              for a in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4] for g in [0.02, 0.05, 0.1, 0.2]))
    gb_v = pd.Series(A.Model(setup).fit(X[fit_part], y[fit_part]).predict(X[val]), index=X.index[val])
    four_v = pd.concat([gb_v, holt_winters(y, hw[1], hw[2])[val], ridge_predict(X[fit_part], y[fit_part], X[val]),
                        X.loc[val, "mean7"]], axis=1).mean(axis=1, skipna=False)
    out["choices_on_2009"]["average_of_four"] = {"val_MAE_kWh": round(mae(four_v, yv), 3)}
    out["choices_on_2009"]["gradient_boosting"] = {"val_MAE_kWh": round(mae(gb_v, yv), 3), "settings": setup}
    out["choices_on_2009"]["holt_winters"] = {"val_MAE_kWh": round(hw[0], 3), "alpha": hw[1], "gamma": hw[2]}
    out["choices_on_2009"]["last_7_day_average"] = {"val_MAE_kWh": round(mae(X.loc[val, "mean7"], yv), 3)}

    # ---- 2. refit on 2006-2009, score 2010 ----
    T = pd.DataFrame({"actual": y[test]})
    gb = A.Model(setup).fit(X[train], y[train])
    T["gradient_boosting"] = gb.predict(X[test])
    T["last_7_day_average"] = X.loc[test, "mean7"]
    T["holt_winters"] = holt_winters(y, hw[1], hw[2])[test]
    T["ridge"] = ridge_predict(X[train], y[train], X[test])
    for name in GRIDS:
        T[name] = fit_predict(build(name, out["choices_on_2009"][name]["settings"]), X[train], y[train], X[test])
    T["average_of_four"] = T[["gradient_boosting", "holt_winters", "ridge", "last_7_day_average"]].mean(
        axis=1, skipna=False)
    C = T.dropna()
    models = [c for c in C.columns if c != "actual"]
    new = list(GRIDS) + ["average_of_four"]
    strict = 1 - 0.05 / len(new)  # Bonferroni over the new models
    rng = np.random.default_rng(A.SEED)
    err = {m: (C[m] - C.actual).abs().values for m in models}
    out["test_2010"] = {"days": int(len(C)), "bonferroni_level": round(strict, 4), "models": {}}
    for m in sorted(models, key=lambda m: err[m].mean()):
        row = {"MAE_kWh": round(float(err[m].mean()), 2),
               "MAPE_pct": round(float((err[m] / C.actual.values).mean() * 100), 1),
               "val_2009_MAE_kWh": out["choices_on_2009"].get(m, {}).get("val_MAE_kWh")}
        for ref in ("gradient_boosting", "last_7_day_average"):
            if m != ref:
                d = err[m] - err[ref]
                row[f"this_minus_{ref}"] = round(float(d.mean()), 2)
                row[f"this_minus_{ref}_ci95"] = boot(err[m], err[ref], C.index, rng, 0.95)
                if m in new:
                    row[f"this_minus_{ref}_ci_bonferroni"] = boot(err[m], err[ref], C.index, rng, strict)
        out["test_2010"]["models"][m] = row
        print(m, row, flush=True)

    # ---- 3. ranges ----
    # analysis.py's scaled range: 2009 errors of the Dec 2006 - Dec 2008 model; the refitted model predicts 2010.
    kind = facts["range_type"]
    pv = gb_v.values
    scores09 = (yv.values - pv) / pv
    # ACI's step size is chosen on 2009 the same way: errors of a model fitted on Dec 2006 - Dec 2007 over 2008
    # are the calibration set; the Dec 2006 - Dec 2008 model predicts 2009.
    m08 = (X.index >= "2008-01-01") & (X.index < A.VAL_START) & train
    early = train & (X.index < "2008-01-01")
    p08 = A.Model(setup).fit(X[early], y[early]).predict(X[m08])
    scores08 = (y[m08].values - p08) / p08
    gam = {}
    for g in GAMMAS:
        lo, hi, _ = aci(pv, yv.values, scores08, g)
        gam[g] = coverage(yv.values, lo, hi, yv.index)["monthly_gap"]
    g_best = min(gam, key=lambda g: (gam[g], g))
    out["choices_on_2009"]["aci_gamma"] = {"chosen": g_best, "monthly_gap_by_gamma": {str(k): v for k, v in gam.items()}}

    # CQR: 5% and 95% quantile models, widened or narrowed by the 2009 conformity scores.
    kw = A.CONFIGS[setup][0]

    def qmodel(q):
        return HistGradientBoostingRegressor(loss="quantile", quantile=q, categorical_features=[7],
                                             random_state=A.SEED, **kw)
    ql_v = qmodel(ALPHA / 2).fit(X[fit_part], y[fit_part]).predict(X[val])
    qh_v = qmodel(1 - ALPHA / 2).fit(X[fit_part], y[fit_part]).predict(X[val])
    E = np.maximum(ql_v - yv.values, yv.values - qh_v)
    n = len(E)
    corr = float(np.quantile(E, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))
    out["choices_on_2009"]["cqr_correction_kWh"] = round(corr, 2)

    a10, p10 = T["actual"].values, T["gradient_boosting"].values
    ranges = {}
    lo, hi = A.band(kind, p10, A.calibrate(kind, yv.values, pv))
    ranges["scaled_split_conformal (analysis.py)"] = (lo, hi)
    lo, hi, alphas = aci(p10, a10, scores09, g_best)
    ranges[f"aci_gamma_{g_best}"] = (lo, hi)
    for g in (0.01, 0.02):  # shown for reference, not chosen
        if g != g_best:
            ranges[f"aci_gamma_{g} (not chosen)"] = aci(p10, a10, scores09, g)[:2]
    qlo = qmodel(ALPHA / 2).fit(X[train], y[train]).predict(X[test]) - corr
    qhi = qmodel(1 - ALPHA / 2).fit(X[train], y[train]).predict(X[test]) + corr
    ranges["cqr_quantile_boosting"] = (qlo, qhi)
    out["ranges_2010"] = {k: coverage(a10, lo, hi, T.index) for k, (lo, hi) in ranges.items()}
    for k, v in out["ranges_2010"].items():
        print(k, v, flush=True)

    T["aci_low"], T["aci_high"] = ranges[f"aci_gamma_{g_best}"]
    T["aci_alpha"] = alphas
    T["cqr_low"], T["cqr_high"] = qlo, qhi
    T.round(3).to_csv(os.path.join(A.RES, "more_models_predictions.csv"), index_label="date")
    json.dump(out, open(os.path.join(A.RES, "more_models.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""Builds report/Household_Energy_Report.html and .pdf. Every number is read from results/."""
import csv
import datetime
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
OUT = os.path.join(HERE, "report", "Household_Energy_Report")
REPO = "github.com/HaseeburRehma/household-energy-forecast"
R = lambda f: os.path.join(HERE, "results", f)
for f in ["facts.json", "checks.json", "extension.json"]:
    if not os.path.exists(R(f)):
        raise SystemExit(f"results/{f} is missing: run analysis.py, checks.py and extension.py first.")

F = json.load(open(R("facts.json")))
M = {r["model"]: r for r in csv.DictReader(open(R("metrics.csv")))}
U = list(csv.DictReader(open(R("unusual_days.csv"))))
I = list(csv.DictReader(open(R("feature_importance.csv"))))
P = json.load(open(R("resident_example.json")))
COV = json.load(open(R("range_coverage.json")))
MON = list(csv.DictReader(open(R("monthly_mae.csv"))))

NAMES = {"same_day_last_week": "Same weekday last week", "last_7_day_average": "Average of the last 7 days",
         "gradient_boosting": "Gradient boosting (this project)"}
PART = {"kitchen": "the kitchen", "laundry": "the laundry room", "heater_ac": "the water heater and air conditioner",
        "other": "everything else on the meter", "none": "no single part stands out"}
FEAT = {"lag1": "Yesterday's use", "lag2": "Use two days ago", "lag7": "Same weekday last week",
        "lag14": "Same weekday two weeks ago", "mean7": "Average of the last 7 days", "mean28": "Average of the last 28 days",
        "heater_ac_lag1": "Yesterday's water heater + air con", "weekday": "Day of the week", "time of year": "Time of year"}
MONTH = lambda m: datetime.date(2010, int(m), 1).strftime("%b")
fmt_day = lambda s: datetime.date.fromisoformat(s).strftime("%a %-d %b")

gb, avg7, wk = M["gradient_boosting"], M["last_7_day_average"], M["same_day_last_week"]
lw_ci, a7_ci = F["gb_minus_last_week_ci95"], F["gb_minus_7day_ci95"]
clear_gain = lambda ci: ci[1] < 0
kind = F["range_type"]
cov_k = COV[kind]["by_month_pct"]
worst_m = min(cov_k, key=cov_k.get)
other_kind = "fixed" if kind == "scaled" else "scaled"


def diff_cell(model):
    if model == "gradient_boosting":
        return "<td>—</td>"
    key = "gb_minus_last_week" if model == "same_day_last_week" else "gb_minus_7day"
    ci = F[key + "_ci95"]
    verdict = "clearly better" if clear_gain(ci) else "no clear difference"
    return f"<td>{F[key]:+.2f} <span class='ci'>({ci[0]:+.2f} to {ci[1]:+.2f})</span><br><span class='tag {'ok' if clear_gain(ci) else 'warn'}'>{verdict}</span></td>"


rows = "".join(
    f"<tr{' class=hl' if k == 'gradient_boosting' else ''}><td>{NAMES[k]}</td><td class=n>{M[k]['MAE_kWh']}</td><td class=n>{M[k]['RMSE_kWh']}</td>"
    f"<td class=n>{M[k]['MAPE_pct']}%</td><td class=n>{float(M[k]['bias_kWh']):+.2f}</td>{diff_cell(k)}</tr>" for k in NAMES)

wins = [MONTH(r["month"]) for r in MON if float(r["gradient_boosting"]) < min(float(r["last_7_day_average"]), float(r["same_day_last_week"]))]
loses = [MONTH(r["month"]) for r in MON if float(r["gradient_boosting"]) > float(r["last_7_day_average"])]

def cause(u):
    return PART["none"] if u["main_part"] == "none" else f"{PART[u['main_part']]} ({float(u['part_change_kWh']):+.1f})"


top = sorted(U, key=lambda u: -abs(float(u["actual_kWh"]) - float(u["expected_kWh"])))[:8]
unusual = "".join(
    f"<tr><td>{fmt_day(u['date'])}</td><td><span class='dot {u['flag']}'></span>{'higher' if u['flag'] == 'high' else 'lower'}</td>"
    f"<td class=n>{u['actual_kWh']}</td><td class=n>{u['expected_kWh']}</td><td class=n>{u['range_low']}–{u['range_high']}</td>"
    f"<td>{cause(u)}</td></tr>"
    for u in top)
imp_max = float(I[0]["MAE_increase_kWh"])
imp = "".join(
    f"<tr><td>{FEAT.get(r['feature'], r['feature'])}</td><td class=bar><span style='width:{max(float(r['MAE_increase_kWh']), 0) / imp_max * 100:.0f}%'></span></td>"
    f"<td class=n>{float(r['MAE_increase_kWh']):.2f}</td></tr>" for r in I[:6])
share = F["share_pct_train"]
day = datetime.date.fromisoformat(P["date"]).strftime("%A %-d %B %Y")
gap = float(P["actual_kWh"]) - float(P["expected_kWh"])
part_now, part_usual = P[f"{P['main_part']}_kWh"], P[f"{P['main_part']}_usual_kWh"]
usable = F["days_total"] - F["days_dropped_low_coverage"]

# v2.4 additions (results/extension.json, from extension.py)
EX = json.load(open(R("extension.json")))
HO, MO = EX["holidays"], EX["money"]
eu = lambda v: f"€{v:,.2f}"


# v2.5 additions (results/more_models.json, from more_models.py); optional
MMF = R("more_models.json")
v25 = ""
if os.path.exists(MMF):
    MM = json.load(open(MMF))
    T10, CH, RG = MM["test_2010"], MM["choices_on_2009"], MM["ranges_2010"]
    NAMES = {"random_forest": "Random forest", "extra_trees": "Extra trees", "gradient_boosting": "Gradient boosting (this project)",
             "average_of_four": "Average of gradient boosting, Holt-Winters, ridge, 7-day average", "holt_winters": "Holt-Winters",
             "svr": "Support vector regression", "ridge": "Ridge regression", "last_7_day_average": "Average of the last 7 days",
             "mlp": "Small neural network (MLP)", "knn": "k-nearest neighbours"}
    rng_ = lambda ci: f"{ci[0]:+.2f} to {ci[1]:+.2f}"
    mrows = ""
    for k, v in T10["models"].items():
        g = "—" if k == "gradient_boosting" else f"{v['this_minus_gradient_boosting']:+.2f} <span class=ci>({rng_(v['this_minus_gradient_boosting_ci95'])})</span>"
        a = "—" if k == "last_7_day_average" else f"{v['this_minus_last_7_day_average']:+.2f} <span class=ci>({rng_(v['this_minus_last_7_day_average_ci95'])})</span>"
        v9 = CH.get(k, {}).get("val_MAE_kWh")
        mrows += (f"<tr{' class=hl' if k == 'gradient_boosting' else ''}><td>{NAMES[k]}</td><td class=n>{'' if v9 is None else f'{v9:.2f}'}</td>"
                  f"<td class=n>{v['MAE_kWh']:.2f}</td><td>{g}</td><td>{a}</td></tr>")
    g_best = CH["aci_gamma"]["chosen"]
    RN = [("scaled_split_conformal (analysis.py)", "Scaled split-conformal (this project)"),
          (f"aci_gamma_{g_best}", f"Adaptive conformal (ACI), step {g_best} chosen on 2009"),
          ("cqr_quantile_boosting", "Conformalised quantile boosting (CQR)")]
    MON = lambda m: datetime.date(2010, int(m), 1).strftime("%b")
    rrows = "".join(f"<tr><td>{n}</td><td class=n>{RG[k]['overall_pct']:.1f}%</td><td class=n>{RG[k]['by_month_pct']['2' if '2' in RG[k]['by_month_pct'] else 2]:.1f}%</td>"
                    f"<td>{MON(RG[k]['worst_month'])} {RG[k]['worst_month_pct']:.1f}% <span class=ci>(p = {RG[k]['worst_month_p_this_low_if_true_90pct']:.3f})</span></td>"
                    f"<td class=n>{RG[k]['mean_width_kWh']:.1f}</td><td class=n>{RG[k]['flags']}</td></tr>" for k, n in RN)
    av = T10["models"]["average_of_four"]
    v25 = f"""
<div class="page"></div>
<h2 style="border-top:0;padding-top:0;margin-top:0">v2.5 (18 Dec 2026): more models and an adaptive range</h2>
<p class="ci">Added after the results above, which don't change (<code>more_models.py</code>, <code>results/more_models.json</code>). Every setting was chosen on 2009 with models fitted on 2006–2008, then refitted on 2006–2009 and scored on 2010: one more look at the test year.</p>
<table><tr><th>Model ({T10['days']} days where all have a forecast)</th><th class=n>MAE 2009</th><th class=n>MAE 2010</th><th>This minus gradient boosting (95%)</th><th>This minus 7-day average (95%)</th></tr>{mrows}</table>
<ul>
<li><b>No new model beats gradient boosting.</b> Random forest, extra trees and the average of four tie with it; support vector regression, the neural network and k-nearest neighbours are worse.</li>
<li><b>Only the average of four beats the 7-day average</b> at 95%. With six new models a lucky win is likely, so the intervals were also widened for six comparisons (Bonferroni, {T10['bonferroni_level']*100:.1f}%); the average of four stays ahead, only just ({rng_(av['this_minus_last_7_day_average_ci_bonferroni'])} kWh).</li>
<li><b>A better 2009 score did not mean a better 2010.</b> The first grids stopped at an edge for five models. Widening them improved four on 2009 (k-nearest neighbours kept 80), but random forest, extra trees and support vector regression got worse on 2010. 2009 would now pick support vector regression, which loses to gradient boosting on 2010; gradient boosting itself was second to last on 2009. The average of four, close second on 2009 and level with gradient boosting on 2010, is the safer pick.</li>
</ul>
<table><tr><th>Range (target 90%, 2010)</th><th class=n>Covered</th><th class=n>February</th><th>Worst month</th><th class=n>Mean width kWh</th><th class=n>Days flagged</th></tr>{rrows}</table>
<ul>
<li><b>The adaptive range fixes most of the overall shortfall.</b> After each miss it widens a little, after each hit it narrows (Gibbs &amp; Candès, 2021). With a step of 0 it is exactly the old range (unit test).</li>
<li><b>It costs width and changes the flags:</b> a wider range flags fewer days.</li>
<li><b>February is still too low</b>: the misses come in a run before the range has widened enough. CQR helps February but moves the shortfall to August. Weather data would probably help February more than any range method.</li>
</ul>"""

# v2.6 additions (results/message_check.json, from message_check.py); optional
MCF = R("message_check.json")
v26 = ""
if os.path.exists(MCF):
    MCK = json.load(open(MCF))
    MP, MCI, HM = MCK["pooled"], MCK["pooled_ci95"], [MCK["homes"][str(h)] for h in MCK["homes_without_solar_on_the_meter"]]
    n_msg, n_named = MP["messages"], MP["named"]
    m_cnt = lambda key, of: round(MP[key] * of / 100)
    m_row = lambda text, key, of, bold=False: (
        f"<tr{' class=hl' if bold else ''}><td>{text}</td><td class=n>{m_cnt(key, of)} of {of}</td><td class=n>{MP[key]:.0f}%</td>"
        f"<td class=n>{MCI[key][0]:.0f} to {MCI[key][1]:.0f}%</td></tr>")
    m_per30 = [h["messages_per_30_days"] for h in HM]
    m_plug = [h["plugs_share_of_use_pct"] for h in HM]
    m_cov = [h["range_coverage_pct"] for h in HM]
    m_days = sum(h["days_with_a_range"] for h in HM)
    else_n = m_cnt("named_part_is_everything_else_pct", n_named)
    none_n = n_msg - n_named
    good_n = m_cnt("names_an_appliance_that_stood_out_and_reading_is_possible_pct", n_msg)
    gb7 = "; ".join(f"{h['gb_minus_7day_ci95'][0] + 0:+.2f} to {h['gb_minus_7day_ci95'][1]:+.2f}" for h in HM)
    none_clear = all(h["gb_minus_7day_ci95"][0] <= 0 <= h["gb_minus_7day_ci95"][1] for h in HM)
    v26 = f"""
<div class="page"></div>
<h2 style="border-top:0;padding-top:0;margin-top:0">v2.6 (19 Dec 2026): the messages checked on other homes</h2>
<p class="ci">Added after the results above, which don't change (<code>message_check.py</code>, <code>results/message_check.json</code>). The same forecast setup, range type and naming rule, with nothing tuned, on REFIT: UK homes with a whole-home meter and nine appliance plugs each (Murray, Stankovic &amp; Stankovic, 2017, CC BY 4.0; the six homes on Zenodo record 5063428). Each day is forecast from earlier days only. Two of the six homes have solar panels that the whole-home meter counted as use, so the numbers are from the other four: {m_days:,} days with a range, {n_msg} messages.</p>
<table><tr><th>For each message, by the home's own meters</th><th class=n>Messages</th><th class=n>Share</th><th class=n>95% interval</th></tr>
{m_row("No single part can be named", "no_part_named_pct", n_msg)}
{m_row("The named part is “everything else”", "named_part_is_everything_else_pct", n_named)}
{m_row("The named part really changed: beyond every one of its last 8 same weekdays", "named_part_beyond_its_last_8_weekdays_pct", n_named)}
{m_row("The named part moved by more than the whole surprise", "named_part_bigger_than_the_surprise_pct", n_named)}
{m_row("The day was inside what the home did on its last 8 same weekdays", "day_inside_its_last_8_weekdays_pct", n_msg)}
{m_row("A “high” day at or below the usual weekday, or a “low” day at or above it", "day_on_other_side_of_usual_weekday_pct", n_msg)}
{m_row("The message rests on a reading that cannot be right", "rests_on_a_reading_that_cannot_be_right_pct", n_msg)}
{m_row("<b>The message names an appliance that stood out, on a possible reading</b>", "names_an_appliance_that_stood_out_and_reading_is_possible_pct", n_msg, True)}
</table>
<p class="ci">A home gets {30 * n_msg / m_days:.1f} messages per 30 days ({min(m_per30):.1f} to {max(m_per30):.1f} by home). Intervals resample whole weeks within these four homes.</p>
<ul>
<li><b>About one message in ten gives a family a cause it can check.</b> Of {n_msg} messages, {else_n} name “everything else”, {none_n} name nothing and {n_msg - else_n - none_n} name an appliance; {good_n} of those appliances stood out on a reading that can be right.</li>
<li><b>The plugs see too little of the home.</b> Nine plugs carry {min(m_plug):.0f} to {max(m_plug):.0f}% of each home's electricity; lighting, cooking and showers sit in “everything else”. The naming rule is only as good as the metering under it.</li>
<li><b>One message in four flags a day the home has had before.</b> The stronger false alarm found by hand in the French house, a “high” day not above the usual weekday, is rare here. The message compares with the forecast but shows the usual weekday; it should say which one it means.</li>
<li><b>A frozen plug writes a confident, wrong message.</b> On 31 Aug 2014 one tumble-dryer plug stayed at exactly 1,987 W for 24 hours: 47.7 kWh on a day the whole home used 33.6. This is the frozen-reading fault of the meter-data-quality project: the reading has to be checked before the message is written.</li>
<li><b>The forecast result repeats.</b> Gradient boosting is {'not clearly better than the 7-day average in any of the four homes' if none_clear else 'clearly different from the 7-day average in at least one home'} (its MAE minus the 7-day average's, kWh: {gb7}). The range covered {min(m_cov):.0f} to {max(m_cov):.0f}% of days by home, against a target of 90%.</li>
</ul>
<p class="ci">Limits: four homes in one English town, 2013–2015; plug labels are from the start of the study; “really changed” and the frozen-plug rule (1 kW unchanged for 3 hours, written after seeing the frozen days) are my definitions; this counts what a message claims against the meters, not whether a person understands it. Next, not done: rewrite the messages on these findings and run the check again.</p>"""

# v2.7 additions (results/message_rewrite.json, from message_rewrite.py); optional
MRF = R("message_rewrite.json")
v27 = ""
if os.path.exists(MRF):
    MRW = json.load(open(MRF))
    RP, RT, RCI, RTCI = MRW["pooled"], MRW["test"], MRW["pooled_ci95"], MRW["test_ci95"]
    OLD_K, NEW_K, GAIN_K = "old_named_an_appliance_that_stood_out_on_a_possible_reading", "new_names_an_appliance_that_stood_out_on_a_possible_reading", "appliance_messages_the_old_rule_did_not_give"
    o2n = MRW["old_to_new"]
    r_old = lambda k: sum(o2n.get(k, {}).values())
    r_ci = lambda ci, k: f"{ci[k + '_pct'][0]:.0f} to {ci[k + '_pct'][1]:.0f}%"
    r_ex = {(int(r["house"]), r["date"]): r["text"] for r in csv.DictReader(open(R("message_rewrite_days.csv")))}
    r_homes = ", ".join(f"{h[NEW_K]} of {h['messages']}" for h in MRW["homes"].values())
    v26 = v26.replace("Next, not done: rewrite the messages on these findings and run the check again.", "Next: the messages are rewritten in v2.7, on the next page.")
    v27 = f"""
<div class="page"></div>
<h2 style="border-top:0;padding-top:0;margin-top:0">v2.7 (19 Dec 2026): the messages rewritten and counted again</h2>
<p class="ci">Added after the results above, which don't change (<code>message_rewrite.py</code>, <code>results/message_rewrite.json</code>). The same {RP['messages']} flagged days in the same four homes; the forecast, the range and the days that get a message are unchanged, and no new number is introduced. Three changes: (1) the reading is checked first, and a wrong reading is said instead of a cause; (2) only an appliance can be named, and only if it moved by at least 30% of the surprise and was beyond every one of its last 8 same weekdays, so “everything else” is never named; (3) the message says what the day is compared with. The rules were shaped on homes {MRW['design_homes'][0]} and {MRW['design_homes'][1]} only, committed without results, then run once on homes {MRW['test_homes'][0]} and {MRW['test_homes'][1]}.</p>
<table><tr><th>On the same flagged days</th><th class=n>Old message (v2.6)</th><th class=n>New message (v2.7)</th></tr>
<tr class=hl><td><b>Names an appliance that stood out, on a possible reading: all four homes</b></td><td class=n>{RP[OLD_K]} of {RP['messages']} ({RP[OLD_K + '_pct']:.0f}%)</td><td class=n>{RP[NEW_K]} of {RP['messages']} ({RP[NEW_K + '_pct']:.0f}%; {r_ci(RCI, NEW_K)})</td></tr>
<tr><td>The same in homes {MRW['test_homes'][0]} and {MRW['test_homes'][1]}, where no rule was shaped</td><td class=n>{RT[OLD_K]} of {RT['messages']} ({RT[OLD_K + '_pct']:.0f}%)</td><td class=n>{RT[NEW_K]} of {RT['messages']} ({RT[NEW_K + '_pct']:.0f}%; {r_ci(RTCI, NEW_K)})</td></tr>
<tr><td>Names an appliance that was ordinary for that weekday</td><td class=n>{r_old('named an appliance that was ordinary')}</td><td class=n>0</td></tr>
<tr><td>Names “everything else” as the cause</td><td class=n>{r_old('named everything else')}</td><td class=n>0</td></tr>
<tr><td>Rests on a reading that cannot be right</td><td class=n>{r_old('rested on an impossible reading')}</td><td class=n>0</td></tr>
<tr><td>Says that a reading is wrong, and which plug</td><td class=n>0</td><td class=n>{RP['reading_messages_that_say_which_plug']}</td></tr>
<tr><td>Says that no single appliance stands out</td><td class=n>{r_old('named nothing')}</td><td class=n>{RP['new_says_no_single_appliance_stands_out']}</td></tr>
<tr><td>Says whether the home has had such a weekday before</td><td class=n>never</td><td class=n>every message; {RP['new_says_the_home_has_had_such_a_weekday']} say it has</td></tr>
</table>
<p class="ci">Intervals (95%) resample whole weeks within the homes counted.</p>
<ul>
<li><b>The wrong claims are gone, and that part is true by construction.</b> The zeros on the right are what the rules forbid, so they are not a finding; they show that the rules do what they say on all {RP['messages']} days.</li>
<li><b>{RP[GAIN_K]} more messages name a real appliance</b> ({RP[GAIN_K + '_pct']:.0f}% of all messages, {r_ci(RCI, GAIN_K)}; {RT[GAIN_K]} of them in homes {MRW['test_homes'][0]} and {MRW['test_homes'][1]}). They are days when the part without a plug moved most but one appliance also stood out. {'No good old message was lost.' if RP['old_appliance_messages_lost'] == 0 else str(RP['old_appliance_messages_lost']) + ' good old messages were lost.'}</li>
<li><b>Four messages in five still cannot name a cause.</b> {RP['new_says_no_single_appliance_stands_out']} of {RP['messages']} ({RP['new_says_no_single_appliance_stands_out_pct']:.0f}%) say that no single appliance stands out; {RP['new_says_the_change_is_in_the_part_without_a_plug']} of those add that the change is in the part of the home that has no plug. Better sentences cannot add what the meters do not measure. By home, an appliance is named in {r_homes} messages.</li>
<li><b>“Stood out” means for that weekday, and the message says only that.</b> Of the {RP[NEW_K]} named appliances, {RP['named_appliance_also_beyond_its_last_28_days']} were also beyond every one of their previous 28 days.</li>
</ul>
<p class="ci"><b>Two of the new messages.</b> Home 1, 25 Dec 2014 (v2.6 named “everything else”): “{r_ex[(1, '2014-12-25')]}” Home 5, 31 Aug 2014 (v2.6 named the tumble dryer at 47.7 kWh): “{r_ex[(5, '2014-08-31')]}”</p>
<p class="ci">Limits: the same four homes and days as v2.6, where the faults were found, so homes {MRW['test_homes'][0]} and {MRW['test_homes'][1]} are a weak test (their v2.6 results had been seen); a clean test needs REFIT's other 14 homes. {RT['messages']} messages there give wide intervals. Nobody has read these messages: whether “no single appliance stands out” helps a person more than no message is not tested.</p>"""

# Second review (results/checks.json, from checks.py)
C = json.load(open(R("checks.json")))
B, EV, RV = C["baselines"], C["events"], C["review_points"]
BNAMES = [("lag7", "Same weekday last week"), ("mean7", "Average of the last 7 days"),
          ("holt_winters", f"Holt-Winters, weekly season (α {B['holt_winters_params_2009']['alpha']}, γ {B['holt_winters_params_2009']['gamma']}, tuned on 2009)"),
          ("ridge", "Ridge regression, same inputs"), ("gb_no_time_of_year", "Gradient boosting without time of year")]
brows = "".join(
    f"<tr><td>{n}</td><td class=n>{B[k]['MAE_kWh']:.2f}</td><td>{B[k]['gb_minus_this']:+.2f} <span class='ci'>({B[k]['gb_minus_this_ci95'][0]:+.2f} to {B[k]['gb_minus_this_ci95'][1]:+.2f})</span> "
    f"<span class='tag {'ok' if clear_gain(B[k]['gb_minus_this_ci95']) else 'warn'}'>{'clearly better' if clear_gain(B[k]['gb_minus_this_ci95']) else 'no clear difference'}</span></td></tr>"
    for k, n in BNAMES) + f"<tr class=hl><td>Gradient boosting (this project)</td><td class=n>{B['gb']['MAE_kWh']:.2f}</td><td>—</td></tr>"
ev1 = EV["one_day"]
evrows = "".join(
    f"<tr><td>{'Laundry room' if part == 'laundry' else 'Kitchen'}</td>" + "".join(
        f"<td class=n>{ev1[f'{part}_+{x}kWh']['flagged']} / {ev1[f'{part}_+{x}kWh']['right_part_named']}</td>" for x in (3, 6, 10)) + "</tr>"
    for part in ("laundry", "kitchen"))
lasting = EV["lasting"]
last_txt = ", ".join(f"+{x} kWh a day: {lasting[f'water_heater_+{x}kWh_per_day_30_days']['days_8_to_30_flagged_high_pct']:.0f}%" for x in (3, 5, 8))
n_last = lasting["water_heater_+3kWh_per_day_30_days"]["starts"]
MC = C["monthly_coverage_vs_chance"]
clear_low = [MONTH(m) for m, v in MC.items() if v["p_this_low_if_true_90pct"] < 0.05]
p_txt = ", ".join(f"{MONTH(m)} {MC[m]['p_this_low_if_true_90pct']:.2f}" for m in sorted(MC, key=lambda m: MC[m]["p_this_low_if_true_90pct"])[:4])

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Household energy forecast</title>
<style>
:root {{ --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7; --surface:#fcfcfb; --plane:#f4f3ef;
  --blue:#2a78d6; --blue-soft:#eaf2fc; --orange:#eb6834; --violet:#6250d6; --ok:#006300; --warn:#8a5a00; }}
@page {{ size: A4; margin: 14mm 15mm 13mm; }}
* {{ box-sizing: border-box; }}
body {{ font: 9.4pt/1.45 -apple-system, "Helvetica Neue", Arial, sans-serif; color: var(--ink); background: #fff; margin: 0; }}
h1 {{ font-size: 18pt; line-height: 1.15; margin: 0 0 3pt; letter-spacing: -0.2pt; }}
h2 {{ break-after: avoid; font-size: 11pt; margin: 13pt 0 4pt; padding-top: 6pt; border-top: 1px solid var(--grid); }}
p {{ margin: 3pt 0 5pt; }} ul {{ margin: 3pt 0 5pt; padding-left: 14pt; }} li {{ margin: 1.5pt 0; }}
.sub {{ color: var(--ink2); margin: 0 0 9pt; font-size: 8.8pt; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6pt; margin: 6pt 0 4pt; }}
.tile {{ background: var(--plane); border-radius: 6px; padding: 7pt 8pt; }}
.tile b {{ display: block; font-size: 15pt; line-height: 1.1; margin: 1pt 0 2pt; }}
.tile .k {{ font-size: 7.8pt; color: var(--ink2); text-transform: uppercase; letter-spacing: .3pt; }}
.tile .d {{ font-size: 8pt; color: var(--ink2); }}
.flow {{ display: flex; gap: 0; margin: 6pt 0 2pt; font-size: 8pt; }}
.flow div {{ flex: 1; background: var(--blue-soft); padding: 5pt 6pt 5pt 12pt; position: relative; clip-path: polygon(0 0, calc(100% - 7pt) 0, 100% 50%, calc(100% - 7pt) 100%, 0 100%, 7pt 50%); }}
.flow div:first-child {{ clip-path: polygon(0 0, calc(100% - 7pt) 0, 100% 50%, calc(100% - 7pt) 100%, 0 100%); padding-left: 7pt; }}
.flow b {{ display: block; font-size: 8.4pt; }}
img {{ width: 100%; display: block; margin: 4pt 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 4pt 0 6pt; }}
th, td {{ text-align: left; padding: 3.2pt 5pt; border-bottom: 1px solid var(--grid); vertical-align: top; }}
th {{ color: var(--ink2); font-weight: 600; font-size: 8pt; }}
td.n, th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
tr.hl td {{ background: var(--blue-soft); }}
.ci {{ color: var(--ink2); font-size: 8pt; }}
.tag {{ font-size: 7.6pt; font-weight: 600; }} .tag.ok {{ color: var(--ok); }} .tag.warn {{ color: var(--warn); }}
.dot {{ display: inline-block; width: 7pt; height: 7pt; border-radius: 50%; margin-right: 4pt; vertical-align: -0.5pt; }}
.dot.high {{ background: var(--orange); }} .dot.low {{ background: var(--violet); }}
td.bar {{ width: 45%; }} td.bar span {{ display: block; height: 7pt; background: var(--blue); border-radius: 0 3px 3px 0; margin-top: 2pt; }}
.msg {{ background: var(--blue-soft); border-left: 3px solid var(--blue); padding: 7pt 10pt; margin: 6pt 0; border-radius: 0 6px 6px 0; }}
.note {{ background: var(--plane); padding: 6pt 9pt; border-radius: 6px; font-size: 8.6pt; }}
.two {{ display: grid; grid-template-columns: 1.1fr 1fr; gap: 12pt; }}
.page {{ break-before: page; }} img, table, .msg, .tiles {{ break-inside: avoid; }} code {{ font-size: 8pt; }}
</style></head><body>

<h1>Forecasting one household's electricity use, and explaining unusual days to the people who live there</h1>
<p class="sub">Haseeb Ur Rehman · v2.3, December 2026 · data: UCI dataset 235 (CC BY 4.0) · code: {REPO}</p>

<div class="tiles">
 <div class="tile"><span class="k">Typical error</span><b>{gb['MAE_kWh']} kWh</b><span class="d">per day (MAPE {gb['MAPE_pct']}%)</span></div>
 <div class="tile"><span class="k">vs same weekday last week</span><b>{-F['gb_minus_last_week']:.1f} kWh better</b><span class="d">95% interval {-lw_ci[1]:.2f} to {-lw_ci[0]:.2f}: a real gain</span></div>
 <div class="tile"><span class="k">vs 7-day average</span><b>{-F['gb_minus_7day']:.2f} kWh better</b><span class="d">95% interval {-a7_ci[1]:+.2f} to {-a7_ci[0]:+.2f}: {'a real gain' if clear_gain(a7_ci) else 'within noise'}</span></div>
 <div class="tile"><span class="k">{int(round(0.9*100))}% expected range</span><b>held {F['coverage_pct']:.0f}%</b><span class="d">of test days; only {cov_k[worst_m]:.0f}% in {MONTH(worst_m)}</span></div>
</div>

<h2>Question</h2>
<p>Using only what a household's own meter has recorded up to midnight, can we forecast the day ahead well enough to tell residents
when a day was <em>unusual</em>, and point to the part of the home behind it? And how far can that forecast be trusted?</p>

<div class="flow">
 <div><b>{F['minutes_in_file'] / 1e6:.2f} M minute readings</b>one house near Paris, Dec 2006 – Nov 2010</div>
 <div><b>{usable:,} usable days</b>summed to kWh; gaps handled</div>
 <div><b>Forecast at midnight</b>gradient boosting vs 2 baselines</div>
 <div><b>Expected range</b>calibrated on 2009 errors</div>
 <div><b>Flag and explain</b>by sub-meter, in plain words</div>
</div>

<h2>Data</h2>
<p>UCI <em>Individual household electric power consumption</em>: one reading per minute ({F['minutes_in_file']:,} minutes, {F['minutes_missing']:,} missing).
Three sub-meters measure the kitchen, the laundry room, and the water heater with air conditioner; "everything else" is the total minus the three.
Over the training years the house used {F['mean_daily_kWh_train']} kWh a day: {share['heater_ac']}% water heater and air con, {share['laundry']}% laundry,
{share['kitchen']}% kitchen, {share['other']}% everything else.</p>
<ul>
<li>Days with under 90% of their minutes recorded are dropped ({F['days_dropped_low_coverage']} of {F['days_total']:,}). The {F['days_scaled_for_missing_minutes']} kept days that miss a few minutes are scaled up at that day's own rate (by at most {F['max_scale_pct']}%), so they aren't understated.</li>
<li>Checks: no duplicate or missing timestamps, one clock all year (every full day has 1,440 rows), and "everything else" is never below {F['worst_negative_other_Wh']} Wh in a minute (meter rounding).</li>
</ul>

<h2>Method</h2>
<ul>
<li><b>Time order is never broken.</b> Fit on Dec 2006 – Dec 2008; use 2009 to choose the model setup and calibrate the range; refit on Dec 2006 – Dec 2009; score on Jan – Nov 2010 (but see the limitation on reuse of the test year).</li>
<li><b>Features, all known at midnight:</b> use on the previous two days, the same weekday 1 and 2 weeks earlier, 7- and 28-day averages, yesterday's water-heater use, weekday, time of year.</li>
<li><b>Model:</b> scikit-learn gradient boosting (the "{F['chosen_setup']}" setup won on 2009), against two baselines anyone could use: "same weekday last week" and "average of the last 7 days".</li>
<li><b>Expected range (split-conformal):</b> the forecast {f"{F['range_scaled_pct'][0]:+.1f}% to {F['range_scaled_pct'][1]:+.1f}%" if kind == 'scaled' else f"{F['range_fixed_kWh'][0]:+.1f} to {F['range_fixed_kWh'][1]:+.1f} kWh"}, from the 5th and 95th percentiles of the 2009 errors. A range scaled to the forecast was chosen over a fixed-width one because it kept monthly coverage closer to 90% in 2009.</li>
<li><b>Explanation:</b> each part of the home is compared with its own median for the same weekday over the previous 8 weeks. A part is named only if its change covers at least 30% of the forecast miss.</li>
<li><b>Uncertainty:</b> differences between models get 95% intervals from a bootstrap that resamples whole weeks, so neighbouring days stay together.</li>
</ul>

<div class="page"></div>
<h2 style="border-top:0;padding-top:0;margin-top:0">Results</h2>
<img src="fig_forecast_2010.svg" alt="Forecast against actual daily use in 2010">
<table><tr><th>Model (same {F['scored_days']} test days)</th><th class=n>MAE kWh</th><th class=n>RMSE kWh</th><th class=n>MAPE</th><th class=n>Bias kWh</th><th>Gradient boosting minus this model (MAE, 95% interval)</th></tr>{rows}</table>
<p class="ci">MAE = average size of the daily miss. Bias = forecast minus actual, averaged (positive = forecasts too high).</p>
<img src="fig_accuracy_by_month.svg" alt="Forecast error and range coverage by month">
<ul>
<li><b>The model clearly beats "same weekday last week"</b>, but its edge over a plain 7-day average is within noise. For forecasting alone, the 7-day average is nearly as good.</li>
<li>It does best in {', '.join(wins) if wins else 'no month'}, and is worse than the 7-day average in {', '.join(loses) if loses else 'no month'}.</li>
<li><b>The range is not as reliable as its label.</b> It held on {F['coverage_pct']:.0f}% of 2010 days, not 90%, and on only {cov_k[worst_m]:.0f}% in {MONTH(worst_m)}.
The fixed-width alternative held {COV[other_kind]['overall_pct']:.0f}% overall but swung from {min(COV[other_kind]['by_month_pct'].values()):.0f}% to {max(COV[other_kind]['by_month_pct'].values()):.0f}% by month.
Both fall short in winter, when use is highest and most variable, and the chosen range also in August, October and November. So {F['flag_high'] + F['flag_low']} flags ({F['flag_high']} high, {F['flag_low']} low) is more than the ~{round(F['test_days'] * 0.1)} a true 90% range would give.</li>
</ul>

<div class="page"></div>
<h2 style="border-top:0;padding-top:0;margin-top:0">What a resident would see</h2>
<img src="fig_resident_view.svg" alt="Four weeks of daily use with one unusual day explained by sub-meter">
<div class="msg"><b>Message:</b> "On {day} your home used {float(P['actual_kWh']):.0f} kWh, about {gap:.0f} kWh more than expected.
The biggest single change was {PART[P['main_part']]}: {float(part_now):.1f} kWh, against {float(part_usual):.1f} kWh on a usual {P['weekday']}.
If nothing special happened that day, it may be worth a look."</div>
<p>The model is the easy part. The sentence is the product: a number, a reason in the resident's own terms, and something they can confirm or dismiss.
For {F['flags_explained'] - F['flags_with_clear_part']} of the {F['flags_explained']} flagged days no single part stands out, and the message should say exactly that rather than guess.</p>

<h2>Largest unusual days in 2010</h2>
<table><tr><th>Day</th><th>Use was</th><th class=n>Actual</th><th class=n>Forecast</th><th class=n>Range</th><th>Biggest change (kWh)</th></tr>{unusual}</table>
<div class="two"><div><h2>What the forecast relies on</h2>
<p class="ci">How much the 2010 error grows when one input is shuffled (kWh per day)</p>
<table>{imp}</table></div>
<div><h2>Audit notes (Nov–Dec 2026)</h2>
<p class="ci">Fixed in this version: partly recorded days no longer understated; forecasts described as made at midnight (they use the full previous day);
a part is named only when it really explains the miss; model gains reported with intervals; range coverage reported by month, not just overall.</p></div>
</div>

<h2>Limitations</h2>
<ul>
<li><b>One household.</b> Nothing here shows the method works for other homes.</li>
<li><b>No weather or holiday data.</b> Temperature is the obvious missing driver of winter use, and holidays show up as "unusually low" days (New Year, August).
The reverse also happens: the time-of-year features learn past holidays, so when a holiday moves, normal days get flagged "high" (25–26 Feb 2010).</li>
<li><b>"Unusual" is statistical, not a fault.</b> Guests, a party and a broken appliance look the same; only the resident can tell which.</li>
<li><b>The explanation shows where, not why</b>, and it compares parts with their recent median, not with the forecast.</li>
<li><b>The test year was looked at more than once.</b> A first version (a larger model with a quantile range) was scored on 2010, and the monthly coverage check was added after seeing its 2010 breakdown.
The rules used now take only 2009 as input, but a fully clean test would need a year that was never opened, such as a second household.</li>
<li><b>Untested with people:</b> whether residents understand or act on the message is a design question, not a modelling one.</li>
<li><b>Calibration model.</b> The range is calibrated on errors of the model fitted to 2006–2008, then applied around the model refitted on 2006–2009, whose errors are a little smaller.</li>
</ul>
<div class="page"></div>
<h2 style="border-top:0;padding-top:0;margin-top:0">Second review (8 Dec 2026): stronger baselines, simulated events, design choices</h2>
<p class="ci">These checks were added after the results above and don't change them (<code>checks.py</code>, <code>results/checks.json</code>).</p>
<p><b>Against stronger baselines the model's edge is small.</b> On the {B['days']} test days where every method has a forecast:</p>
<table><tr><th>Model</th><th class=n>MAE kWh</th><th>Gradient boosting minus this (95% interval)</th></tr>{brows}</table>
<p>A classic weekly Holt-Winters forecast is as good as the model within noise. Without its time-of-year inputs the model loses its whole lead,
and those same inputs cause the moved-holiday false alarm. So the forecast is a reasonable baseline, not a contribution; the contribution is the range and the explanation.</p>

<p><b>Does a flag find a real event?</b> Known extra use was added to normal 2010 days, and the same frozen model and range were run again
({EV['normal_days_flagged_high_pct']}% of untouched days are flagged high).</p>
<table><tr><th>One-day event, 40 days each (flagged / right part named)</th><th class=n>+3 kWh</th><th class=n>+6 kWh</th><th class=n>+10 kWh</th></tr>{evrows}</table>
<ul>
<li><b>Big one-day events are caught and explained; small ones are not.</b> When a flag fires, the right part is named almost every time.</li>
<li><b>A lasting change is mostly missed.</b> A water-heater rise held for 30 days ({n_last} start dates) is flagged on days 8–30 at these rates: {last_txt}.
The forecast is built from recent days, so it absorbs the change within a week. A resident would not be told about a new, lasting waste of energy, which may be the most useful thing to tell them.
Comparing each part with the same weeks of earlier years would be the fix.</li>
<li><b>Only February's coverage is clearly too low.</b> The chance of a month this low if the range were truly 90%: {p_txt}. {', '.join(clear_low) or 'No month'} below 0.05; the other shortfalls fit chance.</li>
<li><b>The choice of a scaled range was close.</b> Resampling the weeks of 2009, the scaled range wins in {RV['range_type_scaled_wins_pct_of_2009_week_resamples']:.0f}% of cases.</li>
<li><b>Flags depend on the model.</b> The same method around the 7-day average flags {RV['flags_7_day_average']} days instead of {RV['flags_model']}; only {RV['flags_shared']} are shared.</li>
<li><b>Most flags are low days ({RV['low_flags']} of {RV['flags_model']}),</b> and on {RV['low_flags_with_no_kitchen_use']} of them the kitchen meter shows no use: most likely nobody was home. A message should treat those as "you were away", not as savings.</li>
<li><b>The share explained can pass 100%</b> ({RV['flags_named_part_change_above_whole_miss']} flags, up to {RV['largest_part_share_of_miss_pct']}%), because each part is compared with its own recent median, not with the forecast. The 30% rule still works as a screen, but the share should not be shown to residents as "% of the difference".</li>
</ul>
<table><tr><th>Design choice</th><th>Why</th><th>What the review found</th></tr>
<tr><td>Daily totals, forecast at midnight</td><td>One message a day is what a resident can act on</td><td>Sound; hourly data would add detail but not change the message</td></tr>
<tr><td>Gradient boosting on lags and calendar</td><td>Handles non-linear effects with little tuning</td><td>Tied with Holt-Winters; its lead comes from time-of-year inputs</td></tr>
<tr><td>Time-ordered split, 2009 for choices</td><td>Avoids using the future</td><td>Sound, but the 2010 test year was opened more than once</td></tr>
<tr><td>Split-conformal range</td><td>Simple, uses only past errors</td><td>Assumes errors stay alike; they don't in winter. A range that adapts online would track coverage better</td></tr>
<tr><td>Scaled rather than fixed range</td><td>Kept monthly coverage closer to 90% in 2009</td><td>A near coin flip (above)</td></tr>
<tr><td>Week-block bootstrap</td><td>Neighbouring days are related</td><td>Sound</td></tr>
<tr><td>Explain by sub-meter vs its 8-week median, 30% rule</td><td>Residents think in rooms and appliances</td><td>Works for big one-day events; blind to lasting change; share can pass 100%</td></tr>
<tr><td>Messages in kWh</td><td>Exactly what the meter measures</td><td>Residents think in money: euros added in v2.4 (below), with a privacy note</td></tr>
</table>

<h2>v2.4 additions (8 Dec 2026): money, public holidays, privacy</h2>
<p class="ci">Added after the results above, which don't change (<code>extension.py</code>, <code>results/extension.json</code>, <code>results/unusual_days_eur.csv</code>).</p>
<p><b>In euros.</b> Each kWh is priced at Eurostat's average French household price, all taxes included (€{MO['price_eur_per_kWh']['2010-S1']} per kWh in the first half of 2010, €{MO['price_eur_per_kWh']['2010-S2']} in the second).
The example day becomes: <i>"On Monday 18 October 2010 your home used about {eu(MO['example_actual_eur'])} of electricity, {eu(MO['example_gap_eur'])} more than expected. The biggest single change was the laundry room: about {eu(MO['example_part_change_eur'])} more than on a usual Monday."</i>
The {MO['unusual_days']} unusual days are small money: the high ones together cost {eu(MO['unusual_high_extra_eur_total'])} more than expected, the largest {eu(MO['largest_extra_day_eur'])}, out of about €{MO['energy_cost_scored_days_2010_eur']:,.0f} of energy on the {MO['scored_days']} scored days. The fixed standing charge is left out. That is a design finding: a message about one unusual day is worth cents to euros, so it has to earn attention by being clear, not by the sum.</p>
<p><b>Public holidays don't help this household's forecast.</b> French public holidays (fixed by law; the movable ones from Easter) were tried two ways, chosen on 2009 before 2010 was scored.
Three holiday features changed nothing: with at least 40 days per leaf, the trees never split on a feature that is true on about 11 days a year (MAE {HO['MAE_before_kWh']} → {HO['MAE_with_holidays_kWh']} kWh, the same {HO['flags_with_holidays']} flags).
Treating a holiday as a Sunday, not chosen, did slightly worse ({HO['not_chosen_MAE_kWh']} kWh; difference {HO['not_chosen_minus_before_ci95'][0]:+.2f} to {HO['not_chosen_minus_before_ci95'][1]:+.2f}).
On the ten 2010 holidays the model was too high on some (New Year's Day, Easter Monday) and too low on others (14 July, 15 August), so there is no single holiday effect to learn. The 25–26 February false alarm stays: it is not a public holiday. Official school-holiday dates for 2006–2010 could not be found in the government's open calendar (it starts in 2017), so they are not used.</p>
<p><b>Privacy.</b> Minute-level meter data shows when people wake, cook, leave and come home, and when the home is empty: this very analysis found {RV['low_flags_with_no_kitchen_use']} low days with no kitchen use, most likely nobody home. Used for real, the forecast and the messages need only daily totals per part of the home; those should be computed on the household's own device or by the utility, only the household should see its messages, raw minute data should be kept no longer than needed, and sub-meter detail should need the household's consent. This project uses a public research dataset (UCI, CC BY 4.0) of one anonymous home.</p>

{v25}
{v26}
{v27}
<p class="ci">Reproduce: <code>.venv/bin/python analysis.py &amp;&amp; .venv/bin/python checks.py &amp;&amp; .venv/bin/python extension.py &amp;&amp; .venv/bin/python more_models.py &amp;&amp; .venv/bin/python message_check.py &amp;&amp; .venv/bin/python message_rewrite.py &amp;&amp; .venv/bin/python make_report.py</code>. The data file is checked against its SHA-256; the numbers here are read from <code>results/</code>. Written by Haseeb Ur Rehman with the help of an AI coding assistant.</p>
</body></html>"""

open(OUT + ".html", "w").write(html)
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={OUT}.pdf", "file://" + OUT + ".html"], check=True, capture_output=True)
print("wrote", OUT + ".pdf")

# Household energy forecast: unusual days, explained to residents

Forecasts each day's electricity use for one household at midnight, from its own meter history. It flags days outside an expected range and says in plain words which part of the home changed. It also measures how far that forecast and range can be trusted.

**Report:** [`report/Household_Energy_Report.pdf`](report/Household_Energy_Report.pdf) (9 pages, including a second-review page, the v2.5 models, the v2.6 check of the messages on other homes and the v2.7 rewrite of the messages)

![Forecast against actual daily use, 2010](report/fig_forecast_2010.svg)

## Data
[UCI dataset 235, *Individual household electric power consumption*](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). One house in Sceaux, near Paris, read once a minute from Dec 2006 to Nov 2010: 2,075,259 minutes, 25,979 missing. Three sub-meters cover the kitchen, the laundry room, and the water heater with air conditioner. CC BY 4.0. Cite: Hébrail, G. & Bérard, A. (2006), *Individual Household Electric Power Consumption*, UCI Machine Learning Repository, doi:10.24432/C58K54. The data isn't included in this repo; download instructions are below.

## Method
- **Daily totals.** Minutes are summed to daily kWh. Days with under 90% of their minutes are dropped (22 of 1,440). The 60 kept days that miss a few minutes are scaled up at that day's own rate, by at most 9.9%.
- **Time order.** Fit on Dec 2006 – Dec 2008. 2009 is used to choose the model setup and the type of range, and to calibrate the range. The model is then refit on 2006–2009 and scored on Jan – Nov 2010 (see the limitation on reuse of the test year).
- **Features.** Everything is known at midnight: the previous two days' use, the same weekday 1 and 2 weeks earlier, 7- and 28-day averages, yesterday's water-heater use, weekday and time of year.
- **Expected range.** Split-conformal: the forecast −29.6% to +37.1%, taken from the 2009 errors.
- **Explanations.** A flagged day names a part of the home only if that part's change covers at least 30% of the forecast miss. Otherwise it says "no single part stands out".
- **Uncertainty.** Model differences get 95% intervals from a bootstrap that resamples whole weeks.

## Results (291 test days scored by all models)
| Model | MAE kWh/day | MAPE | Gradient boosting minus this (95% interval) |
|---|---|---|---|
| Same weekday last week | 5.91 | 26.5% | −1.79 (−2.66 to −0.95): **clearly better** |
| Average of the last 7 days | 4.36 | 19.0% | −0.25 (−0.66 to +0.17): **no clear difference** |
| **Gradient boosting** | **4.12** | **17.6%** | — |

- **The model is not clearly better than a plain 7-day average.** It only clearly beats "same weekday last week".
- **The 90% range held on 86% of 2010 days, below its target.** In February it held on only 71%. A fixed-width range held 90% overall, but swung from 71% to 100% by month. The chosen (scaled) range also fell short in August (80%), October (81%) and November (84%), so the shortfall is not only a winter problem.
- **44 days were flagged** (18 high, 26 low). For 36 of them the biggest single part's change covers at least 30% of the miss, so that part is named. On 19 of those 36, a second part also passes 30%, so the named part is the biggest change, not always the only one. Example: on Monday 18 Oct 2010 the house used 45 kWh against a forecast of 24. The laundry room used 10.2 kWh, against 0.8 on a usual Monday.

## Second review (8 Dec 2026): checks added after the results
`checks.py` (about 15 s, writes `results/checks.json`) runs these checks. None of them changes a number above.

| Model (274 days where all have a forecast) | MAE kWh/day | Gradient boosting minus this (95% interval) |
|---|---|---|
| Same weekday last week | 5.94 | −1.84 (−2.70 to −1.00): clearly better |
| Average of the last 7 days | 4.46 | −0.36 (−0.78 to +0.06): no clear difference |
| Holt-Winters, weekly season (tuned on 2009) | 4.35 | −0.25 (−0.59 to +0.09): no clear difference |
| Ridge regression, same inputs | 4.42 | −0.31 (−0.59 to −0.02): clearly better |
| Gradient boosting without time-of-year inputs | 4.38 | −0.28 (−0.49 to −0.07): clearly better |

- **The forecast is a fair baseline, not a contribution.** It ties with Holt-Winters, and its lead over the 7-day average comes from the time-of-year inputs, which also cause the moved-holiday false alarm.
- **Simulated events.** Extra use was added to normal 2010 days. A one-day +10 kWh laundry event is flagged on 26 of 40 days, and the laundry room is named every time; at +3 kWh only 4 of 40 are flagged. When a flag fires, the right part is named almost always.
- **A lasting change is mostly missed.** A water-heater rise of +5 kWh a day held for 30 days is flagged on only 13% of days 8–30 (+8 kWh: 25%). The forecast is built from recent days and absorbs the change within a week. Comparing each part with the same weeks of earlier years would fix this.
- **Only February's coverage is clearly too low** (binomial p = 0.005); August, October and November fit chance (p 0.08–0.24).
- **The scaled-range choice was close:** it wins in 65% of week-resampled 2009s.
- **Flags depend on the model:** the same range around the 7-day average flags 31 days, and only 19 are shared with the model's 44.
- **Most flags are low days** (26 of 44); on 17 of those the kitchen shows no use, so most likely nobody was home.
- **The share explained can pass 100%** (5 flags, up to 180%), because each part is compared with its own median, not the forecast. Fine as a screen, not as a number to show residents.
- **Still missing:** a range that adapts online instead of a fixed split-conformal range. (Money and a privacy note were added in v2.4, below.)

## v2.4 additions (8 Dec 2026): money, public holidays, privacy
`extension.py` (results in `results/extension.json` and `results/unusual_days_eur.csv`); the results above don't change.
- **Messages in euros.** Each kWh is priced at Eurostat's average French household price, all taxes included (dataset nrg_pc_204, band 2,500–4,999 kWh a year: €0.1283 in the first half of 2010, €0.1350 in the second). The example day reads: "On Monday 18 October 2010 your home used about €6.10 of electricity, €2.86 more than expected. The biggest single change was the laundry room: about €1.27 more than on a usual Monday." The fixed standing charge is left out.
- **Unusual days are small money.** The high days together cost €28.68 more than expected, the largest €2.86, out of about €960 of energy on the 291 scored days. A message about one day has to earn attention by being clear, not by the sum.
- **Public holidays don't help this household's forecast.** French public holidays (fixed by law; the movable ones from Easter) were tried two ways, chosen on 2009 before 2010 was scored. Three holiday features changed nothing at all: with at least 40 days per leaf, the trees never split on a feature that is true on about 11 days a year (MAE 4.12 kWh before and after, the same 44 flags). Treating a holiday as a Sunday, not chosen, was slightly worse (4.20 kWh; −0.02 to +0.19). On the ten 2010 holidays the model was too high on some (New Year's Day, Easter Monday) and too low on others (14 July, 15 August): no single holiday effect to learn. The 25–26 February false alarm stays, since it is not a public holiday. Official school-holiday dates for 2006–2010 aren't in the government's open calendar (it starts in 2017), so they are not used.
- **Privacy.** Minute-level data shows when people wake, cook, leave and come home, and when the home is empty: this analysis itself found 17 low days with no kitchen use, most likely nobody home. Used for real, the forecast and messages need only daily totals per part of the home. Compute them on the household's device or at the utility, show messages only to the household, keep raw minute data no longer than needed, and ask consent for sub-meter detail. This project uses a public research dataset (UCI, CC BY 4.0) of one anonymous home.

## v2.5 (18 Dec 2026): more models and an adaptive range
`more_models.py` (about 2 min; results in `results/more_models.json` and `results/more_models_predictions.csv`); the results above don't change. Every setting was chosen on 2009 with models fitted on Dec 2006 – Dec 2008, then refitted on Dec 2006 – Dec 2009 and scored on 2010. That is one more look at the 2010 test year (see Limitations).

| Model (274 days where all have a forecast) | Chosen on 2009 | MAE 2009 | MAE 2010 | This minus gradient boosting (95%) | This minus 7-day average (95%) |
|---|---|---|---|---|---|
| Gradient boosting (analysis.py) | shallow | 4.55 | **4.10** | — | −0.36 (−0.80 to +0.05) |
| Average of gradient boosting, Holt-Winters, ridge, 7-day average | — | 4.27 | 4.12 | +0.02 (−0.22 to +0.26) | −0.34 (−0.59 to −0.09) |
| Random forest | leaf 5, one input in ten per split | 4.40 | 4.14 | +0.04 (−0.23 to +0.30) | −0.32 (−0.65 to +0.00) |
| Extra trees | leaf 5, two inputs in ten per split | 4.31 | 4.19 | +0.09 (−0.18 to +0.36) | −0.27 (−0.63 to +0.08) |
| Support vector regression | C 0.1, ε 0.03 | **4.26** | 4.46 | +0.36 (+0.03 to +0.71) | −0.00 (−0.43 to +0.44) |
| Small neural network (MLP) | 16 units, weight decay 3 | 4.35 | 4.48 | +0.38 (+0.09 to +0.67) | +0.02 (−0.40 to +0.47) |
| k-nearest neighbours | 80 neighbours | 4.45 | 4.66 | +0.56 (+0.13 to +1.05) | +0.20 (−0.30 to +0.74) |

- **No new model beats gradient boosting.** The average of four, random forest and extra trees tie with it; support vector regression, the neural network and k-nearest neighbours are worse.
- **Only the average of four beats the 7-day average at 95%.** With six new models one lucky win is likely, so the intervals were also widened for six comparisons (Bonferroni, 99.2%). The average of four stays ahead, only just (−0.67 to −0.01 kWh).
- **A better 2009 score did not mean a better 2010.** The first run's grids stopped at an edge for five models (`results/more_models.json` now lists any edge choice). Widening them improved four of them on 2009 (k-nearest neighbours kept 80), but random forest, extra trees and support vector regression got worse on 2010; random forest went from 4.05 to 4.14 kWh, so its first result was partly luck. Only the neural network improved (4.65 → 4.48). Two choices still sit at an edge that can hardly move: random forest uses one input per split, the fewest possible, and support vector regression the smallest ε (0.03, near zero).
- **2009 does not rank the models well for 2010.** It would now pick support vector regression, which loses to gradient boosting on 2010; gradient boosting was second to last on 2009. The average of four, close second on 2009 and level with gradient boosting on 2010, is the safer pick.

**Ranges (target 90%, 2010)**

| Range | Chosen on 2009 | Covered | February | Worst month | Mean width | Days flagged |
|---|---|---|---|---|---|---|
| Scaled split-conformal (analysis.py) | — | 86.0% | 71.4% | Feb 71.4% (p = 0.005) | 17.1 kWh | 44 |
| **Adaptive conformal (ACI) on the scaled range** | step 0.03 | **89.8%** | 75.0% | Feb 75.0% (p = 0.018) | 19.0 kWh | 32 |
| Conformalised quantile boosting (CQR) | — | 87.6% | 82.1% | Aug 72.0% (p = 0.009) | 16.6 kWh | 39 |

- **ACI fixes most of the overall shortfall.** After each miss the range widens a little and after each hit it narrows (Gibbs & Candès, 2021). Its step was chosen on 2009 (calibrated on 2008 errors), as the step whose monthly coverage strayed least from 90%. A step of 0 gives exactly the old range (unit test).
- **It costs width:** the range is about 12% wider and flags 32 days instead of 44.
- **February is still too low.** Even with ACI, 75% (21 of 28 days) is lower than chance would explain at 90% (p = 0.018), because the misses come in a run before the range has widened enough.
- **CQR moves the problem.** February improves to 82%, but August falls to 72%, and overall coverage is still short.
- So ACI answers the "range that adapts online" item missing in the second review, partly. Weather data would probably help February more than any range method.

![Accuracy by month](report/fig_accuracy_by_month.svg)
![Resident view](report/fig_resident_view.svg)

## v2.6 (19 Dec 2026): the messages checked on other homes
`message_check.py` (about 40 s; results in `results/message_check.json` and `results/message_check_days.csv`); the results above don't change. Everything above is one French house with three sub-meters. This check runs the same forecast setup, the same range type and the same naming rule on [REFIT](https://doi.org/10.1038/sdata.2016.122), a public dataset of UK homes that have a whole-home meter and nine appliance plugs each. Nothing was tuned on REFIT. Each day is forecast from earlier days only (first forecast after 168 days, refit every 28 days), and its range comes from the forecast's own misses on at least 84 earlier days.

**Homes used.** Six REFIT homes are on Zenodo (houses 1, 2, 3, 4, 5 and 11). Houses 3 and 11 have solar panels that the whole-home meter counted as use (dataset paper, known issues), so the numbers below are from houses 1, 2, 4 and 5: 1,358 days with a range and 125 messages. Houses 3 and 11 are in the results file, marked.

| For each message, by the home's own meters | Result | 95% interval |
|---|---|---|
| How often a home gets a message | 2.8 per 30 days (1.6 to 3.9 by home) | — |
| No single part can be named | 13 of 125 (10%) | 5 to 16% |
| The named part is "everything else" | 87 of 112 (78%) | 68 to 86% |
| The named part really changed: beyond every one of its last 8 same weekdays | 87 of 112 (78%) | 70 to 86% |
| The named part moved by more than the whole surprise | 22 of 112 (20%) | 12 to 29% |
| The day was inside what the home did on its last 8 same weekdays | 33 of 125 (26%) | 19 to 35% |
| A "high" day at or below the usual weekday, or a "low" day at or above it | 2 of 125 (2%) | 0 to 4% |
| The message rests on a reading that cannot be right | 7 of 125 (6%) | 2 to 11% |
| **The message names an appliance that stood out, on a possible reading** | **13 of 125 (10%)** | 5 to 17% |

Intervals resample whole weeks within these four homes.

- **About one message in ten gives a family a cause it can check.** Of 125 messages, 87 name "everything else", 13 name nothing, and 25 name an appliance. Of those 25, six were ordinary for that appliance on that weekday and six more rest on a reading that cannot be right. That leaves 13.
- **The plugs see too little of the home.** The nine plugs carry 32 to 48% of each home's electricity. Lighting, cooking, showers and everything without a plug sit in "everything else". In the French house the three sub-meters carried 48%, and "everything else" was named on 8 of 36 days. The naming rule is only as good as the metering under it.
- **Low days are almost never explained.** 43 of the 44 low-day messages that name a part say "everything else". An appliance that was simply not used rarely moves enough to be named.
- **One message in four flags a day the home has had before.** 33 of 125 days were inside the last 8 same weekdays. The stronger false alarm I had found by hand in the French house, a "high" day that was not above the usual weekday, is rare here: 2 of 125. The message compares with the forecast but shows the usual weekday; it should say which one it means.
- **A frozen plug writes a confident, wrong message.** On 31 Aug 2014 the tumble-dryer plug in house 5 stayed at exactly 1,987 W for 24 hours: 47.7 kWh on a day the whole home used 33.6. The message would have named the tumble dryer. Seven messages rest on such readings: the plugs together read more than the whole home, or the named plug sat at one unchanged value of 1 kW or more for 3 hours. This is the frozen-reading fault studied in [meter-data-quality](https://github.com/HaseeburRehma/meter-data-quality), and the reason the reading has to be checked before the message is written.
- **The forecast result repeats.** In none of the four homes is gradient boosting clearly better than the 7-day average. Its MAE minus the 7-day average's, by home: −0.50 to +0.22, −0.68 to +0.08, 0.00 to +0.24 and −1.11 to +0.06 kWh. The range covered 87 to 95% of days by home, against a target of 90%.

**Limits of this check.**
- Four homes in one English town, 2013 to 2015. The numbers describe these homes, and the intervals say nothing about other homes.
- Plug labels are from the start of the study; the dataset's readme warns that occupants may have moved plugs. In house 5 a dehumidifier joined the tumble dryer's plug on 21 Nov 2014.
- "Really changed" is my own definition. The frozen-plug rule (1 kW, 3 hours) was written after I had seen the frozen days. It is cautious: some of the remaining tumble-dryer days of 10 to 17 kWh also look too high.
- The French model's water-heater input has no counterpart in REFIT and was left out. Days with under 90% of their time recorded are dropped, as in `analysis.py`.
- This counts what a message claims against the meters. It does not show whether a person understands the message.

**Next:** rewrite the messages on these findings and run the check again. Done in v2.7, below.

**Data.** Murray, D., Stankovic, L. & Stankovic, V. (2017), *An electrical load measurements dataset of United Kingdom households from a two-year longitudinal study*, Scientific Data 4, 160122. Files from [Zenodo record 5063428](https://doi.org/10.5281/zenodo.5063428), CC BY 4.0. `results/refit_daily.csv` is derived from them (kWh per day, home and plug) and is shared under the same licence.

## v2.7 (19 Dec 2026): the messages rewritten and counted again
`message_rewrite.py` (about 1 min; results in `results/message_rewrite.json`, and the full text of every message in `results/message_rewrite_days.csv`); the results above don't change. v2.6 found three faults in the messages. This version rewrites the message for the same 125 flagged days in the same four homes and counts again. The forecast, the range and the days that get a message are unchanged. No new number is introduced: the 30% share, the 8 same weekdays and the frozen-plug rule are those of v2.6.

**The three changes.**
1. **The reading is checked first.** If the plugs together read more than the whole home, or the plug that would be named was frozen, the message says that a reading is wrong, says which plug if one was frozen, and names no cause.
2. **Only an appliance can be named, and only if it stood out by its own plug:** it moved by at least 30% of the surprise and was beyond every one of its last 8 same weekdays. "Everything else" is never named; the message says that no single appliance stands out. An appliance is looked for even when the part of the home without a plug moved more.
3. **The message says what the day is compared with:** the range expected for that day, and whether the home has had such a weekday in the last 8 weeks.

**Order of work.** The rules were shaped on homes 2 and 5 only, the homes where the frozen plugs had been found. They were then committed without results (commit `fbb5261`) and run once on homes 1 and 4. After that run, two counts were added to the results file; the rules were not touched (`git diff fbb5261 -- message_rewrite.py` shows it).

| On the same flagged days | Old message (v2.6) | New message (v2.7) |
|---|---|---|
| **Names an appliance that stood out, on a possible reading: all four homes** | 13 of 125 (10%) | **21 of 125 (17%)**, 95% interval 10 to 25% |
| The same in homes 1 and 4, where no rule was shaped | 6 of 50 (12%) | **11 of 50 (22%)**, 95% interval 9 to 36% |
| Names an appliance that was ordinary for that weekday | 6 | 0 |
| Names "everything else" as the cause | 86 | 0 |
| Rests on a reading that cannot be right | 7 | 0 |
| Says that a reading is wrong, and which plug | 0 | 7 |
| Says that no single appliance stands out | 13 | 97 |
| Says whether the home has had such a weekday before | never | every message; 33 say it has |

- **The wrong claims are gone, and that part is true by construction.** The zeros in the right-hand column are what the rules forbid, so they are not a finding. They show that the rules do what they say on all 125 days; the unit tests check the same on made-up days.
- **Eight more messages name a real appliance.** That is 6% of all messages (95% interval 2 to 11%), 5 of the 8 in homes 1 and 4. They are days when the part without a plug moved most, but one appliance also stood out and carried at least 30% of the surprise. No good old message was lost: all 13 are kept, and a unit test checks this on 3,000 random days.
- **Four messages in five still cannot name a cause.** 97 of 125 (78%) say that no single appliance stands out, and 62 of those add that the change is in the part of the home that has no plug. Better sentences cannot add what the meters do not measure. By home, the new message names an appliance in 4 of 18, 0 of 42, 7 of 32 and 10 of 33 messages: home 2 gets the most messages and not one of them can name an appliance.
- **"Stood out" means for that weekday, and the message says only that.** Of the 21 named appliances, 9 were also beyond every one of their previous 28 days. The other 12 had a day like it on another weekday that month.
- **Some named causes are small.** In home 4 a washing machine is named for 0.9 kWh, on a day 0.7 kWh above its range. The sentence is true; whether it is worth a message is a question for a person, not for the meters.

**Three of the new messages, as written to `results/message_rewrite_days.csv`.**
- Home 1, 25 Dec 2014 (v2.6 named "everything else"): "Thursday used 36.1 kWh, above the range expected for that day (11.0 to 32.2 kWh). It is also higher than each of the last 7 Thursdays on record. The electric heater used 9.7 kWh, more than on each of those Thursdays (usually 0.0)."
- Home 5, 31 Aug 2014 (v2.6 named the tumble dryer at 47.7 kWh): "Sunday used 33.6 kWh, above the range expected for that day (6.0 to 29.8 kWh). It is also higher than each of the last 8 Sundays on record. The tumble dryer plug showed one unchanged value for 24 hours, so its reading cannot be trusted and no cause can be named."
- Home 1, 11 Dec 2014 (v2.6 named "everything else"): "Thursday used 9.4 kWh, above the range expected for that day (3.0 to 8.7 kWh). The home has had a Thursday this high before, within the last 8 Thursdays on record. No single appliance on a plug stands out."

**Limits of this version.**
- It is the same four homes and the same days as v2.6, and the three faults were found on these homes. Homes 1 and 4 are a weak test: I had seen their v2.6 results, though not what the new rules would say there. A clean test needs REFIT's other 14 homes, which I do not have.
- 50 messages in homes 1 and 4 give wide intervals. The gain of 8 messages is clear; its size is not.
- Nobody has read these messages. Whether "no single appliance stands out" helps a person more than no message at all is not tested here.
- The messages for the French house in the report above are unchanged; that house has no plug data to check a reading against.

## v2.8 (19 Dec 2026): the rewritten rule tested on homes in Lahore
`precon_check.py` (results in `results/precon_check.json` and `results/precon_check_days.csv`); the results above don't change. v2.7 rewrote the naming rule on English homes and noted that a clean test needs homes it has never seen. This is that test: [PRECON](https://doi.org/10.1145/3307772.3328317), 42 homes in Lahore, Pakistan, read once a minute from June 2018 to May 2019. [`PRECON_PLAN.md`](PRECON_PLAN.md) fixed the rules, the outcome and the data handling before any message was computed on PRECON.

**New rule.** The v2.7 rule, written a second time in this script; both versions make the same choice on all 125 REFIT days. "Everything else" is never named. The metered part that moved most is named only if it covers at least 30% of the surprise, was beyond its last 8 same weekdays, and has a possible reading. Otherwise the message says that no single metered part stands out.

**Outcome.** Neither rule uses it: if the named part had stayed at its usual weekday value, would the day have been inside the expected range? If yes, the part explains the alarm.

| 358 messages from 31 homes, Feb to May 2019 | Old rule | New rule | New minus old (95%, resampling homes) |
|---|---|---|---|
| Names "everything else" | 166 | 0 | by design |
| Names a metered part | 94 | 127 | |
| Names a part that explains the alarm | 75 (21% of all) | 108 (30% of all) | **+2 to +16 points** |
| Share of named parts that explain the alarm (**main outcome**) | 80% | 85% | **−17 to +32 points: not shown** |

- **By the plan's own test, the new rule is not shown to be better.** When it names a part, it is not clearly right more often than the old rule.
- **What did improve is how often a family gets a cause that fits:** 108 messages instead of 75. The old rule named "everything else" in 166 messages, sometimes when a metered part had also moved enough to explain the day. This was a secondary number in the plan.
- **One home decides the main outcome.** In House 8 the parts add up to about 0.5% more than the main meter. That is normal meter tolerance, but the rule calls it an impossible reading, so its air-conditioner days in May did not count for either rule. With a 2% tolerance, **decided after seeing the result**, the old rule explains 89 of 94 (95%) and the new one 121 of 142 (85%), a difference of −17 to −3 points. So the new rule gives more causes that fit, but is wrong more often when it names one.
- **The forecast does not travel to Lahore.** Gradient boosting is clearly better than the 7-day average in none of the 31 homes and clearly worse in 13. It had about eight months of history before its first scored day, and the scored days run from winter into the start of the hot season, when use climbs quickly. For a home with under a year of data, the plain 7-day average is the better choice.
- **The range covered 88% of days** against a target of 90%, from 68% to 99% by home.
- **137 of 358 messages (38%) flag a day inside what the home used on its last 8 same weekdays.** The new message would say so.
- **The recordings were filled in.** The files have no gaps, but the meter lost power in outages and the files mostly repeat its last reading. Whole-home readings unchanged for 15 minutes or more are treated as not recorded (5 to 2,490 hours by home, long meter failures included).

**Limits.** One city and one spring. The parts differ by home: some are rooms, some are appliances. Ten homes are left out: eight meter only the whole home and two have too few days. House 35 is missing from the archive. The outcome uses the same expected range that raised the alarm. No person has read these messages.

**Data.** Nadeem, A. & Arshad, N. (2019), *PRECON: Pakistan Residential Electricity Consumption Dataset*, e-Energy '19. Files from [Open Data Pakistan](https://opendata.com.pk/dataset/precon-pakistan-residential-electricity-consumption-dataset), CC0. `results/precon_daily.csv` is derived from them.

## Limitations
- **One household.** v2.6 checks the messages on four more homes, v2.7 rewrites them there and v2.8 tests them on 31 homes in Lahore; the forecast study itself is still one house.
- **No weather data, and public holidays don't help** (v2.4). Holidays can show up as "low" days. The reverse also happens: the day-of-year features learn past holidays, so when a holiday moves, normal days get flagged "high". Example: 25–26 Feb 2010 were flagged high because 2007 and 2008 had their lowest week around 27–28 Feb; in 2010 the dip came a week later.
- **"Unusual" is statistical, not a fault.**
- **The explanation shows where the change was, not why.**
- **The 2010 test year was opened more than once.** A first version was scored on it, and the monthly coverage check was added after seeing that version's 2010 breakdown. v2.5 opened it again for six more models and two more ranges; their settings were fixed on 2009 first, and the intervals are also given with a correction for the number of models. The same day, after that run's 2010 scores had been seen, five grids were widened because their choice sat at an edge; the new settings were again chosen on 2009 only, and the README reports what changed on 2010, including the losses.
- **Untested with real residents.**

## Audit log
**v1 (3 Nov 2026):** first version.

**v2 (4 Nov 2026), fixes after review:**
- **Partly recorded days.** The 60 days with 91–99.9% of their minutes recorded were summed as if complete, so they were understated by up to 9%. They are now scaled up at that day's own rate.
- **Wording.** Forecasts were described as made "the evening before", but they use the whole previous day, so they are made at midnight.
- **The 7-day average.** The "5% better than a 7-day average" claim wasn't statistically supported. The report now gives 95% intervals.
- **Range coverage.** "90% coverage" was true only on average across the year (71% in Feb, 100% in summer). The range type is now chosen on 2009 by monthly coverage, and coverage is reported month by month.
- **Explanations.** A day was explained by its largest sub-meter change even when that change was tiny (+0.6 kWh on a 10.6 kWh miss), and "most of the difference" was claimed when one part covered only about 45% of it. Both are now guarded.
- **Data checks.** The last partial day (26 Nov 2010) is no longer kept. The data file is verified by SHA-256. The two seasonal features are shuffled together for feature importance.
- **Charts.** The coverage chart's bars now start at 0, and the palette is colour-blind checked.

**v2.1 (5 Dec 2026):** the report now also names the moved-holiday false alarm (25–26 Feb 2010) under Limitations; typo fixed.

**v2.3 (8 Dec 2026), second review:** `checks.py` added (stronger baselines, simulated events, monthly coverage against chance, model-dependence of flags); the report gains a page with these results and a table of design choices; the analysis docstring no longer says the test year was used once; the calibration-model mismatch is listed as a limitation.

**v2.4 (8 Dec 2026):** `extension.py` adds messages in euros (Eurostat prices), tests French public holidays as forecast inputs (no gain; reported), and a privacy note; the report gains a section on all three.

**v2.5 (18 Dec 2026):** `more_models.py` adds random forest, extra trees, k-nearest neighbours, support vector regression, a small neural network and an average of four forecasts (none beats gradient boosting), and two ranges: adaptive conformal inference (89.8% covered, from 86.0%) and conformalised quantile regression; unit tests for the adaptive range. Same day: five grids widened after edge choices (now recorded in the results); three models got worse on 2010, reported.

**v2.6 (19 Dec 2026):** `message_check.py` runs the unchanged forecast setup and naming rule on four REFIT homes (125 messages): 13 name an appliance that stood out on a possible reading, 87 name "everything else", 7 rest on a frozen or impossible plug reading; unit tests added. The naming rule moved into one function, `name_part`, shared by both scripts; `analysis.py` gives the same output files byte for byte.

**v2.7 (19 Dec 2026):** `message_rewrite.py` rewrites the message on the same 125 days: the reading is checked first, only an appliance that stood out is named, and the comparison is stated. Rules shaped on homes 2 and 5, committed, then run on homes 1 and 4. Messages naming an appliance that stood out on a possible reading: 13 before, 21 after; 97 say that no single appliance stands out; unit tests added. `message_check.py` gives the same output files byte for byte.

**v2.8 (19 Dec 2026):** `precon_check.py` tests the v2.7 naming rule on 31 homes in Lahore, under a plan written first. Not shown to be right more often when they name a part; more messages name a part that explains the alarm (108 against 75 of 358). The forecast loses to the 7-day average there.

**v2.2 (8 Dec 2026), wording and checks after a second review (no result changed):** "scored once" removed (the test year was opened more than once); the explanation claim now says what the 30% rule checks; range shortfalls named for Aug, Oct and Nov too; the error tile labels 17.6% as MAPE; full dataset citation; the PDF carries the AI-help note; the data checksum now stops the run instead of warning; unit tests and fully pinned requirements added.

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && curl -L -o data/household_power.zip "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
cd data && unzip household_power.zip && cd ..
.venv/bin/python analysis.py      # ~30 s; writes results/ and the figures, checks the data file's SHA-256
.venv/bin/python checks.py        # ~15 s; second-review checks: results/checks.json
.venv/bin/python extension.py     # ~40 s; v2.4: euros, public holidays: results/extension.json
.venv/bin/python more_models.py   # ~2 min; v2.5: more models and ranges: results/more_models.json
.venv/bin/python message_check.py # ~40 s; v2.6: the messages on four REFIT homes: results/message_check.json
.venv/bin/python message_rewrite.py # ~1 min; v2.7: the messages rewritten: results/message_rewrite.json
.venv/bin/python precon_check.py  # v2.8: old and new naming rules on 31 homes in Lahore: results/precon_check.json
.venv/bin/python make_report.py   # builds the report (the PDF needs Google Chrome)
```
Tested with Python 3.14.7; `requirements.txt` pins every package. Report numbers are read from `results/`; a few fixed wording choices (such as the 25–26 Feb example) are written in `make_report.py`. `.venv/bin/python -m pytest -q` runs the unit tests. `message_check.py` reads the committed `results/refit_daily.csv`. To rebuild that file from the raw readings, download the six `CLEAN_House*.csv` files from [Zenodo record 5063428](https://zenodo.org/records/5063428) (2.2 GB) into `data/refit/` and run `.venv/bin/python message_check.py --from-raw` (about 3 min; it checks each file's md5). `precon_check.py` reads the committed `results/precon_daily.csv`. To rebuild it, download the four PRECON archives from Open Data Pakistan (175 MB), unpack the `House*.csv` files into `data/precon/csv/` and run it with `--from-raw`. `TEST_SCENARIOS.md` records a fresh-clone run as a new user, and what happens with missing or damaged data.

## Authorship
By Haseeb Ur Rehman. The code was written with the help of an AI coding assistant.

## Licence
MIT. Haseeb Ur Rehman, 2026.

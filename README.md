# Household energy forecast: unusual days, explained to residents

Forecasts each day's electricity use for one household at midnight, from its own meter history. It flags days outside an expected range and says in plain words which part of the home changed. It also measures how far that forecast and range can be trusted.

**Report:** [`report/Household_Energy_Report.pdf`](report/Household_Energy_Report.pdf) (6 pages, including a second-review page)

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
- **Still missing:** money (messages are in kWh only), a privacy note (minute data reveals daily routines), and a range that adapts online instead of a fixed split-conformal range.

![Accuracy by month](report/fig_accuracy_by_month.svg)
![Resident view](report/fig_resident_view.svg)

## Limitations
- **One household.**
- **No weather or holiday data.** Holidays show up as "low" days. The reverse also happens: the day-of-year features learn past holidays, so when a holiday moves, normal days get flagged "high". Example: 25–26 Feb 2010 were flagged high because 2007 and 2008 had their lowest week around 27–28 Feb; in 2010 the dip came a week later.
- **"Unusual" is statistical, not a fault.**
- **The explanation shows where the change was, not why.**
- **The 2010 test year was opened more than once.** A first version was scored on it, and the monthly coverage check was added after seeing that version's 2010 breakdown.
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

**v2.2 (8 Dec 2026), wording and checks after a second review (no result changed):** "scored once" removed (the test year was opened more than once); the explanation claim now says what the 30% rule checks; range shortfalls named for Aug, Oct and Nov too; the error tile labels 17.6% as MAPE; full dataset citation; the PDF carries the AI-help note; the data checksum now stops the run instead of warning; unit tests and fully pinned requirements added.

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && curl -L -o data/household_power.zip "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
cd data && unzip household_power.zip && cd ..
.venv/bin/python analysis.py      # ~30 s; writes results/ and the figures, checks the data file's SHA-256
.venv/bin/python checks.py        # ~15 s; second-review checks: results/checks.json
.venv/bin/python make_report.py   # builds the report (the PDF needs Google Chrome)
```
Tested with Python 3.14.7; `requirements.txt` pins every package. Report numbers are read from `results/`; a few fixed wording choices (such as the 25–26 Feb example) are written in `make_report.py`. `.venv/bin/python -m pytest -q` runs the unit tests. `TEST_SCENARIOS.md` records a fresh-clone run as a new user, and what happens with missing or damaged data.

## Authorship
By Haseeb Ur Rehman. The code was written with the help of an AI coding assistant.

## Licence
MIT. Haseeb Ur Rehman, 2026.

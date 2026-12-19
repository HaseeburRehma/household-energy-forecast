# Plan for the PRECON test, written 19 Dec 2026 before any message was computed on PRECON

**Question.** v2.6 found that only 13 of 125 messages in four English homes named an appliance that really stood out. Do rewritten naming rules do better, in homes they were not written on?

**Where the new rules come from.** The French house and the four REFIT homes (1, 2, 4, 5). **Where they are tested.** PRECON (Nadeem & Arshad 2019, 42 homes in Lahore, one year from June 2018, one reading a minute, CC0 on Open Data Pakistan). Before writing this plan I looked only at the structure of the PRECON files: columns, dates, gaps and stuck readings. No forecast, flag or message had been computed.

## Rules
**Old rule (v2.6).** The part that moved most, "everything else" included, is named if its change covers at least 30% of the surprise.

**New rule.** "Everything else" is never named. Among the metered parts, the one that moved most is named only if
1. its change covers at least 30% of the surprise (unchanged),
2. it was beyond every one of its last 8 same weekdays, and
3. its reading is possible (the v2.6 frozen-reading rule: not stuck at 1 kW or more for 3 hours, and the parts do not add up to more than the home).

Otherwise the message says that no single metered part stands out. If the day itself was inside the last 8 same weekdays, the message says so. The forecast, its range and the flagged days are the same for both rules.

## What is measured
Condition 2 of the new rule is the v2.6 "stood out" check, so the new rule passes that check by construction. It is no evidence. The test is therefore one that neither rule uses:

- **Main outcome, "explains the alarm":** put the named part back to its usual weekday value and leave the rest of the day as it was. Would the day have been inside the expected range? Counted for messages that name a metered part on a possible reading.
- Reported for both rules: how many messages name a metered part; of those, the share that explains the alarm; and that number out of all messages.
- Also: messages per 30 days, days inside their last 8 same weekdays, and forecast error against the 7-day average, per home.
- 95% intervals resample whole homes (PRECON) because days of one home are not independent.

The new rule counts as better only if the share that explains the alarm is higher and the interval of the difference excludes zero. The number of explained alarms lost is reported next to it. The result is reported whichever way it goes.

## Data handling, fixed now
- The PRECON files have no gaps, but the meter lost power in outages and the files then mostly repeat the last reading. A whole-home reading that does not move by 0.1 W for 15 minutes or more (zero included) is treated as not recorded, for every part.
- A day is kept if at least 90% of it was recorded, then scaled up, as in `analysis.py`.
- All homes with at least one metered part and enough days for a range are used. Forecast settings are those of v2.6: first forecast after 168 days, refit every 28, a range after 84 forecasts.
- `Non_UPS_kW` is everything not on the UPS, so it counts as "everything else".

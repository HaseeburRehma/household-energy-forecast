"""v2.7: the messages rewritten on what message_check.py found, then counted again on the same flagged days.

Three changes. No new number is introduced: the 30% share, the 8 same weekdays and the frozen-plug rule
(1 kW unchanged for 3 hours) are the ones message_check.py already uses.
  1. The reading is checked first. If the plugs together read more than the whole home, or the plug that
     would be named was frozen, the message says that a reading is wrong and names no cause. If the plugs
     read too much and one of them was frozen, the message says which plug.
  2. Only an appliance can be named, and only if it stood out by its own meter: it moved by at least 30% of
     the surprise AND was beyond every one of its last 8 same weekdays. "Everything else" is never named;
     the message says that no single appliance stands out. An appliance is looked for even when the part
     of the home without a plug moved more.
  3. The message says what the day is compared with: the range expected for that day, and whether the home
     has had such a weekday in the last 8 weeks.

Order of work: the rules were shaped on homes 2 and 5 only (--design-only), committed, and then run once on
homes 1 and 4. Homes 2 and 5 are where the frozen plugs had been found; homes 1 and 4 had shaped no rule.

Run after message_check.py: python message_rewrite.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import analysis as A
import message_check as M

PLUGS = M.PARTS[:9]
DESIGN, TEST = (2, 5), (1, 4)
MONTH_DAYS = 28  # second yardstick for a named appliance: also beyond every one of its previous 28 days


def decide(flag, gap, today, recent, still_h):
    """What the new message may say about the cause: ("reading", plug or None), ("appliance", plug) or ("none", None).
    today: kWh by part (nine plugs and "other"); recent: each plug's kWh on its last same weekdays; still_h: each
    plug's longest time at one unchanged value of 1 kW or more."""
    if today["other"] < 0:  # the plugs together read more than the whole home: point at a frozen plug if there is one
        frozen = max(PLUGS, key=lambda p: still_h[p])
        return "reading", frozen if still_h[frozen] >= M.STILL_H else None
    sign = 1 if flag == "high" else -1
    move = {p: sign * (today[p] - recent[p].median()) for p in PLUGS}
    plug = max(move, key=move.get)
    if move[plug] < A.CLEAR_SHARE * abs(gap) or not M.beyond_recent(today[plug], recent[plug], flag):
        return "none", None
    return ("reading" if still_h[plug] >= M.STILL_H else "appliance"), plug


def write(flag, weekday, actual, low, high, n_weekdays, day_beyond, kind, label=None, kwh=None, usual=None,
          hours=None, rest_moved=False):
    """The message a resident would read."""
    up = flag == "high"
    those = f"the last {n_weekdays} {weekday}s on record"
    s = f"{weekday} used {actual:.1f} kWh, {'above' if up else 'below'} the range expected for that day ({low:.1f} to {high:.1f} kWh)."
    if day_beyond:
        s += f" It is also {'higher' if up else 'lower'} than each of {those}."
    else:
        s += f" The home has had a {weekday} this {'high' if up else 'low'} before, within {those}."
    if kind == "appliance" and kwh < 0.05:
        s += f" The {label} was not used; it was used on each of those {weekday}s (usually {usual:.1f} kWh)."
    elif kind == "appliance":
        s += f" The {label} used {kwh:.1f} kWh, {'more' if up else 'less'} than on each of those {weekday}s (usually {usual:.1f})."
    elif kind == "reading" and label is None:
        s += " The plugs together read more than the whole home, so one of the readings is wrong and no cause can be named."
    elif kind == "reading":
        s += f" The {label} plug showed one unchanged value for {hours:.0f} hours, so its reading cannot be trusted and no cause can be named."
    else:
        s += " No single appliance on a plug stands out."
        if rest_moved:
            s += " The change is in the part of the home that has no plug."
    return s


def old_kind(e):
    """What the v2.6 message did on this day, by message_check.py's own columns."""
    if e["reading_cannot_be_right"]:
        return "rested on an impossible reading"
    if not e["named"]:
        return "named nothing"
    if e["part"] == "other":
        return "named everything else"
    return "named an appliance that stood out" if e["part_beyond_last_8_weekdays"] else "named an appliance that was ordinary"


def rewrite(d, T, house):
    """One row per v2.6 message: what the new message says on the same day."""
    E = M.explain(d, T, house)
    recent = {s: pd.concat([d[s].shift(7 * k) for k in range(1, M.WEEKS + 1)], axis=1) for s in M.PARTS + ["total"]}
    month = {p: pd.concat([d[p].shift(k) for k in range(1, MONTH_DAYS + 1)], axis=1) for p in PLUGS}
    rows = []
    for _, e in E.iterrows():
        day, flag = pd.Timestamp(e["date"]), e["flag"]
        sign = 1 if flag == "high" else -1
        r = T.loc[day]
        gap = r["actual"] - r["gradient_boosting"]
        past = {s: recent[s].loc[day].dropna() for s in recent}
        kind, plug = decide(flag, gap, d.loc[day, M.PARTS], past, {p: d.at[day, f"{p}_still_h"] for p in PLUGS})
        rest_moved = bool(kind == "none" and sign * (d.at[day, "other"] - past["other"].median()) >= A.CLEAR_SHARE * abs(gap)
                          and M.beyond_recent(d.at[day, "other"], past["other"], flag))
        label = M.PLUGS[house][PLUGS.index(plug)] if plug else None
        kwh, usual = (d.at[day, plug], past[plug].median()) if plug else (None, None)
        rows.append({
            "house": house, "date": e["date"], "weekday": e["weekday"], "flag": flag,
            "old_message": old_kind(e), "new_message": kind, "plug_label": label,
            "plug_kWh": None if plug is None else round(kwh, 2), "plug_usual_kWh": None if plug is None else round(usual, 2),
            "plug_share_of_gap_pct": None if plug is None else round(100 * sign * (kwh - usual) / abs(gap)),
            "plug_also_beyond_its_last_28_days": None if kind != "appliance" else M.beyond_recent(kwh, month[plug].loc[day].dropna(), flag),
            "rest_of_home_moved": rest_moved, "day_beyond_last_8_weekdays": bool(e["day_beyond_last_8_weekdays"]),
            "text": write(flag, e["weekday"], r["actual"], r["low"], r["high"], len(past["total"]), e["day_beyond_last_8_weekdays"],
                          kind, label, kwh, usual, None if plug is None else d.at[day, f"{plug}_still_h"], rest_moved),
        })
    return pd.DataFrame(rows)


def shares(N):
    """The counts behind every sentence in the README, for one set of messages."""
    pct = lambda a, b: round(float(100 * a / b), 1) if b else None
    app = N[N["new_message"] == "appliance"]
    old_good = N["old_message"] == "named an appliance that stood out"
    out = {"messages": int(len(N))}
    for key, hit in (
        ("old_named_an_appliance_that_stood_out_on_a_possible_reading", old_good),
        ("new_names_an_appliance_that_stood_out_on_a_possible_reading", N["new_message"] == "appliance"),
        ("new_says_no_single_appliance_stands_out", N["new_message"] == "none"),
        ("new_says_a_reading_is_wrong", N["new_message"] == "reading"),
        ("new_says_the_home_has_had_such_a_weekday", ~N["day_beyond_last_8_weekdays"]),
        ("new_says_the_change_is_in_the_part_without_a_plug", N["rest_of_home_moved"]),
    ):
        out[key], out[key + "_pct"] = int(hit.sum()), pct(hit.sum(), len(N))
    gained = (N["new_message"] == "appliance") & ~old_good
    out["appliance_messages_the_old_rule_did_not_give"] = int(gained.sum())
    out["appliance_messages_the_old_rule_did_not_give_pct"] = pct(gained.sum(), len(N))
    out["reading_messages_that_say_which_plug"] = int(((N["new_message"] == "reading") & N["plug_label"].notna()).sum())
    out["old_appliance_messages_lost"] = int((old_good & (N["new_message"] != "appliance")).sum())
    out["named_appliance_also_beyond_its_last_28_days"] = int(app["plug_also_beyond_its_last_28_days"].sum())
    out["named_appliance_also_beyond_its_last_28_days_pct"] = pct(app["plug_also_beyond_its_last_28_days"].sum(), len(app))
    return out


def main(design_only):
    daily = pd.read_csv(M.DAILY, index_col="date", parse_dates=True)
    homes = DESIGN if design_only else tuple(sorted(DESIGN + TEST))
    N = pd.concat([rewrite(d.asfreq("D"), M.walk_forward(d.asfreq("D")), house) for house, d in daily.groupby("house") if house in homes])
    rng = np.random.default_rng(A.SEED)
    out = {
        "rules": "see the top of message_rewrite.py; no new number: share, weekdays and frozen-plug rule as in message_check.py",
        "design_homes": list(DESIGN), "test_homes": list(TEST),
        "design": shares(N[N["house"].isin(DESIGN)]),
    }
    if not design_only:
        out["test"] = shares(N[N["house"].isin(TEST)])
        out["test_ci95"] = M.week_block_ci(N[N["house"].isin(TEST)], rng, shares)
        out["pooled"] = shares(N)
        out["pooled_ci95"] = M.week_block_ci(N, rng, shares)
        out["old_to_new"] = {o: g["new_message"].value_counts().to_dict() for o, g in N.groupby("old_message")}
        out["named_appliances"] = N[N["new_message"] == "appliance"]["plug_label"].value_counts().to_dict()
        out["homes"] = {str(h): shares(g) for h, g in N.groupby("house")}
        N.to_csv(os.path.join(A.RES, "message_rewrite_days.csv"), index=False)
        json.dump(out, open(os.path.join(A.RES, "message_rewrite.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))
    return N


if __name__ == "__main__":
    main("--design-only" in sys.argv)

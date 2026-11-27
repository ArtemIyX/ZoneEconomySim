"""Economy lint (design doc: "Scale-free economy (redesign)" -> "Modding format").

Checks tuning.json before any long run:
  - every item has cat, effort_days, danger_tier, kg (and valid need_class / source)
  - reference values V0 in days of living, LS prices, and the basket normalization factor
  - extreme values (effort, weight), items no trader carries or buys
  - kit prices per gear tier, derived from items
  - any money still written as a plain number in the money sections (should be {"days": x})
Optional --sim N: build one world, run N days, report exploit probes per item and thermostat effort.

Usage:
  uv run --python 3.12 --with numpy python lint.py
  uv run --python 3.12 --with numpy python lint.py --sim 120
"""
from __future__ import annotations

import argparse

import units
from core import load_tuning

MONEY_KEYS = ("start_ls", "spread_cheap_ref", "min_daily_value", "daily_cost_by_tier", "bunk_per_day",
              "charity_below_ls", "smuggle_min_capital", "companion_from_wallet", "invest_chunk",
              "bank_min_deposit", "bank_max_per_bank", "dls_account_cap", "weekly_cost_by_band",
              "player_amount_ls", "player_take_below_ls", "pool", "networth_by_phase")


def plain_money(node, path=""):
    """Money keys that are still plain numbers instead of {"days": x}."""
    found = []
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}" if path else k
            if k in MONEY_KEYS and not units.is_days(v):
                found.append(p)
            elif isinstance(v, (dict, list)) and not units.is_days(v):
                found += plain_money(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            found += plain_money(v, f"{path}[{i}]")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, default=0, help="also run one world for N days (exploit probes)")
    a = ap.parse_args()
    raw = load_tuning()
    errors, warns = [], []

    for name, it in raw["items"].items():
        if name.startswith("_"):
            continue
        for f in units.ITEM_FIELDS:
            if f not in it:
                errors.append(f"item {name}: missing {f}")
        if it.get("need_class") not in units.NEED_CLASSES:
            warns.append(f"item {name}: need_class should be one of {units.NEED_CLASSES}")
        if it.get("source") not in units.SOURCES:
            warns.append(f"item {name}: source should be one of {units.SOURCES}")
        if "base" in it:
            errors.append(f"item {name}: has a 'base' price; items are described by effort, not priced")
        e = it.get("effort_days", 0)
        if not (0.005 <= e <= 500):
            warns.append(f"item {name}: effort_days {e} is extreme (expected 0.005-500)")
        if it.get("kg", 0) <= 0:
            errors.append(f"item {name}: kg must be > 0")
    for p in plain_money(raw):
        warns.append(f"{p}: money written as a plain number; use {{\"days\": x}}")
    for i in raw["economy"]["basket"]:
        if i not in raw["items"]:
            errors.append(f"basket item {i} is not defined")
    if errors:
        print("ERRORS"); [print("  " + e) for e in errors]
        return

    t = units.resolved(raw)
    L, k = t["_units"]["ls_per_day"], t["_units"]["basket_factor"]
    print(f"1 day of living = {L:.2f} {raw['economy'].get('currency', 'LS')}; basket factor {k:.4f}")
    if abs(k - 1) > 0.2:
        warns.append(f"basket factor {k:.2f}: the items' efforts don't match a 1-day basket; every price was "
                     f"rescaled by {k:.2f}. Check effort_days of the basket items.")
    print(f"\n{'item':16}{'cat':10}{'effort':>9}{'tier':>5}  {'need':10}{'V0 (D)':>9}{'price':>10}")
    for name, it in t["items"].items():
        if name.startswith("_"):
            continue
        print(f"{name:16}{it['cat']:10}{it['effort_days']:9.3f}{it['danger_tier']:5d}  {it['need_class']:10}"
              f"{it['v0_days']:9.3f}{it['base']:10.2f}")
    print("\nkits (price before kit_multiplier):")
    for tier in t["gear_curve"]["tiers"]:
        print(f"  tier {tier['tier']}: {tier.get('items')} + extra -> {tier['price']:.0f} LS "
              f"({tier['price'] / L:.1f} D)")

    # which items does any trader carry or buy?
    from world import World
    w = World(raw, 0)
    c = w.core
    for name, it in t["items"].items():
        if name.startswith("_"):
            continue
        carried = any(name in tr.target for tr in c.traders.values())
        if not carried:
            warns.append(f"item {name}: no trader carries or buys it (add \"stock\": {{role: qty}})")

    if a.sim:
        import agents as A
        import thermostat
        p = A.Player(w, "mixed", 0)
        worst = {"round_trip": -1e9, "same_hub": -1e9, "barter": -1e9}
        for d in range(a.sim):
            w.step_day(d)
            p.play_day(d)
            if d % 10 == 0:
                worst["round_trip"] = max(worst["round_trip"], A.probe_round_trip(w))
                worst["same_hub"] = max(worst["same_hub"], A.probe_same_hub(w))
                worst["barter"] = max(worst["barter"], A.probe_barter(w, True))
        print(f"\nexploit probes over {a.sim} days (best loop; must be < 0): "
              + ", ".join(f"{k} {v:+.1%}" for k, v in worst.items()))
        for k, v in worst.items():
            if v >= 0:
                errors.append(f"exploit probe {k} is profitable ({v:+.1%})")
        if thermostat.on(w):
            print(f"thermostat effort at day {a.sim}: {w.thermo['effort']:.0%}")

    print()
    for e in errors:
        print("ERROR " + e)
    for wmsg in warns:
        print("WARN  " + wmsg)
    print(f"{len(errors)} errors, {len(warns)} warnings")


if __name__ == "__main__":
    main()

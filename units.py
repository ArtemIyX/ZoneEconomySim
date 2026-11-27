"""Scale-free units (design doc: "Scale-free economy (redesign)").

Everything in tuning.json that is money is authored in DAYS OF LIVING (D):
    1 D = the cost of one person's daily survival basket (economy.basket + the bunk)
          at normal stock in a calm region.
A money value is written as {"days": x}. resolved() turns every such value into LS
(x * economy.ls_per_day) and derives each item's reference price from its effort:

    V0 (D) = effort_days * (1 + risk_premium_by_tier[danger_tier - 1])
    then all V0 are scaled so the essential basket (plus the bunk) costs exactly 1 D
    base (LS) = V0 * ls_per_day

Gear-tier kit prices are derived from item lists (+ extra_days for clothes, helmet, tools).

The simulation code keeps reading LS numbers; it never sees {"days": ...}. Changing
economy.ls_per_day rescales every amount together, so results in D don't change.
"""
from __future__ import annotations

import copy

ITEM_FIELDS = ("cat", "effort_days", "danger_tier", "kg")
NEED_CLASSES = ("essential", "comfort", "luxury")
SOURCES = ("import", "local", "loot", "rare")


def ls_per_day(t: dict) -> float:
    return float(t["economy"]["ls_per_day"])


def is_days(v) -> bool:
    return isinstance(v, dict) and set(v) == {"days"}


def _ls(days: float, L: float) -> float:
    """Days -> LS, rounded to 0.001 LS (below a cent; keeps resolved values exact and readable)."""
    return round(float(days) * L, 3)


def _walk(node, L):
    """Replace every {"days": x} with x * L (x may be a number or a list of numbers)."""
    if is_days(node):
        x = node["days"]
        if isinstance(x, list):
            return [_ls(e, L) for e in x]
        if isinstance(x, dict):                     # e.g. {"days": {"1": 4.47, "2": 8.94}}
            return {k: _ls(e, L) for k, e in x.items()}
        return _ls(x, L)
    if isinstance(node, dict):
        return {k: _walk(v, L) for k, v in node.items()}
    if isinstance(node, list):
        return [_walk(v, L) for v in node]
    return node


def item_values(t: dict) -> tuple[dict[str, float], float]:
    """Reference value V0 in D per item, after basket normalization. Returns (V0 by item, factor k)."""
    e = t["economy"]
    rp = e["risk_premium_by_tier"]
    raw = {}
    for name, it in t["items"].items():
        if name.startswith("_"):
            continue
        tier = int(it.get("danger_tier", 1))
        raw[name] = float(it["effort_days"]) * (1 + rp[min(len(rp), max(1, tier)) - 1])
    b = t.get("survival", {}).get("bunk_per_day")
    bunk = float(b["days"]) if is_days(b) else float(e.get("bunk_days", 0.0))
    basket = sum(q * raw[i] for i, q in e["basket"].items())
    k = (1.0 - bunk) / basket if basket > 0 else 1.0
    if not e.get("normalize_basket", True):
        k = 1.0
    return {i: v * k for i, v in raw.items()}, k


def resolved(tuning: dict) -> dict:
    """A resolved copy: {"days"} -> LS, item base prices and kit prices derived. Idempotent."""
    if tuning.get("_resolved"):
        return tuning
    t = copy.deepcopy(tuning)
    L = ls_per_day(t)
    v0, k = item_values(t)
    items = {}
    for name, it in t["items"].items():
        if name.startswith("_"):
            continue                 # notes stay in the authored file only: the core treats every entry as an item
        it = dict(it)
        it["v0_days"] = v0[name]
        it["base"] = _ls(v0[name], L)
        items[name] = it
    t["items"] = items
    t = _walk(t, L)
    # kit prices from item lists (+ extra), in LS; the code multiplies by kit_multiplier
    gc = t.get("gear_curve", {})
    km = gc.get("kit_multiplier", 1.0)
    for tier in gc.get("tiers", []):
        if "items" in tier:
            total = sum(t["items"][i]["base"] * q for i, q in tier["items"].items()) + tier.get("extra", 0.0)
            tier["price"] = total / km
    t["_resolved"] = True
    t["_units"] = {"ls_per_day": L, "basket_factor": k}
    return t

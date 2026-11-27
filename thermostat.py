"""Soft thermostat (design doc: "Scale-free economy (redesign)").

An invisible stabilizer: lets booms and busts happen, but leans against runaway money or
price drift whatever modders or players do. Switched on by thermostat.enabled in tuning.json.

Watches (smoothed over smooth_days so 2-4-month cycles pass through):
  1. money per stalker, in days of living
  2. the basket price level (zone price index, real)
Moves, each within a small range:
  outside budgets (buyer pools), newcomer savings and arrival delay, glut vs shortage event odds,
  export capacity, faction treasury spending.
Control: proportional + integral, dead band (no action inside the band), max change per day.
Reports effort = max |output| (0..1); sustained effort near 1 means a broken mod or setting.
"""
from __future__ import annotations

import math


def cfg(w) -> dict:
    return w.t.get("thermostat") or {}


def on(w) -> bool:
    return bool(cfg(w).get("enabled"))


def init(w):
    w.thermo = {"ema_money": None, "ema_price": None, "i_money": 0.0, "i_price": 0.0,
                "u_money": 0.0, "u_price": 0.0, "effort": 0.0}
    w.thermo_log: list[tuple] = []


def _error(x: float, band) -> float:
    """Relative distance outside the band (+ above, - below, 0 inside)."""
    lo, hi = band
    if x > hi:
        return (x - hi) / hi
    if x < lo:
        return (x - lo) / lo
    return 0.0


def day(w, day: int):
    if not on(w):
        return
    c = w.core
    tc = cfg(w)
    th = w.thermo
    pop = sum(sq["members"] for sq in w.squads if sq["alive"])
    day_ls = w.t["_units"]["ls_per_day"] * c.inflation()
    money_pc = (w.money_supply() / 100.0) / max(1, pop) / day_ls
    price = c.price_index()
    a = 1 - math.exp(-1.0 / tc["smooth_days"])
    th["ema_money"] = money_pc if th["ema_money"] is None else th["ema_money"] + a * (money_pc - th["ema_money"])
    th["ema_price"] = price if th["ema_price"] is None else th["ema_price"] + a * (price - th["ema_price"])
    if day < tc.get("warmup_days", 0):
        w.thermo_log.append((day, th["ema_money"], th["ema_price"], 0.0, 0.0))
        return
    for key, x, band in (("money", th["ema_money"], tc["money_per_stalker_days"]),
                         ("price", th["ema_price"], tc["price_band"])):
        err = _error(x, band)
        th[f"i_{key}"] = th[f"i_{key}"] * (1 - tc["integral_leak"]) + err
        target = max(-1.0, min(1.0, tc["kp"] * err + tc["ki"] * th[f"i_{key}"]))
        u = th[f"u_{key}"]
        step = max(-tc["max_step"], min(tc["max_step"], target - u))
        th[f"u_{key}"] = u + step
    th["effort"] = max(abs(th["u_money"]), abs(th["u_price"]))
    w.thermo_log.append((day, th["ema_money"], th["ema_price"], th["u_money"], th["u_price"]))


# ============================================================================ levers (all 1.0 when off)

def _lever(w, name: str) -> float:
    return cfg(w).get("levers", {}).get(name, 0.0)


def budget_mult(w) -> float:
    """Outside budgets (buyer cash pools and their refill): lower when there is too much money."""
    return max(0.0, 1 - _lever(w, "budget") * w.thermo["u_money"]) if on(w) else 1.0


def arrival_savings_mult(w) -> float:
    return max(0.0, 1 - _lever(w, "arrivals") * w.thermo["u_money"]) if on(w) and hasattr(w, "thermo") else 1.0


def arrival_delay_mult(w) -> float:
    return max(0.2, 1 + _lever(w, "arrivals") * w.thermo["u_money"]) if on(w) and hasattr(w, "thermo") else 1.0


def glut_odds_mult(w) -> float:
    """Prices too high -> more gluts."""
    return max(0.0, 1 + _lever(w, "event_tilt") * w.thermo["u_price"]) if on(w) else 1.0


def shortage_odds_mult(w) -> float:
    """Prices too high -> fewer wars and blockades."""
    return max(0.0, 1 - _lever(w, "event_tilt") * w.thermo["u_price"]) if on(w) else 1.0


def export_mult(w) -> float:
    """Exports bring cash into the zone: fewer when there is too much money."""
    return max(0.0, 1 - _lever(w, "exports") * w.thermo["u_money"]) if on(w) else 1.0


def treasury_cap_mult(w) -> float:
    """Factions spend more of their treasuries outside the zone when there is too much money."""
    return max(0.1, 1 - _lever(w, "treasury") * w.thermo["u_money"]) if on(w) else 1.0

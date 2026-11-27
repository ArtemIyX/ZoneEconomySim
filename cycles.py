"""Roadmap phase 1: a boom-and-bust economy (design doc, "Roadmap" section).

Everything here is switched on by the "cycles" block in tuning.json. Without it the
world behaves exactly as before. All of it is fake-world modelling, except the
cash-limited bid, which is a core price rule (core.bid reads market.liquidity).

Pieces:
- growth: outside budgets (buyer cash pools) and the population ramp up over ~600 days
- wages: NPC pay follows a slow average of living costs, so price spikes squeeze people
- cobweb: producers plan output from last month's prices; it lands weeks later
- distress: NPCs short on food money sell their kit; when rich they buy it back
- broke exit: an NPC with no money and no kit for N days dies or leaves the zone
"""
from __future__ import annotations

import math

import thermostat
from core import cents, ls

KIT_ITEMS = ("ammo545_pack", "vest_t3", "rifle")   # sold in this order (cheapest first)


def cfg(w) -> dict:
    return w.t.get("cycles") or {}


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def development(w, day: float) -> float:
    """Zone development 0..1 -> share of full outside budgets (buyer cash pools)."""
    g = cfg(w)["growth"]
    return g["start"] + (1 - g["start"]) * smooth(day / g["full_day"])


def _inverse_smooth(u: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if smooth(mid) < u:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ============================================================================ setup

def setup_population(w):
    """Only part of the population is in the zone on day 0; the rest arrives over the ramp,
    each squad bringing its savings from outside (logged as npc_arrival)."""
    g = cfg(w)["growth"]
    for sq in w.squads:
        if w.rng.random() < g["pop_start"]:
            continue
        u = w.rng.random()
        sq["alive"] = False
        sq["respawn_day"] = max(1, int(g["full_day"] * _inverse_smooth(u)))
        sq["wallet"][0] = 0
        sq["arriving"] = True


def setup_traders(w):
    """Buyer cash pools are outside budgets: they start small and grow with the zone."""
    dev = development(w, 0)
    seller_start = cfg(w)["growth"].get("seller_start", 1.0)
    for tr in w.core.traders.values():
        tr.cash_base = tr.cash_max
        if tr.buys:
            tr.cash_max = cents(ls(tr.cash_base) * dev)
            tr.cash = min(tr.cash, tr.cash_max)
        else:
            tr.cash = int(tr.cash * seller_start)


def world_day(w, day: int):
    dev = development(w, day)
    w.dev = dev
    for tr in w.core.traders.values():
        if tr.buys and hasattr(tr, "cash_base"):
            tr.cash_max = cents(ls(tr.cash_base) * dev * thermostat.budget_mult(w))


def remit_threshold(w, tr) -> int:
    """Sellers keep more profit as the zone grows (their owners reinvest)."""
    s0 = cfg(w)["growth"].get("seller_start", 1.0)
    dev = getattr(w, "dev", 1.0)
    g = cfg(w)["growth"]
    share = (dev - g["start"]) / max(1e-9, 1 - g["start"])     # 0 at day 0 -> 1 when the zone is grown
    return int(tr.cash_max * (s0 + (2 - s0) * share))


# ============================================================================ wages

def wage_base(w, sq, need_ls: float) -> float:
    """Pay follows a slow moving average of living costs, not today's prices."""
    days = cfg(w)["wages"]["adapt_days"]
    ref = sq.get("wage_ref")
    if ref is None:
        ref = need_ls
    else:
        ref += (need_ls - ref) * (1 - math.exp(-1.0 / days))
    sq["wage_ref"] = ref
    return ref


# ============================================================================ demand follows wealth

def adjust_basket(w, sq, basket):
    """Rich squads buy comforts (more food, meds, ammo); squads short on cash ration."""
    e = cfg(w)["spending"]
    need = sq.get("need_ls")
    if not need:
        return basket
    days_cash = ls(sq["wallet"][0]) / max(1.0, need)
    if days_cash < e["ration_below_days"]:
        f = e["ration_mult"]
    elif days_cash > e["comfort_above_days"]:
        f = e["comfort_mult"]
    else:
        return basket
    return [(item, int(round(q * f)) if item != "battery_charge" else q) for item, q in basket]


# ============================================================================ kit: distress selling and buying back

def _rifle(w, sq) -> str:
    return "rifle_t1" if w._tier(sq["region"]) < 3 else "rifle_t3"


def full_kit(w, sq) -> dict:
    k = cfg(w)["distress"]["kit"]
    return {"ammo545_pack": k["ammo_packs"], "vest_t3": k["vests"], "rifle": k["rifles"]}


def after_shopping(w, sq, day: int, hub: str):
    c = w.core
    d = cfg(w)["distress"]
    if sq.get("kit") is None:
        sq["kit"] = full_kit(w, sq)
    need = max(1.0, sq.get("need_ls", w.t["npc_income"]["default_need"]))
    days_cash = ls(sq["wallet"][0]) / need
    region = sq["region"]
    if days_cash < d["sell_below_days"]:
        sold_units = 0
        for kind in KIT_ITEMS:
            item = _rifle(w, sq) if kind == "rifle" else kind
            while sq["kit"][kind] > 0 and ls(sq["wallet"][0]) / need < d["sell_up_to_days"]:
                got = 0
                for tid in c.hubs[hub].traders:
                    if c.bid(tid, item) is not None:
                        got = c.sell_to(tid, item, 1, sq["wallet"], cond=w.rng.uniform(55, 85), maxcond=95)
                        if got:
                            break
                if not got:
                    break
                sq["kit"][kind] -= 1
                sold_units += 1
                # a flood of used gear is extra supply for the regional index
                c.report_demand(region, c.items[item]["cat"], -c._unit_weight(item))
        if sold_units:
            w.distress_log.append((day, region, sold_units))
            w.distress_sales += sold_units
    elif days_cash > d["rebuy_above_days"]:
        # surplus goes back into gear: one piece a day while the kit is short
        full = full_kit(w, sq)
        for kind in reversed(KIT_ITEMS):
            if sq["kit"][kind] < full[kind]:
                item = _rifle(w, sq) if kind == "rifle" else kind
                for tid in c.hubs[hub].traders:
                    if c.buy_from(tid, item, 1, sq["wallet"], npc=True):
                        sq["kit"][kind] += 1
                        w.rebuys += 1
                        break
                break
    # broke = can't pay one more day of needs and has nothing left to sell
    if ls(sq["wallet"][0]) < need and not any(sq["kit"].values()):
        sq["broke_days"] = sq.get("broke_days", 0) + 1
        w.broke_npc_days += 1
        w.max_broke_streak = max(w.max_broke_streak, sq["broke_days"])
    else:
        sq["broke_days"] = 0
    w.npc_days += 1


def death_mult(w, sq) -> float:
    return cfg(w)["broke"]["desperate_death_mult"] if sq.get("broke_days", 0) > 0 else 1.0


def broke_exit(w, sq, day: int) -> bool:
    """Broke for too long: take a desperate job and die, or walk out of the zone."""
    import living
    b = cfg(w)["broke"]
    if sq.get("broke_days", 0) < b["exit_after_days"]:
        return False
    if w.rng.random() < b["die_share"]:
        living.kill(w, sq, day, "broke_death")
        w.broke_deaths += 1
    else:
        w.core.log_flow(sq["wallet"][0], "npc_leave_broke", "out")
        sq["wallet"][0] = 0
        living._mark_gone(w, sq, day)
        w.broke_leaves += 1
    return True


# ============================================================================ cobweb (lagged supply)

def output_mult(w, sq, day: int, hub: str) -> float:
    """Producers plan from the last few weeks' prices; the plan lands lag_days later."""
    import living
    cb = cfg(w).get("cobweb")
    produces = living.arch(w, sq["arch"]).get("produces")
    if not cb or not produces:
        return 1.0
    c = w.core
    item = next(iter(produces))
    tid = f"{hub}:general" if item in c.traders[f"{hub}:general"].target else None
    if tid is None:
        tid = next((t for t in c.hubs[hub].traders if item in c.traders[t].target), None)
    if tid is None:
        return 1.0
    rel = c.mid(tid, item) / (c.items[item]["base"] * c.inflation() * c.baseline_mult(sq["region"], c.items[item]["cat"]))
    alpha = 1 - math.exp(-1.0 / cb["price_ema_days"])
    ema = sq.get("price_ema")
    ema = rel if ema is None else ema + alpha * (rel - ema)
    sq["price_ema"] = ema
    lo, hi = cb["clamp"]
    plan = min(hi, max(lo, ema ** cb["elasticity"]))
    plans = sq.get("plans")
    if plans is None:
        plans = sq["plans"] = []
    plans.append(plan)
    lag = cb["lag_days"].get(item, 20)
    if len(plans) > lag:
        del plans[0]
        return plans[0]
    return 1.0


# ============================================================================ analysis

def moving_average(x, days: int):
    import numpy as np
    x = np.asarray(x, dtype=float)
    if days <= 1 or len(x) < days:
        return x
    k = np.ones(days) / days
    return np.convolve(x, k, mode="valid")


def swings(series, amp: float) -> list[tuple[int, str, float]]:
    """Zigzag: turning points where the series reverses by at least `amp` (relative)."""
    pts: list[tuple[int, str, float]] = []
    if len(series) == 0:
        return pts
    hi_i = lo_i = 0
    hi = lo = float(series[0])
    direction = 0          # 0 unknown, 1 rising (looking for a peak), -1 falling (looking for a trough)
    for i, v in enumerate(series):
        v = float(v)
        if v > hi:
            hi, hi_i = v, i
        if v < lo:
            lo, lo_i = v, i
        if direction >= 0 and v <= hi * (1 - amp) and hi_i < i:
            if direction == 1 or hi > series[0] * (1 + 1e-9):
                pts.append((hi_i, "peak", hi))
            direction = -1
            lo, lo_i = v, i
        elif direction <= 0 and v >= lo * (1 + amp) and lo_i < i:
            if direction == -1 or lo < series[0] * (1 - 1e-9):
                pts.append((lo_i, "trough", lo))
            direction = 1
            hi, hi_i = v, i
    return pts


def count_cycles(series, amp: float, smooth_days: int) -> int:
    """Booms that were followed by a bust of at least `amp`."""
    s = moving_average(series, smooth_days)
    return sum(1 for _, kind, _ in swings(s, amp) if kind == "peak")


# ============================================================================ two-sided events (gluts)

def glut_events(w, day: int, hubs: dict):
    """Downward shocks to balance wars and blockades: a big caravan floods a hub with food,
    water and meds; an arms dump (army surplus, a disbanded faction) floods it with guns and ammo.
    Each is a real stock arrival (the trader pays import cost) plus a price signal."""
    from core import Signal
    c = w.core
    for name, ev in cfg(w).get("events", {}).items():
        if name.startswith("_"):
            continue
        zone = ev.get("scope") == "zone"
        odds = ev["chance_per_day"] * thermostat.glut_odds_mult(w)
        if zone:
            if w.rng.random() >= odds:
                continue
            for cat in ev["cats"]:      # one zone-wide signal per event
                c.post_signal(Signal(None, cat, ev["mult"], day + ev["days"], f"Event.{name}"))
        for region, hub in hubs.items():
            if not zone:
                if w.rng.random() >= odds:
                    continue
                for cat in ev["cats"]:
                    c.post_signal(Signal(region, cat, ev["mult"], day + ev["days"], f"Event.{name}"))
            w.events.append((day, region, name))
            for tid in c.hubs[hub].traders:
                tr = c.traders[tid]
                for item, tgt in list(tr.target.items()):
                    cat = c.items[item]["cat"]
                    if cat not in ev["cats"] or cat not in tr.sells or item in w.LOCAL_ONLY:
                        continue
                    qty = int(tgt * ev["extra_stock_share"])
                    unit = cents(c.items[item]["base"] * 0.7 * c.inflation())
                    qty = min(qty, tr.cash // max(1, unit))
                    if qty > 0:
                        c.deliver_stock(tid, item, qty, qty * unit)


# ============================================================================ wholesale caravans (phase 3 item, pulled forward)

def wholesale_day(w, day: int, hubs: dict):
    """NPC wholesale caravans close big gaps between hubs: when a hub's best bid for an item
    beats another hub's lowest ask by more than min_margin (after the road), a caravan buys
    stock at the cheap hub and sells it at the dear one, up to max_units per trip."""
    from world import travel_days
    ws = cfg(w).get("wholesale")
    if not ws or day % ws["every_days"]:
        return
    c = w.core
    for item in ws["items"]:
        asks, bids = [], []
        for region, hub in hubs.items():
            for tid in c.hubs[hub].traders:
                tr = c.traders[tid]
                if c.items[item]["cat"] in tr.sells and tr.inventory.get(item, 0) > int(tr.target.get(item, 0) * 0.5):
                    a = c.ask(tid, item)
                    if a is not None:
                        asks.append((a, tid, region))
                b = c.bid(tid, item)
                if b is not None:
                    bids.append((b, tid, region))
        if not asks or not bids:
            continue
        for b, b_tid, b_reg in sorted(bids, reverse=True)[:2]:
            for a, a_tid, a_reg in sorted(asks):
                if a_reg == b_reg:
                    continue
                road = 1 + ws["road_cost_per_day"] * travel_days(a_reg, b_reg)
                if b / (a * road) - 1 < ws["min_margin"]:
                    break
                wallet = [cents(a * ws["max_units"] * 1.1)]
                got = c.buy_from(a_tid, item, ws["max_units"], wallet)
                if got:
                    c.sell_to(b_tid, item, got, wallet)
                    w.wholesale_trips = getattr(w, "wholesale_trips", 0) + 1
                # the caravan's own cash comes from outside and its profit leaves again
                break

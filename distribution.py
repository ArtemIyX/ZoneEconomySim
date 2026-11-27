"""Roadmap phase 2: distribution (design doc, "Roadmap" section).

Switched on by the "distribution" block in tuning.json (needs phase 1's "cycles" block too).
All of it is fake-world modelling; the economy core only sees trades and cash moving.

Pieces:
- remittances: NPCs with savings send part of their pay home (money leaves the zone)
- luxuries: rich NPCs spend surplus at the hub bar (trader margin stays, the rest is import cost)
- varied wallets: arrivals bring random savings (lognormal)
- loan sharks: NPCs about to go broke borrow from bandit squads; defaulters are killed or flee
- faction aid: members pay a small tax into a treasury that helps members about to go broke
- wealth draws danger: bandits rob squads holding a lot of cash
- labour market: pay rises when a region empties out and falls when it is crowded
"""
from __future__ import annotations

import math

import thermostat
from core import cents, ls

FACTION_OF = {"soldier": "military", "scientist": "science", "npc_trader": "traders",
              "farmer": "settlers", "hunter": "settlers", "salvager": "settlers",
              "veteran": "veterans", "rookie": None, "bandit": None}


def cfg(w) -> dict:
    return w.t.get("distribution") or {}


def on(w) -> bool:
    return bool(w.t.get("distribution")) and bool(w.t.get("cycles"))


def init(w):
    w.faction_pot = {f: 0 for f in set(FACTION_OF.values()) if f}
    w.labour = {}
    w.pop_ema = {}
    w.dist_stats = {"remitted": 0.0, "luxury": 0.0, "loans": 0, "loaned_ls": 0.0, "repaid_ls": 0.0,
                    "defaults": 0, "default_deaths": 0, "default_flee": 0, "aid_ls": 0.0, "tax_ls": 0.0,
                    "robberies": 0, "robbed_ls": 0.0, "player_loans": 0, "player_defaults": 0}


def wallet_mult(w) -> float:
    s = cfg(w).get("newcomer_wallet_sigma", 0.0)
    return (float(math.exp(w.rng.normal(-s * s / 2, s))) if s else 1.0) * thermostat.arrival_savings_mult(w)


# ============================================================================ world level

def world_day(w, day: int):
    """Labour market: pay follows how crowded each region is vs the population the zone
    should have at this point of its growth (phase 1 ramp). Smoothed over ema_days."""
    import cycles
    lm = cfg(w)["labour"]
    alpha = 1 - math.exp(-1.0 / lm["ema_days"])
    lo, hi = lm["clamp"]
    g = w.t["cycles"]["growth"]
    share = g["pop_start"] + (1 - g["pop_start"]) * cycles.smooth(day / g["full_day"])
    raw: dict[str, float] = {}
    for region in w.t["regions"]:
        if region.startswith("_"):
            continue
        full = sum(sq["members"] for sq in w.squads if sq["region"] == region)
        n = sum(sq["members"] for sq in w.squads if sq["alive"] and sq["region"] == region
                and sq.get("away_until", -1) <= day)
        ema = w.pop_ema.get(region)
        ema = float(n) if ema is None else ema + alpha * (n - ema)
        w.pop_ema[region] = ema
        raw[region] = full * share / max(1.0, ema)
    # normalize: only relative crowding between regions matters, so the zone-wide average
    # pay multiplier stays 1.0 (no hidden pay rise when the zone runs below plan)
    # normalize may be true/false or a strength 0..1 (0.5 removes half of the zone-wide offset)
    strength = float(lm.get("normalize") or 0.0)
    mean = (sum(raw.values()) / max(1, len(raw))) ** strength
    for region, x in raw.items():
        w.labour[region] = min(hi, max(lo, (x / mean) ** lm["elasticity"]))
    treasury_day(w)


def treasury_day(w):
    """Faction treasuries are capped at cap_days of their members' needs; the rest is spent
    outside the zone (equipment, bribes, pay for the faction's own people)."""
    a = cfg(w)["aid"]
    need: dict[str, float] = {}
    for sq in w.squads:
        fac = FACTION_OF.get(sq["arch"])
        if fac and sq["alive"]:
            need[fac] = need.get(fac, 0.0) + sq.get("need_ls", w.t["npc_income"]["default_need"])
    for fac, pot in w.faction_pot.items():
        cap = cents(need.get(fac, 0.0) * a["cap_days"] * thermostat.treasury_cap_mult(w))
        if pot > cap:
            w.core.log_flow(pot - cap, "faction_spending", "out")
            w.dist_stats["faction_spent_ls"] = w.dist_stats.get("faction_spent_ls", 0.0) + ls(pot - cap)
            w.faction_pot[fac] = cap


def labour_mult(w, region: str) -> float:
    return w.labour.get(region, 1.0) if on(w) else 1.0


# ============================================================================ per squad

def after_pay(w, sq, pay: int, need_ls: float):
    """Remittances and faction tax come out of the day's pay."""
    if pay <= 0:
        return
    c = w.core
    d = cfg(w)
    days_cash = ls(sq["wallet"][0]) / max(1.0, need_ls)
    if days_cash > d["remit"]["above_days"]:
        out = int(pay * d["remit"]["share"])
        sq["wallet"][0] -= out
        c.log_flow(out, "remittance", "out")
        w.dist_stats["remitted"] += ls(out)
    fac = FACTION_OF.get(sq["arch"])
    if fac:
        tax = int(pay * d["aid"]["tax"])
        sq["wallet"][0] -= tax
        w.faction_pot[fac] += tax
        c.log_flow(tax, "faction_tax", "move")
        w.dist_stats["tax_ls"] += ls(tax)


def after_day(w, sq, day: int, hub: str):
    """Runs after phase 1's distress selling: luxuries, robbery, aid, loans, repayment, default."""
    c = w.core
    d = cfg(w)
    need = max(1.0, sq.get("need_ls", w.t["npc_income"]["default_need"]))
    days_cash = ls(sq["wallet"][0]) / need
    # luxuries: the rich spend part of their surplus at the hub bar
    lx = d["luxury"]
    if days_cash > lx["above_days"]:
        spend = cents((days_cash - lx["above_days"]) * need * lx["share_of_surplus"])
        gen = c.traders[f"{hub}:general"]
        sq["wallet"][0] -= spend
        gen.cash += spend
        gen.revenue += spend
        c.log_flow(spend, "luxury", "move")
        imp = int(spend * lx["import_share"])
        gen.cash -= imp
        gen.import_cost += imp
        c.log_flow(imp, "import", "out")
        w.dist_stats["luxury"] += ls(spend)
        days_cash = ls(sq["wallet"][0]) / need
    # wealth draws danger: bandits rob squads that carry a lot of cash
    rb = d["robbery"]
    if sq["arch"] != "bandit" and days_cash > rb["above_days"] and \
            w.rng.random() < rb["chance_per_day"] * min(3.0, days_cash / rb["above_days"]):
        bandits = [s for s in w.squads if s["alive"] and s["arch"] == "bandit" and s["region"] == sq["region"]]
        if bandits:
            take = int(sq["wallet"][0] * rb["share"])
            sq["wallet"][0] -= take
            bandits[int(w.rng.integers(len(bandits)))]["wallet"][0] += take
            c.log_flow(take, "robbery", "move")
            w.dist_stats["robberies"] += 1
            w.dist_stats["robbed_ls"] += ls(take)
    # repay a loan when there is cash to spare
    loan = sq.get("loan")
    if loan:
        loan["owed"] = int(loan["owed"] * (1 + d["loans"]["interest_per_day"]))
        spare = sq["wallet"][0] - cents(need * d["loans"]["keep_days"])
        if spare > 0:
            pay = min(spare, loan["owed"])
            sq["wallet"][0] -= pay
            loan["owed"] -= pay
            lender = loan["lender"]
            lender["wallet"][0] += pay
            c.log_flow(pay, "loan_repaid", "move")
            w.dist_stats["repaid_ls"] += ls(pay)
        if loan["owed"] <= 0:
            sq["loan"] = None
        elif day - loan["day"] > d["loans"]["due_days"] or not loan["lender"]["alive"]:
            if not loan["lender"]["alive"]:
                sq["loan"] = None          # the loan shark died: debt forgotten
            else:
                _default(w, sq, day)
                return
    # about to go broke: faction aid first, then a loan shark
    if sq.get("broke_days", 0) >= 1:
        fac = FACTION_OF.get(sq["arch"])
        want = cents(need * d["aid"]["grant_days"])
        if fac and w.faction_pot.get(fac, 0) > 0 and day - sq.get("aid_day", -10_000) >= d["aid"]["cooldown_days"]:
            sq["aid_day"] = day
            g = min(want, w.faction_pot[fac])
            w.faction_pot[fac] -= g
            sq["wallet"][0] += g
            c.log_flow(g, "faction_aid", "move")
            w.dist_stats["aid_ls"] += ls(g)
            sq["broke_days"] = 0
        elif not sq.get("loan"):
            lenders = [s for s in w.squads if s["alive"] and s["arch"] == "bandit" and s["region"] == sq["region"]
                       and s["wallet"][0] > cents(need * d["loans"]["amount_days"]) * d["loans"]["lender_reserve"]]
            if lenders:
                lender = lenders[int(w.rng.integers(len(lenders)))]
                amt = cents(need * d["loans"]["amount_days"])
                lender["wallet"][0] -= amt
                sq["wallet"][0] += amt
                sq["loan"] = {"owed": int(amt * (1 + d["loans"]["fee"])), "day": day, "lender": lender}
                c.log_flow(amt, "loan_shark", "move")
                w.dist_stats["loans"] += 1
                w.dist_stats["loaned_ls"] += ls(amt)
                sq["broke_days"] = 0


def _default(w, sq, day):
    """Can't pay the loan shark: the bandits make an example of them, or they flee the zone."""
    import living
    w.dist_stats["defaults"] += 1
    sq["loan"] = None
    if w.rng.random() < cfg(w)["loans"]["default_death_share"]:
        living.kill(w, sq, day, "debt")
        w.dist_stats["default_deaths"] += 1
    else:
        w.core.log_flow(sq["wallet"][0], "npc_fled_debt", "out")
        sq["wallet"][0] = 0
        living._mark_gone(w, sq, day)
        w.dist_stats["default_flee"] += 1


# ============================================================================ player

def contract_mult(w, region: str) -> float:
    """Player contracts follow the labour market and, partly, the price level."""
    if not on(w):
        return 1.0
    lm = cfg(w)["labour"]
    return labour_mult(w, region) * w.core.price_index() ** lm.get("player_price_pass_through", 0.0)


def player_loan(p, day: int):
    """Optional bandit loan for a destitute player (on top of the survival floor and starter loan)."""
    w = p.w
    if not on(w):
        return
    d = cfg(w)["loans"]
    pl = p.safety.setdefault("shark", None)
    if pl:
        pl["owed"] = int(pl["owed"] * (1 + d["interest_per_day"]))
        if ls(p.wallet[0]) > d["player_repay_above_ls"]:
            pay = min(pl["owed"], p.wallet[0] - cents(d["player_repay_above_ls"] / 2))
            if pay > 0:
                p.wallet[0] -= pay
                pl["owed"] -= pay
                p.spend["debt"] = p.spend.get("debt", 0) + pay
        if pl["owed"] <= 0:
            p.safety["shark"] = None
        elif day - pl["day"] > d["due_days"]:
            # collectors take what's in the wallet and break some gear
            p.spend["debt"] = p.spend.get("debt", 0) + p.wallet[0]
            p.wallet[0] = 0
            p.deferred_upkeep += cents(d["player_default_repair_ls"] * w.core.inflation())   # broken gear to repair
            p.safety["shark"] = None
            w.dist_stats["player_defaults"] += 1
        return
    if day >= d.get("player_from_day", 0) and ls(p.wallet[0]) < d["player_take_below_ls"] and p.rng.random() < d["player_take_chance"]:
        amt = cents(d["player_amount_ls"])
        p.wallet[0] += amt
        p.safety["shark"] = {"owed": int(amt * (1 + d["fee"])), "day": day}
        w.dist_stats["player_loans"] += 1
        w.core.log_flow(amt, "player_loan_shark", "in")

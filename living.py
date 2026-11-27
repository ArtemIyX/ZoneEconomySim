"""Living economy for the fake world: NPC archetypes and churn, local production,
hub power grids, shortage-driven trade orders and contraband.

Everything here is a MODELLING ASSUMPTION for the prototype. It only talks to the
economy core through the same inputs as before (trades, deliveries, cash, signals).
"""
from __future__ import annotations

import numpy as np

import cycles
import distribution
import thermostat
from core import Signal, cents, ls

SEASON_NAMES = ["Autumn", "Winter", "Spring", "Summer"]


def cfg(w) -> dict:
    return w.t.get("living", {})


def arch(w, name: str) -> dict:
    return cfg(w)["archetypes"][name]


# ============================================================================ setup

def new_squad(w, region: str, archetype: str) -> dict:
    a = arch(w, archetype)
    tier = w._tier(region)
    return {"region": region, "members": 4, "arch": archetype, "alive": True, "respawn_day": None,
            "wallet": [cents(a["start_ls"] * (1 + 0.5 * (tier - 1)) * distribution.wallet_mult(w))], "age": 0, "loan": None,
            "kit": None, "wage_ref": None, "broke_days": 0, "plans": None, "price_ema": None}


def build_population(w):
    for region, comp in cfg(w)["population"].items():
        if region.startswith("_"):
            continue
        for archetype, count in comp.items():
            for _ in range(count):
                w.squads.append(new_squad(w, region, archetype))


def setup_traders(w, hubs: dict):
    """Power, local food and contraband on top of the base trader set."""
    c = w.core
    cb = cfg(w).get("contraband", {})
    for region, hub in hubs.items():
        g = c.traders[f"{hub}:general"]
        g.sells |= {"power"}
        g.target["battery_charge"] = 40
        g.inventory["battery_charge"] = 40
        g.target["meat"] = 30
        g.inventory["meat"] = 30
        for item, rule in cb.get("items", {}).items():
            cat = c.items[item]["cat"]
            if region == w.t.get("geography", {}).get("border", "Outer"):
                # legal at the border: the border general seller stocks it
                g.sells |= {cat}
                g.target[item] = cb.get("source_stock", 6)
                g.inventory[item] = cb.get("source_stock", 6)
            elif region in rule["banned_in"]:
                f = c.traders[f"{hub}:fence"]
                f.buys |= {cat}
                f.target[item] = 5
                f.inventory[item] = 5   # fences start stocked: no empty-shelf markup on top of the premium
                # black-market premium for contraband in this region (a permanent "law" signal)
                c.post_signal(Signal(region, cat, cb.get("black_market_premium", 1.0), 1e12, "Law.Contraband"))


# ============================================================================ needs

def shopping(w, sq: dict, cold: float = 1.0) -> list[tuple[str, int]]:
    a = arch(w, sq["arch"])
    n, tier = sq["members"], w._tier(sq["region"])
    ammo = 0.5 * tier * n * a["ammo"]
    ap = int(round(ammo * a.get("ap_share", 0)))
    med_p = 0.1 * tier * n * a["meds"] * cold
    return [("bread", int(round(1.5 * n * cold))), ("meat", int(round(0.5 * n * cold))),
            ("canned", int(round(n * cold))), ("water", int(round(3 * n * cold))),
            ("ammo545_pack", int(round(ammo)) - ap), ("ammo545_ap", ap),
            ("bandage", int(round(n // 2 * a["meds"] * cold))),
            ("medkit", int(med_p) + (1 if w.rng.random() < med_p - int(med_p) else 0)),
            ("battery_charge", a.get("batteries", 0))]


def expected_daily_need(w, region: str) -> dict[str, float]:
    need: dict[str, float] = {}
    for sq in w.squads:
        if sq["region"] != region or not sq["alive"]:
            continue
        a = arch(w, sq["arch"])
        n, tier = sq["members"], w._tier(region)
        ammo = 0.5 * tier * n * a["ammo"]
        for item, q in (("bread", 1.5 * n), ("meat", 0.5 * n), ("canned", n), ("water", 3 * n),
                        ("ammo545_pack", ammo * (1 - a.get("ap_share", 0))), ("ammo545_ap", ammo * a.get("ap_share", 0)),
                        ("bandage", n // 2 * a["meds"]), ("medkit", min(1.0, 0.1 * tier * n * a["meds"])),
                        ("battery_charge", a.get("batteries", 0))):
            need[item] = need.get(item, 0.0) + q
    return need


# ============================================================================ daily NPC life

def npc_day(w, day: int, hubs: dict):
    c = w.core
    npc = w.t.get("npc_income", {})
    lo, hi = npc.get("pay_vs_need", [0.95, 1.1])
    full, zero = npc.get("savings_taper_days", [3, 10])
    for sq in w.squads:
        if not sq["alive"] or sq.get("away_until", -1) > day:
            continue
        sq["age"] += 1
        a = arch(w, sq["arch"])
        region, tier = sq["region"], w._tier(sq["region"])
        hub = hubs[region]
        cold = w.cold_factor(day)
        basket = shopping(w, sq, cold)
        if w.cyc:
            basket = cycles.adjust_basket(w, sq, basket)
        need_ls = w._need_cost_at_asks(hub, basket) + sq["members"] * w.t["npc_income"]["gear_wear_per_member_tier"] * tier
        sq["need_ls"] = need_ls
        savings_days = ls(sq["wallet"][0]) / max(1.0, need_ls)
        taper = min(1.0, max(0.0, (zero - savings_days) / (zero - full)))
        # outside income (hunting trips, salvage, faction pay); producers live mostly from sales
        base = cycles.wage_base(w, sq, need_ls) if w.cyc else need_ls
        pay = cents(base * a["income"] * w.rng.uniform(lo, hi) * taper * distribution.labour_mult(w, region))
        if pay:
            sq["wallet"][0] += pay
            c.log_flow(pay, "faction_salary" if a.get("salary") else "npc_income", "in")
            if w.dist:
                distribution.after_pay(w, sq, pay, need_ls)
        # archetype side business
        if sq["arch"] == "bandit":
            _bandit_robbery(w, sq, hub)
        elif sq["arch"] == "npc_trader" and w.rng.random() < 0.5:
            npc_trader_haul(w, sq, hubs)
        elif sq["arch"] == "scientist" and w.rng.random() < a.get("sample_chance", 0):
            for rh in (hub, hubs[w.t.get("geography", {}).get("border", "Outer")]):
                if f"{rh}:research" in c.traders:
                    c.sell_to(f"{rh}:research", "rare_common", 1, sq["wallet"], cond=80)
                    break
        # shopping at the hub
        for item, qty in basket:
            if qty <= 0:
                continue
            got = 0
            for tid in c.hubs[hub].traders:
                if got >= qty:
                    break
                got += c.buy_from(tid, item, qty - got, sq["wallet"], npc=True)
            if got < qty:
                miss = qty - got
                w.unmet_units[(region, item)] = w.unmet_units.get((region, item), 0) + miss
                w.unmet_need_ls += miss * c.items[item]["base"]
                # only empty shelves push prices up; a squad that can't afford food is not effective demand
                if not w.cyc or _shelves_empty(w, hub, item):
                    c.report_demand(region, c.items[item]["cat"], miss * c._unit_weight(item))
        if w.cyc:
            cycles.after_shopping(w, sq, day, hub)
        if w.dist:
            distribution.after_day(w, sq, day, hub)
            if not sq["alive"]:
                continue
        # fighters sell worn loot now and then
        if sq["arch"] in ("rookie", "veteran", "soldier", "bandit") and w.rng.random() < 0.15:
            item = "rifle_t1" if tier < 3 else "rifle_t3"
            c.sell_to(f"{hub}:fence", item, 1, sq["wallet"], cond=w.rng.uniform(20, 60), maxcond=90)


def _shelves_empty(w, hub, item) -> bool:
    c = w.core
    for tid in c.hubs[hub].traders:
        tr = c.traders[tid]
        if item in tr.target and c.items[item]["cat"] in tr.sells and                 tr.inventory.get(item, 0) > int(tr.target[item] * tr.player_reserve):
            return False
    return True


def _bandit_robbery(w, sq, hub):
    """Bandits fence a share of what was stolen in their region (lost caravan cargo)."""
    c = w.core
    region = sq["region"]
    pool = w.stolen.get(region, 0.0)
    if pool <= 0:
        return
    bandits = [s for s in w.squads if s["alive"] and s["arch"] == "bandit" and s["region"] == region]
    take = pool * arch(w, "bandit").get("robbery_share", 0.4) / max(1, len(bandits))
    fence = c.traders[f"{hub}:fence"]
    cash = min(cents(take), fence.cash)
    if cash > 0:
        fence.cash -= cash
        sq["wallet"][0] += cash
        c.log_flow(cash, "stolen_goods_fenced", "move")
    w.stolen[region] = max(0.0, pool - take)


def npc_trader_haul(w, sq, hubs):
    """NPC peddlers do small cash hauls between hubs: they compete with smuggling players."""
    from world import travel_days  # local import to avoid a cycle
    c = w.core
    a = arch(w, "npc_trader")
    src_r = sq["region"]
    best = None
    for dst_r, dst_h in hubs.items():
        if dst_r == src_r:
            continue
        for item, spec in c.items.items():
            sellers = [tid for tid in c.hubs[hubs[src_r]].traders
                       if c.ask(tid, item) is not None and c.traders[tid].inventory.get(item, 0) > 0]
            buyers = [tid for tid in c.hubs[dst_h].traders if c.bid(tid, item) is not None]
            if not sellers or not buyers:
                continue
            s = min(sellers, key=lambda x: c.ask(x, item))
            b = max(buyers, key=lambda x: c.bid(x, item))
            margin = c.bid(b, item) / c.ask(s, item) - 1 - 0.02 * travel_days(src_r, dst_r)
            if margin > a.get("min_margin", 0.06) and (best is None or margin > best[0]):
                best = (margin, item, s, b)
    if not best:
        return
    _, item, s, b = best
    qty = max(1, int(a.get("haul_kg", 15) / c.items[item]["kg"]))
    got = c.buy_from(s, item, qty, sq["wallet"], npc=True)
    if got:
        c.sell_to(b, item, got, sq["wallet"])


# ============================================================================ churn

def churn(w, day: int):
    c = w.core
    ch = cfg(w).get("churn", {})
    for sq in w.squads:
        if not sq["alive"]:
            if day >= sq["respawn_day"]:
                fresh = new_squad(w, sq["region"], sq["arch"])
                if sq.pop("arriving", False):
                    w.arrivals += 1
                sq.update(fresh)
                c.log_flow(sq["wallet"][0], "npc_arrival", "in")
            continue
        if sq.get("away_until", -1) > day:
            continue
        if sq.get("away_until", -1) == day:
            _resolve_expedition(w, sq, day)
            continue
        a = arch(w, sq["arch"])
        if w.cyc and cycles.broke_exit(w, sq, day):
            continue
        if w.rng.random() < a.get("death", 0) * (cycles.death_mult(w, sq) if w.cyc else 1.0):
            kill(w, sq, day, "death")
            continue
        need = sq.get("need_ls", w.t["npc_income"]["default_need"])
        if ls(sq["wallet"][0]) / max(1.0, need) > ch.get("leave_if_savings_days_over", 1e9) and \
                w.rng.random() < ch.get("leave_chance_per_day", 0):
            ex = cfg(w).get("expeditions")
            if ex and w.rng.random() < ex["share_of_leavers"]:
                lo, hi = ex["days"]
                sq["away_until"] = day + int(w.rng.integers(lo, hi + 1))
                sq["carried"] = sq["wallet"][0]
                w.expeditions += 1
                continue
            c.log_flow(sq["wallet"][0], "npc_leave_rich", "out")
            sq["wallet"][0] = 0
            _mark_gone(w, sq, day)
            w.left_rich += 1


def _resolve_expedition(w, sq, day):
    """Back from the Heart of the zone with rare finds, or lost and never found (pure burn)."""
    c = w.core
    ex = cfg(w)["expeditions"]
    sq["away_until"] = -1
    carried = sq.pop("carried", sq["wallet"][0])
    if w.rng.random() < ex["return_chance"]:
        # rare finds sold to a research buyer: money comes from the buyer's existing cash
        hubs = {r: spec.get("hub", r) for r, spec in w.t["regions"].items() if not r.startswith("_")}
        border = w.t.get("geography", {}).get("border", "Outer")
        for region in (sq["region"], border):
            tid = f"{hubs[region]}:research"
            if tid in c.traders:
                buyer = c.traders[tid]
                pay = min(int(carried * ex["return_gain"]), buyer.cash)
                if pay > 0:
                    buyer.cash -= pay
                    units = max(1, int(ls(pay) / max(1.0, c.fair("rare_common", region))))
                    buyer.inventory["rare_common"] = buyer.inventory.get("rare_common", 0) + units
                    sq["wallet"][0] += pay
                    c.log_flow(pay, "expedition_finds_sold", "move")
                    w.exp_income_ls += ls(pay)
                break
        w.exp_returned += 1
    else:
        lost = sq["wallet"][0]
        c.log_flow(lost, "npc_lost_in_zone", "out")
        w.exp_burned_ls += ls(lost)
        sq["wallet"][0] = 0
        _mark_gone(w, sq, day)
        w.exp_lost += 1


def kill(w, sq, day, reason):
    """A squad dies: bandits loot part of its money, the rest is lost to the zone."""
    c = w.core
    ch = cfg(w).get("churn", {})
    money = sq["wallet"][0]
    looters = [s for s in w.squads if s["alive"] and s["arch"] == "bandit" and s["region"] == sq["region"] and s is not sq]
    share = int(money * ch.get("loot_share_to_bandits", 0.5)) if looters else 0
    if share:
        looters[int(w.rng.integers(len(looters)))]["wallet"][0] += share
    c.log_flow(money - share, "npc_" + reason, "out")
    sq["wallet"][0] = 0
    _mark_gone(w, sq, day)
    w.deaths += 1


def _mark_gone(w, sq, day):
    lo, hi = cfg(w).get("churn", {}).get("respawn_after_days", [5, 15])
    sq["alive"] = False
    sq["respawn_day"] = day + int(w.rng.integers(lo, hi + 1) * thermostat.arrival_delay_mult(w))


# ============================================================================ power grid

def grid_day(w, day: int, hubs: dict):
    c = w.core
    g = cfg(w)["grid"]
    season = (day // 50) % 4
    for region, hub in hubs.items():
        solar, wind = g["capacity"][region]
        cap = solar * g["sun_by_season"][season] + wind * g["wind_by_season"][season]
        if w.rng.random() < g["sabotage_chance_per_hub_day"]:
            w.sabotage_until[region] = day + g["sabotage_days"]
            w.events.append((day, region, "sabotage"))
        if day < w.sabotage_until.get(region, -1):
            cap *= g["sabotage_capacity"]
        left = cap
        relay_ok = left >= g["relay_kwh"]
        left = max(0.0, left - g["relay_kwh"])
        water_target = cfg(w)["production"]["well_water_per_day"]
        purifier_need = water_target / 100 * cfg(w)["production"]["purifier_kwh_per_100_water"]
        water_share = min(1.0, left / purifier_need) if purifier_need else 1.0
        left = max(0.0, left - purifier_need)
        left = max(0.0, left - g["cold_storage_kwh"])
        charge_units = int(left / g["kwh_per_charge"])
        demand = expected_daily_need(w, region).get("battery_charge", 0) + 1
        shortfall = max(0.0, 1 - charge_units / max(1.0, demand))
        if shortfall > 0:
            c.post_signal(Signal(region, "power", 1 + g["charge_price_signal_per_shortfall"] * shortfall,
                                 day + 1, "Grid.Shortfall"))
        w.grid_state[region] = {"relay_ok": relay_ok, "water_share": water_share, "charges": charge_units}
        w.grid_log.append((day, region, cap, relay_ok, shortfall))
        # charges go to the hub's general seller (grid run by the hub's faction: fee leaves the zone)
        gen = c.traders[f"{hub}:general"]
        need = gen.target.get("battery_charge", 0) - gen.inventory.get("battery_charge", 0)
        qty = max(0, min(need, charge_units))
        if qty:
            fee = cents(qty * c.items["battery_charge"]["base"] * 0.3 * c.inflation())
            c.deliver_stock(gen.tid, "battery_charge", qty, fee)


# ============================================================================ local production

def production_day(w, day: int, hubs: dict):
    c = w.core
    pr = cfg(w)["production"]
    share = pr["local_price_share"]
    for region, hub in hubs.items():
        # producer raids: kill one producer squad -> local shortage until it respawns
        if w.rng.random() < pr["producer_raid_chance_per_region_day"]:
            prods = [s for s in w.squads if s["alive"] and s["region"] == region and "produces" in arch(w, s["arch"])]
            if prods:
                victim = prods[int(w.rng.integers(len(prods)))]
                kill(w, victim, day, "raid")
                w.raids.append((day, region, list(arch(w, victim["arch"]).get("produces", {}))))
                w.events.append((day, region, "producer_raid"))
        # producers deliver to the hub's traders that handle their goods
        for sq in w.squads:
            if not sq["alive"] or sq["region"] != region:
                continue
            mult = cycles.output_mult(w, sq, day, hub) if w.cyc else 1.0
            for item, qty in arch(w, sq["arch"]).get("produces", {}).items():
                _deliver_local(w, hub, item, int(round(qty * mult)), share, sq["wallet"])
        # the hub well (needs power for purification)
        water = int(pr["well_water_per_day"] * w.grid_state.get(region, {}).get("water_share", 1.0))
        _deliver_local(w, hub, "water", water, 0.3, None)


def _deliver_local(w, hub, item, qty, price_share, producer_wallet):
    c = w.core
    cat = c.items[item]["cat"]
    for tid in c.hubs[hub].traders:
        tr = c.traders[tid]
        if qty <= 0:
            return
        handles = cat in tr.sells or cat in tr.buys
        if not handles or item not in tr.target:
            continue
        cb = (w.t.get("cycles") or {}).get("cobweb") if producer_wallet is not None else None
        glut = cb["glut_room"] if cb else 1.0
        room = tr.target[item] * 1.5 - tr.inventory.get(item, 0) if cat in tr.buys else tr.target[item] * glut - tr.inventory.get(item, 0)
        take = int(max(0, min(qty, room)))
        if take <= 0:
            continue
        if cb:
            # producers are paid at the market: a share of the trader's mid (glut -> low pay)
            unit = cents(c.mid(tid, item) * cb["local_share_of_mid"])
        else:
            unit = cents(c.items[item]["base"] * price_share * c.inflation())
        take = min(take, tr.cash // max(1, unit))
        if take <= 0:
            continue
        cost = take * unit
        tr.inventory[item] = tr.inventory.get(item, 0) + take
        c.record_cost(tid, item, unit / 100.0, take)
        tr.cash -= cost
        if producer_wallet is not None:
            producer_wallet[0] += cost
            c.log_flow(cost, "local_production", "move")
        else:
            c.log_flow(cost, "hub_utility_fee", "out")
        c.flow_acc[c.region_of(tr)][cat] -= take * c._unit_weight(item)
        qty -= take


# ============================================================================ trade orders

def orders_day(w, day: int, hubs: dict):
    """Traders short on stock post 'bring N units by day X' orders at a premium."""
    c = w.core
    o = cfg(w)["orders"]
    w.orders = [od for od in w.orders if od["deadline"] >= day and not od["filled"]]
    open_keys = {(od["tid"], od["item"]) for od in w.orders}
    for region, hub in hubs.items():
        tr = c.traders[f"{hub}:general"]
        for item, tgt in tr.target.items():
            if c.items[item]["cat"] not in tr.sells or item == "battery_charge":
                continue
            if tr.inventory.get(item, 0) < o["post_below_target_share"] * tgt and (tr.tid, item) not in open_keys:
                # priced off a normal (fully stocked) ask, not the inflated shortage ask
                ask = c.ask(tr.tid, item, inv_override=tgt)
                if o.get("cap_vs_import"):
                    # a trader won't pay a runner much more than its own supply chain costs
                    from world import HOPS, BORDER
                    geo = w.t.get("geography", {})
                    hops = HOPS.get((geo.get("border", BORDER), region), 0)
                    imp = c.items[item]["base"] * 0.7 * c.inflation() * (1 + geo.get("import_cost_per_hop", 0) * hops)
                    ask = min(ask, imp * o["cap_vs_import"])
                w.orders.append({"tid": tr.tid, "region": region, "item": item, "qty": max(1, int(0.5 * tgt)),
                                 "price": ask * o["premium"], "deadline": day + o["deadline_days"], "filled": False,
                                 "posted": day})
                w.orders_posted += 1
    # NPC traders fill some orders first
    for od in w.orders:
        if od["filled"] or w.rng.random() > o["npc_fill_chance_per_day"]:
            continue
        haulers = [s for s in w.squads if s["alive"] and s["arch"] == "npc_trader"]
        if not haulers:
            continue
        h = haulers[int(w.rng.integers(len(haulers)))]
        if fill_order(w, od, h["wallet"], hubs, exclude_region=od["region"]):
            w.orders_npc_filled += 1


def fill_order(w, od, wallet, hubs, exclude_region=None) -> float:
    """Buy the goods at the cheapest other hub and deliver them. Returns profit in LS (0 if not filled)."""
    c = w.core
    best = None
    for region, hub in hubs.items():
        if region == exclude_region:
            continue
        for tid in c.hubs[hub].traders:
            if c.traders[tid].inventory.get(od["item"], 0) >= od["qty"] and c.ask(tid, od["item"]) is not None:
                a = c.ask(tid, od["item"])
                if best is None or a < best[0]:
                    best = (a, tid)
    if not best:
        return 0.0
    before = wallet[0]
    got = c.buy_from(best[1], od["item"], od["qty"], wallet, npc=False)
    if got < od["qty"]:
        # partial: sell back what we got is not modelled; deliver partial
        if got == 0:
            return 0.0
    dest = c.traders[od["tid"]]
    pay = cents(od["price"] * got)
    pay = min(pay, dest.cash)
    dest.cash -= pay
    wallet[0] += pay
    dest.inventory[od["item"]] = dest.inventory.get(od["item"], 0) + got
    c.record_cost(od["tid"], od["item"], od["price"], got)
    od["filled"] = True
    return ls(wallet[0] - before)


# ============================================================================ metrics

def gini(values) -> float:
    v = np.sort(np.asarray([x for x in values if x >= 0], dtype=float))
    if len(v) == 0 or v.sum() == 0:
        return 0.0
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))

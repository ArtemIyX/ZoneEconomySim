"""A small fake world that feeds the core the same kinds of inputs the game will.

Everything here is a MODELLING ASSUMPTION (squad counts, needs, event odds),
not doc content - it exists only to drive the core realistically.
"""
from __future__ import annotations

import numpy as np

import heapq

import cycles
import distribution
import living
import thermostat
import units
from core import EconomyCore, Hub, Signal, Trader, cents, load_tuning

SELLER_TARGETS = {
    "bread": 40, "canned": 30, "water": 60, "bandage": 30, "medkit": 8,
    "ammo545_pack": 40, "ammo545_ap": 10, "rifle_t1": 4, "rifle_t3": 2, "vest_t3": 2,
}
BUYER_TARGETS = {"rifle_t1": 5, "rifle_t3": 3, "vest_t3": 3, "parts": 10, "creature_part": 12,
                 "rare_common": 4, "rare_rare": 2, "scrap": 40, "ammo545_pack": 20,
                 "bandage": 20, "medkit": 6}

_T0 = load_tuning()
REGIONS = {k: v for k, v in _T0["regions"].items() if not k.startswith("_")}
HUBS = {r: spec.get("hub", r) for r, spec in REGIONS.items()}
_GEO = _T0.get("geography", {})
BORDER = _GEO.get("border", next(iter(HUBS)))


def _shortest(edges, weight=True):
    adj: dict[str, list] = {r: [] for r in HUBS}
    for a, b, d in edges:
        adj[a].append((b, d if weight else 1))
        adj[b].append((a, d if weight else 1))
    dist = {}
    for src in HUBS:
        best = {src: 0.0}
        pq = [(0.0, src)]
        while pq:
            dd, u = heapq.heappop(pq)
            if dd > best.get(u, 1e18):
                continue
            for v, w in adj[u]:
                if dd + w < best.get(v, 1e18):
                    best[v] = dd + w
                    heapq.heappush(pq, (dd + w, v))
        for dst, dd in best.items():
            dist[(src, dst)] = dd
    return dist


_EDGES = _GEO.get("travel_edges", [["Outer", "Middle", 0.5], ["Middle", "Deep", 0.5]])
TRAVEL_DAYS = _shortest(_EDGES)
HOPS = _shortest(_EDGES, weight=False)

SEASONS = [  # 200-day year, 4 seasons (assumption), signals from the doc
    ("Autumn", [("food", 0.85)]),
    ("Winter", [("food", 1.2), ("meds", 1.15)]),
    ("Spring", [("creature", 0.9)]),
    ("Summer", [("water", 1.15)]),
]


def travel_days(a: str, b: str) -> float:
    return 0.0 if a == b else TRAVEL_DAYS[(a, b)]


class World:
    def __init__(self, tuning: dict, seed: int, preset_reserve=0.30, players=1, supply_s=0.3):
        tuning = units.resolved(tuning)     # days of living -> LS, item prices from effort
        self.t = tuning
        self.rng = np.random.default_rng(seed)
        self.core = EconomyCore(tuning, seed)
        self.squads: list[dict] = []
        self.events: list[tuple] = []          # (day, region, kind)
        self.storm_today = False
        self.unmet_need_ls = 0.0
        self.cold_until = -1          # severe-winter shock: consumption multiplier until this day
        self.cold_mult = 1.0
        self.export_lost = 0
        # living economy state
        self.living = "living" in tuning
        self.stolen: dict[str, float] = {}
        self.raids: list[tuple] = []
        self.sabotage_until: dict[str, int] = {}
        self.grid_state: dict[str, dict] = {}
        self.grid_log: list[tuple] = []
        self.orders: list[dict] = []
        self.orders_posted = 0
        self.orders_npc_filled = 0
        self.deaths = 0
        self.left_rich = 0
        self.expeditions = 0
        self.exp_returned = 0
        self.exp_lost = 0
        self.exp_burned_ls = 0.0
        self.exp_income_ls = 0.0
        # roadmap phase 1 (boom-and-bust)
        self.cyc = bool(tuning.get("cycles"))
        self.dev = 1.0
        self.distress_log: list[tuple] = []
        self.distress_sales = 0
        self.rebuys = 0
        self.broke_npc_days = 0
        self.npc_days = 0
        self.max_broke_streak = 0
        self.broke_deaths = 0
        self.broke_leaves = 0
        self.arrivals = 0
        thermostat.init(self)
        # roadmap phase 2 (distribution)
        self.dist = distribution.on(self)
        self.faction_pot: dict[str, int] = {}
        self.labour: dict[str, float] = {}
        if self.dist:
            distribution.init(self)
        self.unmet_units: dict[tuple, float] = {}     # (region, item) -> units missed since last restock
        self.demand_ema: dict[tuple, float] = {}      # (trader, item) -> learned units per day
        self.base_target: dict[tuple, int] = {}       # (trader, item) -> target from the initial sizing
        scale = 1 + supply_s * (players - 1)
        self._build(preset_reserve, scale)

    # ------------------------------------------------------------------ build
    def _trader(self, tid, hub, role, sells, buys, want, targets, cash_ls, reserve, scale):
        targets = {k: max(1, int(v * scale)) for k, v in targets.items()}
        if buys:
            mults = self.t.get("traders", {}).get("buyer_cash_region_mult", [1, 1, 1])
            cash_ls *= mults[self._tier(self.core.hubs[hub].region) - 1]
        tr = Trader(tid=tid, hub=hub, role=role, sells=set(sells), buys=set(buys), want=want,
                    inventory=dict(targets), target=targets, cash=cents(cash_ls * scale),
                    cash_max=cents(cash_ls * scale), player_reserve=reserve)
        self.core.traders[tid] = tr
        self.core.hubs[hub].traders.append(tid)

    def _build(self, reserve, scale):
        c = self.core
        pool = self.t["traders"]["pool"]          # cash pools by role (days of living, resolved to LS)
        for region, hub in HUBS.items():
            c.hubs[hub] = Hub(hub, region)
            spec = REGIONS[region]
            want = {"food": 0.8, "water": 0.8, "ammo": 0.9, "meds": 0.9}
            want.update(spec.get("wants", {}))
            # permanent regional price differences (geography): a baseline signal per category
            for cat, m in spec.get("baseline", {}).items():
                strength = self.t.get("geography", {}).get("baseline_strength", 1.0)
                c.set_baseline(region, cat, 1 + (m - 1) * strength)
            self._trader(f"{hub}:general", hub, "general",
                         ["food", "water", "meds", "ammo", "weapons", "armor"], [], want,
                         SELLER_TARGETS, pool["general"], reserve, scale)
            self._trader(f"{hub}:fence", hub, "fence", ["weapons", "ammo", "armor"],
                         ["weapons", "armor", "ammo", "parts"], {"weapons": 1.0, "ammo": 1.1},
                         {k: v for k, v in BUYER_TARGETS.items()
                          if k in ("rifle_t1", "rifle_t3", "vest_t3", "parts", "ammo545_pack")},
                         pool["fence"], reserve, scale)
            self._trader(f"{hub}:medic", hub, "medic", ["meds", "food", "water"],
                         ["meds"], {"meds": 1.1, "food": 1.0},
                         {"bandage": 20, "medkit": 6, "bread": 20, "water": 30}, pool["medic"], reserve, scale)
            self._trader(f"{hub}:hunterbuyer", hub, "hunter", ["food"], ["creature"], {},
                         {"creature_part": 12, "canned": 10}, pool["hunter"], reserve, scale)
            if "research" in spec.get("traders", []):
                self._trader(f"{hub}:research", hub, "research", [], ["rare"], {},
                             {"rare_common": 4, "rare_rare": 2}, pool["research"], reserve, scale)
            if "scrap" in spec.get("traders", []):
                self._trader(f"{hub}:scrap", hub, "scrap", [], ["junk", "parts"], {},
                             {"scrap": 40, "parts": 10}, pool["scrap"], reserve, scale)
        self._stock_extra_items()
        if self.living:
            living.build_population(self)
            if self.cyc:
                cycles.setup_population(self)
            living.setup_traders(self, HUBS)
        else:
            for region in HUBS:
                for i in range(8):
                    self.squads.append({"region": region, "members": 4, "arch": "uniform", "alive": True,
                                        "wallet": [cents(self.t["npc_income"]["nonliving_wallet"]
                                                         * (1 + 0.5 * self._tier(region)))]})
        if self.size_stock_from_demand:
            self._size_stock()
        if self.cyc:
            cycles.setup_traders(self)
        self._set_cost_anchors()

    def _stock_extra_items(self):
        """Items that declare "stock": {role: qty} (e.g. modded items) are carried by that role at every hub."""
        c = self.core
        for item, spec in self.t["items"].items():
            if item.startswith("_") or "stock" not in spec:
                continue
            cat = spec["cat"]
            for hub in c.hubs:
                for role, qty in spec["stock"].items():
                    tid = f"{hub}:{role}"
                    if tid not in c.traders:
                        continue
                    tr = c.traders[tid]
                    if role in ("general", "medic", "hunterbuyer"):
                        tr.sells |= {cat}
                    else:
                        tr.buys |= {cat}
                    tr.target[item] = int(qty)
                    tr.inventory[item] = int(qty)

    def _apply_shocks(self, day: int):
        """Scripted shocks for the robustness suite (tuning "shocks": list). Amounts are in days of living."""
        c = self.core
        for sh in self.t.get("shocks", []):
            start, kind = sh["day"], sh["kind"]
            hub = HUBS[sh.get("region", BORDER)]
            region = c.hubs[hub].region
            if kind in ("dump", "farm"):
                last = start if kind == "dump" else start + sh.get("duration", 60) - 1
                if not (start <= day <= last):
                    continue
                n = sh["units"] if kind == "dump" else sh["units_per_day"]
                wallet = [0]
                buyers = [t for t in c.hubs[hub].traders if c.bid(t, sh["item"]) is not None]
                sold = c.sell_to(buyers[0], sh["item"], n, wallet) if buyers else 0
                # whatever buyers can't pay for is dumped on the market anyway (sold off cheap elsewhere)
                if n - sold > 0 and buyers:
                    tr = c.traders[buyers[0]]
                    tr.inventory[sh["item"]] = tr.inventory.get(sh["item"], 0) + (n - sold)
                c.report_demand(region, c.items[sh["item"]]["cat"], -n * c._unit_weight(sh["item"]))
                c.log_flow(wallet[0], "shock_" + kind, "out")      # the player walks off with the cash
            elif kind == "cash_drop" and day == start:
                squads = [sq for sq in self.squads if sq["alive"] and sq["region"] == region]
                amount = cents(sh["amount"] * c.inflation())
                for sq in squads:
                    sq["wallet"][0] += amount // max(1, len(squads))
                c.log_flow(amount, "shock_cash_drop", "in")

    def _set_cost_anchors(self):
        """Input to the core's cost-basis memory: a general seller normally pays its import cost."""
        c = self.core
        geo = self.t.get("geography", {})
        for region, hub in HUBS.items():
            tr = c.traders[f"{hub}:general"]
            hops = HOPS.get((geo.get("border", BORDER), region), 0)
            for item in tr.target:
                c.set_cost_anchor(tr.tid, item, c.items[item]["base"] * 0.7 * (1 + geo.get("import_cost_per_hop", 0) * hops))

    size_stock_from_demand = True
    LOCAL_ONLY = {"meat", "battery_charge"}   # produced inside the zone only
    RESTOCK_DAYS = 3
    SAFETY = 1.3

    def daily_npc_need(self, region: str) -> dict[str, float]:
        if self.living:
            return living.expected_daily_need(self, region)
        tier = self._tier(region)
        sq = [s for s in self.squads if s["region"] == region]
        n = sum(s["members"] for s in sq)
        return {"bread": 2 * n + 3, "canned": n + 1, "water": 3 * n + 3, "ammo545_pack": 0.5 * tier * n + 2 * tier,
                "bandage": len(sq) * 2 + 2, "medkit": sum(min(1.0, 0.1 * tier * s["members"]) for s in sq) + 1}

    def _size_stock(self):
        """Proposed doc rule: StockProfile target = expected daily demand x restock interval x safety."""
        c = self.core
        for region, hub in HUBS.items():
            tr = c.traders[f"{hub}:general"]
            for item, per_day in self.daily_npc_need(region).items():
                tgt = int(np.ceil(per_day * self.RESTOCK_DAYS * self.SAFETY / (1 - tr.player_reserve)))
                tr.target[item] = max(tr.target.get(item, 1), tgt)
                tr.inventory[item] = tr.target[item]
            # working capital follows turnover, not the catalogue: necessities NPCs buy every day, plus a
            # small share of the durable shelf (rifles, vests, modded gear sell slowly)
            fl = self.t["traders"].get("float")
            need = self.daily_npc_need(region)
            if fl:
                need_cycle = sum(per_day * self.RESTOCK_DAYS * c.items[i]["base"] * 0.7 for i, per_day in need.items())
                durable = sum(c.items[i]["base"] * 0.7 * q for i, q in tr.target.items() if i not in need)
                working = need_cycle * fl["need_cycles"] + durable * fl["durable_share"]
            else:
                working = 1.5 * sum(c.items[i]["base"] * 0.7 * q for i, q in tr.target.items())
            tr.cash = tr.cash_max = max(tr.cash_max, cents(working))
            self.base_target.update({(tr.tid, i): q for i, q in tr.target.items()})
        if self.living:
            # buyers must absorb local production over an export cycle (4 days) on top of player/NPC sales
            for region, hub in HUBS.items():
                inflow: dict[str, float] = {}
                for sq in self.squads:
                    if sq["region"] == region:
                        for item, q in living.arch(self, sq["arch"]).get("produces", {}).items():
                            inflow[item] = inflow.get(item, 0) + q
                for tid in c.hubs[hub].traders:
                    tr = c.traders[tid]
                    for item, q in inflow.items():
                        if c.items[item]["cat"] in tr.buys and item in tr.target:
                            tr.target[item] = max(tr.target[item], int(q * 4))

    def _tier(self, region):
        return self.t["regions"][region]["tier"]

    # ------------------------------------------------------------------ daily
    def step_day(self, day: int):
        c = self.core
        thermostat.day(self, day)
        if self.t.get("shocks"):
            self._apply_shocks(day)
        if self.cyc:
            cycles.world_day(self, day)
        if self.dist:
            distribution.world_day(self, day)
        self._season(day)
        self._events(day)
        if self.living:
            living.grid_day(self, day, HUBS)
            living.production_day(self, day, HUBS)
            living.orders_day(self, day, HUBS)
            living.npc_day(self, day, HUBS)
            living.churn(self, day)
        else:
            self._npc_day(day)
        if day % 3 == 0:
            self._deliveries(day)
        if day % 4 == 0:
            self._exports()
        self._trickle_and_remit()
        c.advance_time(1.0)

    def _season(self, day):
        if day % 50 == 0:
            seasons = self.t.get("seasons") or [{"name": n, "signals": dict(sg)} for n, sg in SEASONS]
            sn = seasons[(day // 50) % len(seasons)]
            name, sigs = sn["name"], sn["signals"].items()
            for cat, mult in sigs:
                self.core.post_signal(Signal(None, cat, mult, day + 50, f"Season.{name}"))

    def _events(self, day):
        c = self.core
        self.storm_today = self.rng.random() < 0.1
        if self.storm_today:
            c.post_signal(Signal(None, "rare", 0.9, day + 2, "Event.StormGlut"))
        for region in HUBS:
            if self.rng.random() < 1 / 30 * thermostat.shortage_odds_mult(self):
                self.events.append((day, region, "war"))
                for cat, m in (("ammo", 1.3), ("meds", 1.2), ("armor", 1.15)):
                    c.post_signal(Signal(region, cat, m, day + 7, "Event.War"))
            if self.rng.random() < 1 / 45 * thermostat.shortage_odds_mult(self):
                self.events.append((day, region, "blockade"))
                c.post_signal(Signal(region, None, 1.25, day + 4, "Event.Blockade"))
        if self.cyc:
            cycles.glut_events(self, day, HUBS)
            cycles.wholesale_day(self, day, HUBS)

    def cold_factor(self, day) -> float:
        return self.cold_mult if day < self.cold_until else 1.0

    def blockaded(self, region, day):
        return any(r == region and k == "blockade" and d <= day < d + 4 for d, r, k in self.events)

    def _npc_day(self, day):
        c = self.core
        for sq in self.squads:
            region, n, tier = sq["region"], sq["members"], self._tier(sq["region"])
            hub = HUBS[region]
            cold = self.cold_factor(day)
            shopping = [("bread", int(round(2 * n * cold))), ("canned", int(round(n * cold))),
                        ("water", int(round(3 * n * cold))),
                        ("ammo545_pack", int(0.5 * tier * n)), ("bandage", int(round(n // 2 * cold))),
                        ("medkit", 1 if self.rng.random() < 0.1 * tier * n * cold else 0)]
            # income from the world (hunting, salvage, faction pay) - money enters the zone.
            # Doc rule: NPC income covers needs priced at real asks. Squads with savings beyond
            # a few days of needs earn less (they work less / faction pay shrinks).
            need_ls = self._need_cost_at_asks(hub, shopping) + n * self.t["npc_income"]["gear_wear_per_member_tier"] * tier
            savings_days = (sq["wallet"][0] / 100.0) / max(1.0, need_ls)
            npc = self.t.get("npc_income", {})
            lo, hi = npc.get("pay_vs_need", [0.95, 1.1])
            full, zero = npc.get("savings_taper_days", [3, 10])
            taper = min(1.0, max(0.0, (zero - savings_days) / (zero - full)))
            pay = cents(need_ls * self.rng.uniform(lo, hi) * taper)
            sq["wallet"][0] += pay
            c.log_flow(pay, "npc_income", "in")
            for item, qty in shopping:
                got = 0
                for tid in c.hubs[hub].traders:
                    if got >= qty:
                        break
                    got += c.buy_from(tid, item, qty - got, sq["wallet"], npc=True)
                if got < qty:
                    miss = qty - got
                    self.unmet_need_ls += miss * c.items[item]["base"]
                    c.report_demand(region, c.items[item]["cat"], miss * c._unit_weight(item))
            # occasionally sell worn loot to the fence
            if self.rng.random() < 0.15:
                item = "rifle_t1" if tier < 3 else "rifle_t3"
                c.sell_to(f"{hub}:fence", item, 1, sq["wallet"], cond=self.rng.uniform(20, 60), maxcond=90)

    def _need_cost_at_asks(self, hub: str, shopping) -> float:
        """NPC budgets use the hub's lowest asks at the start of the day (cached per day)."""
        c = self.core
        if getattr(self, "_ask_day", None) != c.day:
            self._ask_day = c.day
            self._ask_cache = {}
        total = 0.0
        for item, qty in shopping:
            if qty <= 0:
                continue
            key = (hub, item)
            unit = self._ask_cache.get(key)
            if unit is None:
                asks = [a for a in (c.ask(tid, item) for tid in c.hubs[hub].traders) if a is not None]
                unit = min(asks) if asks else c.items[item]["base"] * 1.35
                self._ask_cache[key] = unit
            total += unit * qty
        return total

    def _learn_demand(self, days_since: int):
        """Doc sizing rule on live demand: target = daily demand x restock days x 1.3 / (1 - reserve),
        where daily demand is a ~7-day moving average of sales plus unmet demand (general sellers)."""
        c = self.core
        alpha = 1 - np.exp(-days_since / 7.0)
        for region, hub in HUBS.items():
            tr = c.traders[f"{hub}:general"]
            for item in list(tr.target):
                if item in ("battery_charge",):
                    continue
                observed = (tr.sold_units.get(item, 0) + self.unmet_units.get((region, item), 0)) / days_since
                key = (tr.tid, item)
                ema = self.demand_ema.get(key, observed)
                ema = ema + alpha * (observed - ema)
                self.demand_ema[key] = ema
                learned = int(np.ceil(ema * self.RESTOCK_DAYS * self.SAFETY / (1 - tr.player_reserve)))
                tr.target[item] = max(self.base_target.get(key, 1), learned)
            tr.sold_units.clear()
        self.unmet_units.clear()

    def _deliveries(self, day):
        c = self.core
        if self.living and day > 0:
            self._learn_demand(self.RESTOCK_DAYS)
        for tid, tr in c.traders.items():
            region = c.region_of(tr)
            if self.blockaded(region, day):
                continue
            for item in list(tr.target):
                if c.items[item]["cat"] not in tr.sells or item in self.LOCAL_ONLY:
                    continue
                need = tr.target[item] - tr.inventory.get(item, 0)
                if need <= 0:
                    continue
                geo = self.t.get("geography", {})
                hops = HOPS.get((geo.get("border", BORDER), region), 0)
                unit_cost = cents(c.items[item]["base"] * 0.7 * c.inflation()
                                  * (1 + geo.get("import_cost_per_hop", 0) * hops))
                afford = tr.cash // max(1, unit_cost)
                qty = int(min(need, afford))
                if qty <= 0:
                    continue
                if self.rng.random() < self.t["regions"][region]["loss_chance"]:
                    arrived = int(qty * self.rng.uniform(0.5, 0.9))
                    # lost cargo is stolen: bandits in the region fence part of it later
                    self.stolen[region] = self.stolen.get(region, 0.0) + (qty - arrived) * c.items[item]["base"]
                else:
                    arrived = qty
                c.deliver_stock(tid, item, arrived, qty * unit_cost)

    def _exports(self):
        """Buyers ship what they bought out of the zone: items leave, cash comes back."""
        c = self.core
        for tid, tr in c.traders.items():
            if not tr.buys:
                continue
            region = c.region_of(tr)
            value = 0.0
            for item in list(tr.inventory):
                if c.items[item]["cat"] not in tr.buys or c.items[item]["cat"] in tr.sells:
                    continue
                keep = int(0.2 * tr.target.get(item, 0))
                out = tr.inventory[item] - keep
                if self.cyc and out > 0:
                    out = max(1, int(out * self.t["cycles"]["exports"]["share_per_trip"] * thermostat.export_mult(self)))
                if out > 0:
                    value += out * c.items[item]["base"] * c.inflation() * 0.30 * 0.6   # avg worn cond factor x 0.6
                    c.remove_stock(tid, item, out)
            # fences also sell worn guns on: count those too
            if tr.role == "fence":
                for item in ("rifle_t1", "rifle_t3", "vest_t3"):
                    out = tr.inventory.get(item, 0) - tr.target.get(item, 0)
                    if self.cyc and out > 0:
                        out = max(1, int(out * self.t["cycles"]["exports"]["share_per_trip"] * thermostat.export_mult(self)))
                    if out > 0:
                        value += out * c.items[item]["base"] * c.inflation() * 0.30 * 0.6
                        c.remove_stock(tid, item, out)
            if value <= 0:
                continue
            if self.rng.random() < self.t["regions"][region]["loss_chance"]:
                self.export_lost += 1
                continue
            add = min(cents(value), tr.cash_max - tr.cash) if tr.cash < tr.cash_max else 0
            if add > 0:
                c.add_trader_cash(tid, add, "export")

    def _trickle_and_remit(self):
        c = self.core
        for tid, tr in c.traders.items():
            if tr.buys and tr.cash < tr.cash_max:
                add = min(int(0.05 * tr.cash_max), tr.cash_max - tr.cash)
                c.add_trader_cash(tid, add, "trickle")
            # sellers' profit above 2x their pool leaves the zone (owner remits it out)
            cap = cycles.remit_threshold(self, tr) if self.cyc else 2 * tr.cash_max
            if not tr.buys and tr.cash > cap:
                out = tr.cash - cap
                tr.cash -= out
                c.log_flow(out, "remit", "out")

    # ------------------------------------------------------------------ metrics
    def money_supply(self, players=()) -> int:
        c = self.core
        return sum(tr.cash for tr in c.traders.values()) + sum(s["wallet"][0] for s in self.squads) \
            + sum(self.faction_pot.values()) \
            + sum(p.wallet[0] + getattr(p, "bank", 0) for p in players)

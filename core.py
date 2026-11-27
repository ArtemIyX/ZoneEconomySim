"""Economy core: a Python mirror of the design doc's pure math core.

Money is integer cents. The core knows nothing about the world: it only holds
ledgers, computes quotes from ledger numbers + signals, and commits trades.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TUNING_PATH = Path(__file__).with_name("tuning.json")


def load_tuning(path: Path = TUNING_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cents(ls: float) -> int:
    return int(round(ls * 100))


def ls(c: int) -> float:
    return c / 100.0


def stable_rng(*key) -> np.random.Generator:
    """Counter-based RNG keyed by a tuple (doc: deterministic, reload-safe)."""
    h = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))


# --------------------------------------------------------------------------- ledgers

@dataclass
class Signal:
    region: str | None      # None = everywhere
    cat: str | None         # None = all categories
    mult: float
    end_day: float
    source: str             # tooltip only; the core never branches on it


@dataclass
class Trader:
    tid: str
    hub: str
    role: str
    sells: set[str]
    buys: set[str]
    want: dict[str, float]               # barter want multipliers by category
    inventory: dict[str, int]
    target: dict[str, int]
    cash: int                            # cents
    cash_max: int = 0
    player_reserve: float = 0.30         # share of target NPCs can't buy
    revenue: int = 0                     # telemetry: cents taken in from sales
    sold_units: dict = field(default_factory=dict)   # units sold since the last restock (demand learning)
    import_cost: int = 0                 # telemetry: cents paid for deliveries
    cost_basis: dict = field(default_factory=dict)    # item -> moving average of what it paid (real LS per unit)
    cost_anchor: dict = field(default_factory=dict)   # item -> normal acquisition cost (real LS per unit)


@dataclass
class Hub:
    name: str
    region: str
    traders: list[str] = field(default_factory=list)


@dataclass
class FlowRecord:
    day: float
    amount: int
    reason: str
    direction: str  # "in" (enters zone), "out" (leaves zone), "move"


class EconomyCore:
    def __init__(self, tuning: dict, world_seed: int):
        self.t = tuning
        self.m = tuning["market"]
        self.items = tuning["items"]
        self.seed = world_seed
        self.day = 0.0
        self.regions = {k: v for k, v in tuning["regions"].items() if not k.startswith("_")}
        self.baselines: dict[tuple, float] = {}   # (region, cat) -> permanent regional multiplier (input)
        # per-day price cache: fair prices only change when the day, a signal or a baseline changes
        self._ver = 0
        self._stamp = None
        self._fair_cache: dict[tuple, float] = {}
        self._cond_cache: dict[tuple, float] = {}
        self.index: dict[str, dict[str, float]] = {
            r: {c: 1.0 for c in self.categories()} for r in self.regions}
        self.flow_acc: dict[str, dict[str, float]] = {
            r: {c: 0.0 for c in self.categories()} for r in self.regions}
        self.signals: list[Signal] = []
        self.hubs: dict[str, Hub] = {}
        self.traders: dict[str, Trader] = {}
        self.flows: list[FlowRecord] = []
        self._drift_cache: dict[tuple, float] = {}
        self._drift_last: dict[tuple, int] = {}
        # inventory smoothing: EMA of start-of-day inventory + that day's snapshot
        self.inv_ema: dict[tuple, float] = {}
        self.inv_snap: dict[tuple, int] = {}
        # demand pressure: sales value per (region, cat), short vs long moving average
        self.sales_acc: dict[tuple, float] = {}
        self.vel_short: dict[tuple, float] = {}
        self.vel_long: dict[tuple, float] = {}
        self.demand_mults: dict[tuple, float] = {}

    # ---------------------------------------------------------------- helpers
    def categories(self) -> list[str]:
        return sorted({v["cat"] for v in self.items.values()})

    def region_of(self, tr: Trader) -> str:
        return self.hubs[tr.hub].region

    def log_flow(self, amount: int, reason: str, direction: str):
        self.flows.append(FlowRecord(self.day, amount, reason, direction))

    # ---------------------------------------------------------------- inputs
    def advance_time(self, dt_days: float):
        prev_day = int(self.day)
        self.day += dt_days
        self.signals = [s for s in self.signals if s.end_day > self.day]
        for _ in range(prev_day, int(self.day)):
            self._daily_index_update()
            self._daily_inventory_smoothing()
            self._daily_velocity_update()
            self._daily_cost_gravity()
        self._ver += 1

    def _daily_velocity_update(self):
        """Demand pressure (core rule): goods flying off shelves -> prices up; a dead market -> down.
        Compares a short moving average of sales value with a long one per category, zone-wide
        (weight 1 - regional_weight) and per region (regional_weight)."""
        v = self.m.get("velocity")
        if not v:
            return
        a_s = 1 - math.exp(-1.0 / v["short_days"])
        a_l = 1 - math.exp(-1.0 / v["long_days"])
        lo, hi = v["clamp"]
        rw = v.get("regional_weight", 0.0)
        warm = self.day < v["warmup_days"]

        by_cat = v.get("by_cat", {})

        def step(key, x):
            s = self.vel_short.get(key)
            if s is None:
                self.vel_short[key] = self.vel_long[key] = x
                return 1.0
            sd = by_cat.get(key[1], {}).get("short_days")
            s += (1 - math.exp(-1.0 / sd) if sd else a_s) * (x - s)
            l = self.vel_long[key] + a_l * (x - self.vel_long[key])
            self.vel_short[key], self.vel_long[key] = s, l
            if warm or l < v["min_daily_value"]:
                return 1.0
            return s / l

        for cat in self.categories():
            vals = {r: self.sales_acc.pop((r, cat), 0.0) for r in self.regions}
            zone = step(("*", cat), sum(vals.values()))
            for r in self.regions:
                reg = step((r, cat), vals[r]) if rw > 0 else 1.0
                ratio = zone ** (1 - rw) * reg ** rw
                self.demand_mults[(r, cat)] = min(hi, max(lo, ratio ** v["beta"]))

    # ---------------------------------------------------------------- cost-basis memory
    def _cm(self):
        cm = self.m.get("cost_memory")
        return cm if cm and cm.get("enabled") else None

    def cost_anchor(self, tr: Trader, item: str) -> float:
        a = tr.cost_anchor.get(item)
        if a is None:
            share = (self.m.get("cost_memory") or {}).get("default_acquisition_share", 0.7)
            a = self.items[item]["base"] * share
        return a

    def set_cost_anchor(self, tid: str, item: str, unit_ls_real: float):
        """Input: what this trader normally pays per unit (real LS), e.g. its import cost."""
        self.traders[tid].cost_anchor[item] = unit_ls_real

    def record_cost(self, tid: str, item: str, unit_ls: float, qty: int = 1, source: str = "trade"):
        """Input: the trader acquired qty units at unit_ls each (nominal LS).
        source: "import" (deliveries) or "trade" (bought from players, NPCs, producers, orders)."""
        cm = self.m.get("cost_memory")
        if not cm or qty <= 0 or unit_ls <= 0:
            return
        if cm.get("only_imports") and source != "import":
            return
        tr = self.traders[tid]
        real = unit_ls / self.inflation()
        b = tr.cost_basis.get(item, self.cost_anchor(tr, item))
        lr = 1 - (1 - cm["learn_rate"]) ** min(qty, 50)
        tr.cost_basis[item] = b + lr * (real - b)

    def _daily_cost_gravity(self):
        """Anchor gravity: cost basis drifts back toward the normal acquisition cost."""
        cm = self.m.get("cost_memory")
        if not cm:
            return
        g = 1 - math.exp(-math.log(2) / cm["anchor_half_life_days"])
        for tr in self.traders.values():
            for item, b in tr.cost_basis.items():
                tr.cost_basis[item] = b + g * (self.cost_anchor(tr, item) - b)

    GUARD_MARGIN_RANGE = (0.01, 0.5)

    def guard_cap(self, key: str) -> float:
        """Exploit guards are structural, not tunable: cap = 1 - margin, with the margin clamped
        to GUARD_MARGIN_RANGE, so no tuning or mod can push a guard to 1 or above."""
        lo, hi = self.GUARD_MARGIN_RANGE
        return 1.0 - min(hi, max(lo, float(self.m[key])))

    def cost_mult(self, tr: Trader, item: str) -> float:
        """Asks lean on what the trader paid: (cost basis / normal cost)^weight, clamped."""
        cm = self._cm()
        if not cm or item not in tr.cost_basis:
            return 1.0
        lo, hi = cm["clamp"]
        r = tr.cost_basis[item] / max(1e-9, self.cost_anchor(tr, item))
        return min(hi, max(lo, r ** cm["weight"]))

    def demand_mult(self, region: str, cat: str) -> float:
        return self.demand_mults.get((region, cat), 1.0)

    def _daily_inventory_smoothing(self):
        days = self.m.get("inv_smoothing_days")
        if not days:
            return
        alpha = 1 - math.exp(-1.0 / days)
        for tid, tr in self.traders.items():
            for item in tr.target:
                key = (tid, item)
                cur = tr.inventory.get(item, 0)
                ema = self.inv_ema.get(key, float(cur))
                self.inv_ema[key] = ema + alpha * (cur - ema)
                self.inv_snap[key] = cur

    def post_signal(self, sig: Signal):
        self.signals.append(sig)
        self._ver += 1

    def deliver_stock(self, tid: str, item: str, qty: int, cost_paid_out: int):
        tr = self.traders[tid]
        tr.inventory[item] = tr.inventory.get(item, 0) + qty
        tr.cash -= cost_paid_out
        tr.import_cost += cost_paid_out
        self.log_flow(cost_paid_out, "import", "out")
        if qty > 0:
            self.record_cost(tid, item, cost_paid_out / 100.0 / qty, qty, source="import")
        self.flow_acc[self.region_of(tr)][self.items[item]["cat"]] -= qty * self._unit_weight(item)

    def remove_stock(self, tid: str, item: str, qty: int):
        tr = self.traders[tid]
        tr.inventory[item] = max(0, tr.inventory.get(item, 0) - qty)

    def add_trader_cash(self, tid: str, amount: int, reason: str):
        tr = self.traders[tid]
        tr.cash += amount
        self.log_flow(amount, reason, "in")

    def report_demand(self, region: str, cat: str, units: float):
        self.flow_acc[region][cat] += units

    # ---------------------------------------------------------------- math
    def _unit_weight(self, item: str) -> float:
        # normalise flows: one "unit" of demand = market.flow_unit of value (in days of living, resolved to LS)
        return self.items[item]["base"] / self.m.get("flow_unit", 10.0)

    def _daily_index_update(self):
        lam = math.log(2) / self.m["index_half_life_days"]
        lo, hi = self.m["index_clamp"]
        for r, cats in self.index.items():
            for c, val in cats.items():
                flow = self.flow_acc[r][c]
                target = 50.0
                nv = val + self.m["index_k_flow"] * flow / target - lam * (val - 1.0)
                cats[c] = min(hi, max(lo, nv))
                self.flow_acc[r][c] = 0.0

    def cond_factor(self, cond: float = 100, maxcond: float = 100) -> float:
        if cond == 100 and maxcond == 100:
            return 1.0
        key = (cond, maxcond)
        f = self._cond_cache.get(key)
        if f is None:
            f = max(self.m["scrap_floor"],
                    (cond / 100) ** self.m["condition_exp"] * (maxcond / 100) ** self.m["maxcond_exp"])
            if len(self._cond_cache) < 100000:
                self._cond_cache[key] = f
        return f

    def set_baseline(self, region: str, cat: str, mult: float):
        """Input: permanent regional price difference (geography: local production, distance)."""
        self.baselines[(region, cat)] = mult
        self._ver += 1

    def baseline_mult(self, region: str, cat: str) -> float:
        return self.baselines.get((region, cat), 1.0)

    def signal_mult(self, region: str, cat: str) -> float:
        p = 1.0
        for s in self.signals:
            if (s.region in (None, region)) and (s.cat in (None, cat)):
                p *= s.mult
        cap = self.m.get("signal_cap")
        if cap:
            p = min(cap, max(1.0 / cap, p))
        return p * self.baseline_mult(region, cat)

    def inflation(self) -> float:
        """Zone inflation (world setting): prices and fees drift up by a % per game year."""
        lr = self.t.get("long_run", {})
        rate = lr.get("inflation_per_year", 0.0)
        return (1 + rate) ** (self.day / lr.get("days_per_year", 200))

    def fair(self, item: str, region: str, cond=100, maxcond=100) -> float:
        stamp = (self.day, self._ver)
        if stamp != self._stamp:
            self._stamp = stamp
            self._fair_cache.clear()
        key = (item, region)
        base = self._fair_cache.get(key)
        if base is None:
            it = self.items[item]
            base = it["base"] * self.inflation() * self.index[region][it["cat"]] * self.signal_mult(region, it["cat"])                 * self.demand_mult(region, it["cat"])
            self._fair_cache[key] = base
        return base if (cond == 100 and maxcond == 100) else base * self.cond_factor(cond, maxcond)

    def drift(self, hub: str, item: str) -> float:
        """Mean-reverting walk per hub+item, seeded per (world, hub, item, day)."""
        day = int(self.day)
        key = (hub, item, day)
        if key in self._drift_cache:
            return self._drift_cache[key]
        # walk forward deterministically from the last cached day (iterative: no recursion depth limit)
        last = self._drift_last.get((hub, item), -1)
        prev = self._drift_cache.get((hub, item, last), 0.0) if last >= 0 else 0.0
        theta = math.log(2) / self.m["drift_half_life_days"]
        a = math.exp(-theta)
        sigma = self.m["drift_sigma"]
        amp = self.m["drift_amp_max"]
        for dd in range(last + 1, day + 1):
            z = stable_rng(self.seed, hub, item, dd).standard_normal()
            prev = max(-amp, min(amp, prev * a + sigma * math.sqrt(1 - a * a) * z))
            self._drift_cache[(hub, item, dd)] = prev
        self._drift_last[(hub, item)] = max(last, day)
        return self._drift_cache[key]

    def drift_at(self, hub, item, day):
        saved = self.day
        self.day = day
        try:
            return self.drift(hub, item)
        finally:
            self.day = saved

    def spread(self, fair_ls: float, region: str, bargaining: float = 0.0, mult: float = 1.0) -> float:
        m = self.m
        s = m["spread_min"] + m["spread_cheap"] * m["spread_cheap_ref"] / (m["spread_cheap_ref"] + fair_ls)
        s += self.regions[region]["risk_spread"]
        s *= mult
        s_eff = s * (1 - m["haggle_max_reduction"] * bargaining)
        return max(m["spread_floor_after_haggle"], s_eff) if bargaining > 0 else s_eff

    def inv_factor(self, tr: Trader, item: str, inv_override: int | None = None) -> float:
        tgt = max(1.0, tr.target.get(item, 1) * self.m.get("inv_neutral", 1.0))
        inv = tr.inventory.get(item, 0) if inv_override is None else inv_override
        if self.m.get("inv_smoothing_days"):
            # restock jumps are smoothed; trades since the day's snapshot still count fully,
            # so per-unit pricing keeps working inside a trade
            key = (tr.tid, item)
            if key in self.inv_ema:
                inv = max(0.0, self.inv_ema[key] + (inv - self.inv_snap[key]))
        lo, hi = self.m["inv_clamp"]
        return min(hi, max(lo, (tgt / (inv + 1)) ** self.m["epsilon"]))

    def mid(self, tid: str, item: str, cond=100, maxcond=100, inv_override=None) -> float:
        tr = self.traders[tid]
        region = self.region_of(tr)
        return self.fair(item, region, cond, maxcond) * self.inv_factor(tr, item, inv_override) \
            * (1 + self.drift(tr.hub, item))

    def ask(self, tid: str, item: str, bargaining=0.0, inv_override=None) -> float | None:
        tr = self.traders[tid]
        if self.items[item]["cat"] not in tr.sells:
            return None
        region = self.region_of(tr)
        m = self.mid(tid, item, inv_override=inv_override)
        s = self.spread(self.fair(item, region), region, bargaining)
        return m * (1 + s / 2) * self.cost_mult(tr, item)

    def lowest_ask_in_hub(self, hub: str, item: str, bargaining: float = 0.0) -> float | None:
        asks = []
        for tid in self.hubs[hub].traders:
            tr = self.traders[tid]
            if tr.inventory.get(item, 0) > 0:
                a = self.ask(tid, item, bargaining)
                if a is not None:
                    asks.append(a)
        return min(asks) if asks else None

    def bid(self, tid: str, item: str, cond=100, maxcond=100, bargaining=0.0,
            inv_override=None, apply_guard=True) -> float | None:
        tr = self.traders[tid]
        if self.items[item]["cat"] not in tr.buys:
            return None
        region = self.region_of(tr)
        m = self.mid(tid, item, cond, maxcond, inv_override)
        s = self.spread(self.fair(item, region, cond, maxcond), region, bargaining)
        b = m * (1 - s / 2)
        liq = self.m.get("liquidity")
        if liq and tr.cash_max > 0:
            r = tr.cash / tr.cash_max
            if r < liq["full_at"]:
                b *= max(liq["floor"], (max(0.0, r) / liq["full_at"]) ** liq["exp"])
        if apply_guard:
            # same-hub guard: compare with the lowest ask a fully haggling buyer could get in this hub
            # (cheap items have wide spreads, so an unhaggled ask let buy-here-sell-there win)
            low = self.lowest_ask_in_hub(tr.hub, item, bargaining=1.0)
            if low is not None:
                # guard compares like with like: scale the ask by condition
                b = min(b, self.guard_cap("same_hub_guard_margin") * low * self.cond_factor(cond, maxcond))
        return b

    def barter_value(self, tid: str, item: str, cond=100, maxcond=100, apply_cap=True) -> float | None:
        tr = self.traders[tid]
        cat = self.items[item]["cat"]
        want = tr.want.get(cat)
        if want is None:
            return None
        region = self.region_of(tr)
        m = self.mid(tid, item, cond, maxcond)
        s = self.spread(self.fair(item, region, cond, maxcond), region)
        v = m * want   # barter skips the spread: valued at mid x want (cap below still applies)
        if apply_cap and cat in tr.sells:
            # compare with the fully haggled ask: a player who haggles the cash price down
            # must still lose by bartering the item straight back
            own_ask = self.ask(tid, item, bargaining=1.0)
            v = min(v, self.guard_cap("barter_guard_margin") * own_ask * self.cond_factor(cond, maxcond))
        return v

    # ---------------------------------------------------------------- trades
    def buy_from(self, tid: str, item: str, qty: int, wallet: list, bargaining=0.0,
                 npc=False) -> int:
        """Per-unit pricing. wallet = [cents]. Returns units bought."""
        tr = self.traders[tid]
        bought = 0
        for _ in range(qty):
            have = tr.inventory.get(item, 0)
            floor = int(tr.target.get(item, 0) * tr.player_reserve) if npc else 0
            if have <= floor:
                break
            a = self.ask(tid, item, bargaining)
            if a is None:
                break
            price = cents(a)
            if wallet[0] < price:
                break
            wallet[0] -= price
            tr.cash += price
            tr.revenue += price
            tr.sold_units[item] = tr.sold_units.get(item, 0) + 1
            sk = (self.hubs[tr.hub].region, self.items[item]["cat"])
            self.sales_acc[sk] = self.sales_acc.get(sk, 0.0) + self.items[item]["base"]
            tr.inventory[item] = have - 1
            bought += 1
            self.log_flow(price, "trade", "move")
        if bought:
            self.report_demand(self.region_of(tr), self.items[item]["cat"],
                               bought * self._unit_weight(item))
        return bought

    def sell_to(self, tid: str, item: str, qty: int, wallet: list, cond=100, maxcond=100,
                bargaining=0.0) -> int:
        tr = self.traders[tid]
        sold = 0
        for _ in range(qty):
            b = self.bid(tid, item, cond, maxcond, bargaining)
            if b is None:
                break
            price = cents(b)
            if tr.cash < price or price <= 0:
                break
            tr.cash -= price
            wallet[0] += price
            tr.inventory[item] = tr.inventory.get(item, 0) + 1
            sold += 1
            self.log_flow(price, "trade", "move")
            self.record_cost(tid, item, price / 100.0)
        return sold

    # ---------------------------------------------------------------- telemetry
    BASKET = {"bread": 4, "canned": 2, "water": 5, "bandage": 3, "medkit": 1, "ammo545_pack": 4}

    def price_index(self) -> float:
        """Basket priced at traders' mid (fair x inventory x drift), vs base value.
        Mid, not ask: the spread is a constant markup and would hide the level."""
        num = den = 0.0
        for item, q in self.BASKET.items():
            cat = self.items[item]["cat"]
            # each trader measured against its own region's baseline (geography is not instability)
            mids = [self.mid(tid, item) / self.baseline_mult(self.region_of(tr), cat)
                    for tid, tr in self.traders.items() if cat in tr.sells]
            if not mids:
                continue
            num += q * float(np.mean(mids)) / self.inflation()   # index is real (inflation-adjusted)
            den += q * self.items[item]["base"]
        return num / den if den else 1.0

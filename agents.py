"""Scripted players (pacing) and exploit probes.

Player outing yields (kills per outing, drop odds, harvest counts) are
MODELLING ASSUMPTIONS. Prices, pay formulas, upkeep and costs come from the doc.
"""
from __future__ import annotations

import math

import numpy as np

import distribution

from core import Signal, cents, ls
from world import HUBS, World, travel_days

STRATEGIES = {
    "looter":     {"loot": 0.8, "contract": 0.1, "hunt": 0.1},
    "contractor": {"loot": 0.1, "contract": 0.8, "hunt": 0.1},
    "hunter":     {"loot": 0.1, "contract": 0.1, "hunt": 0.8},
    "mixed":      {"loot": 0.34, "contract": 0.33, "hunt": 0.33},
    "hoarder":    {"loot": 0.34, "contract": 0.33, "hunt": 0.33},   # like mixed, but no voluntary sinks
    "smuggler":   {"smuggle": 0.85, "loot": 0.15},                    # trades between hubs for a living
}
INTENSITY = {"loot": 1.0, "contract": 0.8, "hunt": 0.6, "rare": 0.5, "smuggle": 0.6}
SOURCES = ["loot", "contract", "hunt", "rare", "smuggle"]


class Player:
    def __init__(self, world: World, strategy: str, seed: int, start_ls=None):
        self.w, self.c, self.t = world, world.core, world.t
        if start_ls is None:
            start_ls = self.t["sim_agents"]["start"]
        self.strategy = strategy
        self.rng = np.random.default_rng(seed * 7919 + list(STRATEGIES).index(strategy))
        self.wallet = [cents(start_ls)]
        self.tier = 1             # gear tier 1..5
        self.region_tier = 1      # 1 Outer, 2 Middle, 3 Deep - gated by danger/affordability, not kit
        self.busy_days = 0        # remaining days of a multi-day contract
        self.contract_tokens = 0.0
        self.sa = self.t.get("sim_agents", {})
        self.income = {s: 0 for s in SOURCES}
        self.spend = {"survival": 0, "upkeep": 0, "consumables": 0, "gear": 0,
                      "wages": 0, "investment": 0}
        self.companion = False
        self.history = []
        self.broke_days = 0
        self.ammo_stock = 0          # packs found while looting, used before buying
        self.loan_owed = 0           # cents, starter loan
        self.loan_last_day = -10_000
        self.deferred_upkeep = 0     # cents of maintenance you couldn't afford yet
        self.safety = {"charity_days": 0, "debris_ls": 0.0, "loans": 0}
        self.hauls: list[dict] = []   # smuggling trips: kind, cost, profit, margin
        self.recent_net: list[float] = []         # daily net result (income - spending), LS
        self.act_hist: dict[str, list] = {}       # activity -> daily net results
        self.adapt_until = -1
        self.adapt_act = None
        self.adaptations = 0
        self.depletion: dict[tuple, float] = {}   # (region, activity) -> yield multiplier (doc: region depletion)
        # long-run economy (doc: Long-run economy, 600+ days)
        self.lr = self.t.get("long_run", {})
        self.bank = 0                 # cents; players only, from a 10k deposit
        self.notoriety = 0.0
        self.shock_offset = int(self.rng.integers(0, 50))
        self.shock_log = []
        for k in ("drag", "notoriety", "shocks", "send_home"):
            self.spend[k] = 0

    # ---------------------------------------------------------------- helpers
    def kit_price(self, tier: int) -> float:
        tiers = self.t["gear_curve"]["tiers"]
        infl = self.c.inflation() if hasattr(self, "c") else 1.0
        return tiers[tier - 1]["price"] * self.t["gear_curve"]["kit_multiplier"] * infl

    def tenure(self) -> float:
        """Cost-of-living multiplier for time spent in the zone (never applied to trader prices)."""
        lr = self.t.get("long_run", {})
        years = self.c.day / lr.get("days_per_year", 200)
        return min(lr.get("tenure_cap", 1.0), 1 + lr.get("tenure_per_year", 0.0) * years)

    def _deplete(self, act: str) -> float:
        """Current yield multiplier for this activity in this region, then deplete it (doc: region depletion)."""
        key = (self.region_tier, act)
        m = self.depletion.get(key, 1.0)
        self.depletion[key] = max(0.3, m * (1 - self.sa.get("depletion_per_outing", 0.0)))
        return m

    def _recover_depletion(self):
        tau = self.sa.get("depletion_tau_days")
        if not tau:
            return
        k = math.exp(-1.0 / tau)
        for key, m in self.depletion.items():
            self.depletion[key] = 1 - (1 - m) * k

    def yield_eff(self) -> float:
        """Better gear mostly lets you survive harder fights; it raises what you carry home less."""
        return self.eff() ** self.sa.get("yield_eff_exponent", 1.0)

    def tenure_eff(self) -> float:
        """Option C: tenure's extra cost scales with how visible you are (Notoriety). A broke veteran
        in plain gear barely feels it; a famous one feels all of it."""
        full = self.lr.get("tenure_visibility_full_at")
        if not full:
            return self.tenure()
        pressure = min(1.0, self.notoriety / full)
        return 1 + (self.tenure() - 1) * pressure

    def notoriety_band(self) -> int:
        bands = self.lr.get("notoriety", {}).get("bands", [101, 101, 101])
        return sum(self.notoriety >= b for b in bands)

    def daily_cost(self, region_tier: int) -> float:
        return self.t["contracts"]["daily_cost_by_tier"][str(region_tier)] * self.c.inflation()

    def eff(self) -> float:
        e = self.t["gear_curve"]["tiers"][self.tier - 1]["eff"]
        if self.companion:
            e *= self.sa.get("endgame", {}).get("companion_eff_bonus", 1.0)
        # unmaintained gear performs worse until the deferred upkeep is paid
        return e * (self.sa.get("deferred_upkeep_eff_penalty", 1.0) if self.deferred_upkeep > 0 else 1.0)

    def region(self) -> str:
        path = self.t.get("geography", {}).get("player_path", {"1": "Outer", "2": "Middle", "3": "Deep"})
        return path[str(self.region_tier)]

    def _sa(self, key, default):
        """Per-region sim-agent setting (list indexed by region tier) with a fallback."""
        v = self.sa.get(key)
        return v[self.region_tier - 1] if isinstance(v, list) else (default if v is None else v)

    def hub(self) -> str:
        return HUBS[self.region()]

    def networth(self) -> float:
        return ls(self.wallet[0] + self.bank - self.loan_owed - self.deferred_upkeep) + 0.5 * self.kit_price(self.tier)

    def _pay_ls(self, amount_ls: float, bucket: str) -> int:
        """Pay what the wallet allows (never below 0). Returns the unpaid cents."""
        c = cents(amount_ls)
        paid = max(0, min(c, self.wallet[0]))
        self.wallet[0] -= paid
        self.spend[bucket] += paid
        return c - paid

    def _buy(self, item: str, qty: int, bucket: str) -> int:
        before = self.wallet[0]
        got = 0
        for tid in self.c.hubs[self.hub()].traders:
            if got >= qty:
                break
            got += self.c.buy_from(tid, item, qty - got, self.wallet)
        self.spend[bucket] += before - self.wallet[0]
        return got

    def _sell(self, item: str, qty: int, source: str, cond=100, maxcond=100, qmult=1.0) -> int:
        """Sell to the best buyer in the current hub; if none, travel to the nearest one."""
        c = self.c
        best = None
        for region in [self.region()] + [r for r in HUBS if r != self.region()]:
            for tid in c.hubs[HUBS[region]].traders:
                b = c.bid(tid, item, cond, maxcond)
                if b is not None and (best is None or b > best[1]):
                    best = (tid, b, region)
            if best:
                break
        if not best:
            return 0
        tid = best[0]
        before = self.wallet[0]
        sold = c.sell_to(tid, item, qty, self.wallet, cond, maxcond)
        gained = self.wallet[0] - before
        if qmult != 1.0 and sold:
            extra = int(gained * (qmult - 1.0))
            tr = c.traders[tid]
            extra = min(extra, tr.cash) if extra > 0 else extra
            tr.cash -= extra
            self.wallet[0] += extra
            gained += extra
        self.income[source] += gained
        return sold

    # ---------------------------------------------------------------- a game day
    def play_day(self, day: int):
        tier = self.t["regions"][self.region()]["tier"]
        surv = self.t["survival"]
        inc0, sp0 = sum(self.income.values()), self._operating_spend()
        self._safety_net(day)
        distribution.player_loan(self, day)
        # survival baseline: food + water bought at the hub, bunk rent as a fee.
        # Destitute players eat at the charity kitchen and sleep rough instead (doc safety net).
        if ls(self.wallet[0]) < self.sa.get("charity_below_ls", 0):
            self.safety["charity_days"] += 1
        else:
            # floor: basic food, water and a bunk in Outer always cost 1x; above that, tenure applies
            floor = self.region_tier == 1 and self.lr.get("tenure_outer_floor", False)
            life = 1.0 if floor else self.tenure_eff()
            cold = self.w.cold_factor(day) * life
            self._buy("bread", int(round(3 * cold)), "survival")
            self._buy("canned", int(round(1 * cold)), "survival")
            self._buy("water", int(round(3 * cold)), "survival")
            self._pay_ls(surv["bunk_per_day"] * self.c.inflation() * life, "survival")

        # contract limit (stands in for the doc's slots + cooldowns): no token, no contract
        self.contract_tokens = min(2.0, self.contract_tokens + self.t["contracts"].get("max_per_day", 1.0))
        if self.busy_days > 0:
            # still on a multi-day contract: no new activity today, costs keep running
            self.busy_days -= 1
            act = "contract"
        else:
            weights = dict(STRATEGIES[self.strategy])
            if self.strategy == "smuggler" and                     ls(self.wallet[0]) < self.sa.get("smuggle_min_capital", 0) * self.c.inflation():
                weights = dict(STRATEGIES["mixed"])   # earn trading capital first
            if day < self.adapt_until and self.adapt_act:
                weights = {self.adapt_act: 1.0}
            if self.w.storm_today:
                weights["rare"] = 0.5
            if self.contract_tokens < 1.0:
                weights.pop("contract", None)
            if not weights:
                weights = {"loot": 1.0}
            acts, p = zip(*weights.items())
            act = self.rng.choice(acts, p=np.array(p) / sum(p))
            if act == "contract":
                self.contract_tokens -= 1.0
            getattr(self, f"_do_{act}")(tier)

        # running costs: upkeep per heavy outing (tiered when configured) and consumables
        gc = self.t["gear_curve"]
        kit = self.kit_price(self.tier)
        rate = gc["upkeep_by_tier"][self.tier - 1] if "upkeep_by_tier" in gc else gc["upkeep_per_heavy_outing"]
        # repairs are a service: tenure raises them (worn body, harder fights)
        repair_tenure = min(self.tenure_eff(), self.lr.get("tenure_repair_cap", 99))
        self.deferred_upkeep += self._pay_ls(kit * rate * INTENSITY[act] * repair_tenure, "upkeep")
        # tenure raises consumption, not prices: more enemies -> more ammo, more injuries -> more meds
        ammo_need = int(round(INTENSITY[act] * 2 * tier * self.tenure_eff()))
        from_stock = min(self.ammo_stock, ammo_need)
        self.ammo_stock -= from_stock
        to_buy = ammo_need - from_stock
        eg = self.sa.get("endgame", {})
        if self.tier >= eg.get("ap_ammo_share_from_tier", 99):
            # top-tier gear runs on AP ammo for part of the load (doc: upkeep scales with gear)
            ap = int(round(to_buy * eg.get("ap_ammo_share", 0.0)))
            self._buy("ammo545_ap", ap, "consumables")
            to_buy -= ap
        self._buy("ammo545_pack", to_buy, "consumables")
        self._buy("bandage", int(round(2 * self.tenure_eff())), "consumables")
        med_p = 0.3 * tier * self.tenure_eff()
        self._buy("medkit", int(med_p) + (1 if self.rng.random() < med_p - int(med_p) else 0), "consumables")

        # upgrade gear when the wallet covers the next kit with a margin
        mult = self.sa.get("upgrade_wallet_mult", 2.0)
        cc = self.sa.get("cost_cutting") or {}
        hold = cc.get("upgrade_hold_days", 0)
        steady = not cc or (day - getattr(self, "last_step_down", -10_000) >= hold and
                            (len(self.recent_net) < cc.get("window_days", 14) or
                             sum(self.recent_net[-cc.get("window_days", 14):]) >= 0))
        if self.tier < 5 and steady and ls(self.wallet[0]) > mult * self.kit_price(self.tier + 1):
            self._pay_ls(self.kit_price(self.tier + 1) - 0.5 * self.kit_price(self.tier), "gear")
            self.tier += 1

        # cost-cutting (a real player in a bust): losing money for a while and the wallet covers
        # only a few days of running costs -> sell down one tier while there is still cash
        cc = self.sa.get("cost_cutting")
        if cc and self.tier > 1 and self.busy_days == 0 and day - getattr(self, "last_step_down", -10_000) >= cc["cooldown_days"]:
            win = cc["window_days"]
            if len(self.recent_net) >= win and sum(self.recent_net[-win:]) < 0:
                burn = ls(self._operating_spend() - getattr(self, "_op_mark", (0, 0))[1]) / max(1, day - getattr(self, "_op_mark", (0, 0))[0])                     if hasattr(self, "_op_mark") else 0.0
                if burn > 0 and ls(self.wallet[0]) < cc["runway_days"] * burn:
                    self._step_down(day)
                    self.cost_cuts = getattr(self, "cost_cuts", 0) + 1
        if day % 14 == 0:
            self._op_mark = (day, self._operating_spend())

        # step down: when repairs pile up, sell the kit down a tier (also lowers Notoriety)
        share = self.sa.get("downgrade_when_deferred_over_kit_share")
        cool = (cc or {}).get("cooldown_days", 0) // 2
        if share and self.tier > 1 and ls(self.deferred_upkeep) > share * self.kit_price(self.tier) and                 day - getattr(self, "last_step_down", -10_000) >= cool:
            self._step_down(day)
            self.forced_step_downs = getattr(self, "forced_step_downs", 0) + 1

        # move deeper when gear is good enough for the danger and a few days of that region's
        # cost of living are covered; retreat when you can't cover one day where you are
        daily = {k: v * self.c.inflation() for k, v in self.t["contracts"]["daily_cost_by_tier"].items()}
        min_gear = self.sa.get("min_gear_tier_by_region", [1, 2, 3])
        buffer_days = self.sa.get("move_deeper_buffer_days", 3)
        nxt = self.region_tier + 1
        if self.busy_days == 0:
            if nxt <= 3 and self.tier >= min_gear[nxt - 1] and \
                    ls(self.wallet[0]) >= buffer_days * daily[str(nxt)]:
                self.region_tier = nxt
            elif self.region_tier > 1 and ls(self.wallet[0]) < daily[str(self.region_tier)]:
                self.region_tier -= 1

        self._recover_depletion()
        self._endgame(day)
        self._long_run(day)
        self._adapt(day, act, inc0, sp0)

        if ls(self.wallet[0]) < self.sa.get("charity_below_ls", 0.01):
            self.broke_days += 1
        self.history.append({"day": day, "networth": self.networth(), "wallet": ls(self.wallet[0]),
                             "tier": self.tier, "region": self.region_tier,
                             "bank": ls(self.bank), "liquid": ls(self.wallet[0] + self.bank),
                             "notoriety": self.notoriety,
                             "income_cum": ls(sum(self.income.values())),
                             "spend_cum": ls(sum(self.spend.values()))})

    def _step_down(self, day: int):
        """Sell the kit down one tier: half the price difference comes back, repairs are settled from it."""
        refund = 0.5 * self.kit_price(self.tier) - 0.5 * self.kit_price(self.tier - 1)
        self.tier -= 1
        self.wallet[0] += cents(max(0.0, refund))
        settle = min(self.deferred_upkeep, self.wallet[0])
        self.wallet[0] -= settle
        self.deferred_upkeep -= settle
        self.spend["upkeep"] += settle
        self.last_step_down = day

    def _endgame(self, day: int):
        """Doc v1 endgame sinks, used only by a Deep player with a buffer in hand."""
        eg = self.sa.get("endgame")
        if not eg:
            return
        if self.region_tier < 3 or self.strategy == "hoarder":
            # back out of Deep (or a hoarder): no companion, no voluntary sinks
            self.companion = False
            return
        buffer = self._buffer()
        # companion: hired once affordable, paid daily, leaves when you can't pay
        if not self.companion and ls(self.wallet[0]) > eg["companion_from_wallet"]:
            self.companion = True
        if self.companion:
            if self._pay_ls(eg["companion_wage_per_day"], "wages") > 0:
                self.companion = False
            else:
                self.c.log_flow(cents(eg["companion_wage_per_day"]), "wages", "out")
        # patrol sponsorship, weekly per route leg (faction budget input)
        if day % 7 == 0 and ls(self.wallet[0]) > buffer:
            cost = eg["patrol_legs"] * eg["patrol_cost_per_leg_week"]
            unpaid = self._pay_ls(cost, "investment")
            self.c.log_flow(cents(cost) - unpaid, "faction_investment", "out")
        # faction investment (outposts): a share of the surplus above the buffer, in chunks
        surplus = ls(self.wallet[0]) - buffer
        lo, hi = eg["invest_chunk"]
        if surplus > lo and self.rng.random() < eg["invest_share_of_surplus_per_day"] * surplus / lo:
            chunk = min(hi, max(lo, surplus * 0.5))
            self._pay_ls(chunk, "investment")
            self.c.log_flow(cents(chunk), "faction_investment", "out")

    VOLUNTARY = ("gear", "investment", "send_home")

    def _operating_spend(self) -> int:
        return sum(v for k, v in self.spend.items() if k not in self.VOLUNTARY)

    def _adapt(self, day, act, inc0, sp0):
        """Real players change course: after a losing stretch, switch to the best activity; if even
        that loses, move to a cheaper region."""
        # operating result only: gear, investments and money sent home are choices, not losses
        net = ls((sum(self.income.values()) - inc0) - (self._operating_spend() - sp0))
        self.recent_net.append(net)
        self.act_hist.setdefault(str(act), []).append(net)
        win = self.sa.get("adapt_window_days", 0)
        if not win or len(self.recent_net) < win or day < self.adapt_until or self.busy_days > 0:
            return
        if sum(self.recent_net[-win:]) >= 0:
            return
        options = ["loot", "hunt", "contract"] + (["smuggle"] if "smuggle" in STRATEGIES[self.strategy] else [])
        means = {a: (float(np.mean(self.act_hist[a][-20:])) if len(self.act_hist.get(a, [])) >= 3 else 0.0)
                 for a in options}
        self.adapt_act = max(means, key=means.get)
        if means[self.adapt_act] < 0 and self.region_tier > 1:
            self.region_tier -= 1
            self.companion = False
        self.adapt_until = day + win
        self.adaptations += 1

    def _buffer(self) -> float:
        eg = self.sa.get("endgame", {})
        return eg.get("buffer_kit_refreshes", 1.0) * self.kit_price(self.tier) + \
            eg.get("buffer_days", 5) * self.daily_cost(self.region_tier)

    def _out(self, amount_ls: float, bucket: str, reason: str):
        """Money that leaves the zone (drag, levies, shocks, remittances)."""
        unpaid = self._pay_ls(amount_ls, bucket)
        self.c.log_flow(cents(amount_ls) - unpaid, reason, "out")

    def _long_run(self, day: int):
        lr = self.lr
        if not lr:
            return
        dpy = lr.get("days_per_year", 200)
        infl = self.c.inflation()
        # --- Notoriety: target from visible gear and wealth; rises fast, fades slowly
        nt = lr.get("notoriety", {})
        if nt:
            visible = ls(self.wallet[0]) + lr.get("bank_visibility", 1.0) * ls(self.bank)
            target = min(100.0, self.kit_price(self.tier) / infl / nt["kit_value_per_point"]
                         + visible / infl / nt["wealth_per_point"])
            if target > self.notoriety:
                self.notoriety = min(target, self.notoriety + nt["rise_per_day"])
            else:
                self.notoriety = max(target, self.notoriety - nt["fade_per_week"] / 7)
            if day % 7 == 0:
                band = self.notoriety_band()
                cost = nt["weekly_cost_by_band"][band] * infl
                # levies grow with what you visibly hold (lever 1: Notoriety tracks wealth)
                cost += nt.get("weekly_wealth_share_by_band", [0, 0, 0, 0])[band] * max(0.0, visible)
                if cost:
                    self._out(cost, "notoriety", "notoriety_levy")
                if self.notoriety_band() == 3:
                    # legend: ambushes on known routes damage gear (repair bill)
                    dmg = nt.get("legend_ambush_gear_damage_per_week", 0) * self.kit_price(self.tier)
                    self.deferred_upkeep += cents(dmg)
                    self.spend["notoriety"] += 0  # repair is paid via deferred upkeep
        # --- wealth drag on money outside the bank
        tiers = lr.get("wealth_drag_tiers")
        if tiers is None and "wealth_drag_above" in lr:
            tiers = [[lr["wealth_drag_above"], lr.get("wealth_drag_per_week", 0)]]
        # visible wealth: the wallet plus the share of bank savings others can see
        wal = ls(self.wallet[0]) + ls(self.bank) * lr.get("bank_visibility", 0.0) * lr.get("drag_counts_bank", 0)
        drag_week = 0.0
        for i, (thr, rate) in enumerate(tiers or []):
            hi = tiers[i + 1][0] * infl if i + 1 < len(tiers) else float("inf")
            part = min(wal, hi) - thr * infl
            if part > 0:
                drag_week += part * rate
        if drag_week > 0:
            self._out(drag_week / 7, "drag", "wealth_drag")
        cap = lr.get("dls_account_cap")
        if cap and day % 7 == 0:
            cash = ls(self.wallet[0]) - cap * infl
            if cash > 0 and self.rng.random() < 0.3:
                # physical cash beyond what the network holds: robbed now and then (~3%/week on average)
                self._out(cash * lr.get("cash_robbery_per_week", 0) / 0.3, "shocks", "cash_robbery")
        # --- send money home (weekly share of surplus) and bank deposits: Deep endgame only
        if self.region_tier == 3 and self.sa.get("endgame"):
            surplus = ls(self.wallet[0]) - self._buffer()
            if day % 7 == 0 and surplus > 0 and self.strategy != "hoarder":
                self._out(surplus * lr.get("send_home_share_of_surplus_per_week", 0), "send_home", "send_home")
            surplus = ls(self.wallet[0]) - self._buffer()
            min_dep = lr.get("bank_min_deposit", 1e18) * infl
            room = cents(lr.get("bank_max_per_bank", 1e18) * infl) - self.bank
            if room > 0 and ((self.bank == 0 and surplus >= min_dep) or
                             (self.bank > 0 and surplus > lr["bank_topup_min"])):
                dep = min(cents(surplus), room)
                self.wallet[0] -= dep
                self.bank += dep
        # withdraw when short
        if self.bank > 0 and ls(self.wallet[0]) < 2 * self.daily_cost(self.region_tier):
            w = min(self.bank, cents(5 * self.daily_cost(self.region_tier)))
            self.bank -= w
            self.wallet[0] += w
        # interest (below inflation; a small faucet into the zone)
        if self.bank > 0:
            interest = int(self.bank * lr.get("bank_interest_per_year", 0) / dpy)
            self.bank += interest
            self.c.log_flow(interest, "bank_interest", "in")
        # --- shocks: about one per season, telegraphed; a prepared player may avoid some
        sh = lr.get("shocks")
        if sh and day > 0 and (day - self.shock_offset) % 50 == 0:
            names = list(sh["types"])
            w = np.array([sh["types"][n]["weight"] for n in names], dtype=float)
            kind = str(self.rng.choice(names, p=w / w.sum()))
            spec = sh["types"][kind]
            lost = 0.0
            if kind == "emission" and self.rng.random() > spec["defend"]:
                lost = spec["gear_repair_share"] * self.kit_price(self.tier)
                self.deferred_upkeep += cents(lost)
            elif kind == "cache_raid" and self.rng.random() > spec["defend"]:
                lost = spec["wallet_loss"] * ls(self.wallet[0])
                self._out(lost, "shocks", "shock_raid")
            elif kind == "bank_failure" and self.bank > 0:
                cut = int(self.bank * spec["bank_haircut"])
                self.bank -= cut
                self.spend["shocks"] += cut
                self.c.log_flow(cut, "shock_bank", "out")
                lost = ls(cut)
            elif kind == "rare_glut":
                self.c.post_signal(Signal(None, "rare", spec["signal"], day + spec["days"], "Shock.Glut"))
            elif kind == "severe_winter":
                # cold spell: everyone needs more food, water and meds; prices react through demand
                self.w.cold_until = day + spec["days"]
                self.w.cold_mult = spec["consumption"]
            self.shock_log.append((day, kind, round(lost)))

    def _safety_net(self, day: int):
        """Doc safety net: pay back debts first, then starter loan and debris scavenging when destitute."""
        # catch up on deferred maintenance, keeping a small food buffer
        if self.deferred_upkeep > 0:
            pay = max(0, min(self.deferred_upkeep, self.wallet[0] - cents(self.sa["food_buffer"])))
            self.wallet[0] -= pay
            self.deferred_upkeep -= pay
            self.spend["upkeep"] += pay
        # repay the starter loan when comfortable
        if self.loan_owed > 0 and ls(self.wallet[0]) > self.sa.get("starter_loan_repay_above", 150):
            self.wallet[0] -= self.loan_owed
            self.loan_owed = 0
        # starter loan (doc: net worth under 30 LS counting everything, every 14 days, never while unpaid)
        sl = self.t["starter_loan"]
        if self.loan_owed == 0 and self.networth() < sl["networth_limit"] and \
                day - self.loan_last_day >= sl["cooldown_days"]:
            self.wallet[0] += cents(sl["amount"])
            self.loan_owed = cents(sl["amount"] * 1.1)
            self.loan_last_day = day
            self.safety["loans"] += 1
            self.c.log_flow(cents(sl["amount"]), "starter_loan", "in")
        # scavenging debris for scrap when nearly broke (always available, low yield)
        if ls(self.wallet[0]) < self.sa.get("charity_below_ls", 0) * 4:
            lo, hi = self.sa.get("debris_scrap_per_day", [0, 0])
            n = int(self.rng.integers(lo, hi + 1)) if hi > 0 else 0
            if n:
                before = self.wallet[0]
                self._sell("scrap", n, "loot", cond=self.rng.uniform(30, 80))
                self.safety["debris_ls"] += ls(self.wallet[0] - before)

    # ---------------------------------------------------------------- smuggling
    def _do_smuggle(self, tier):
        """Pick the best expected trip: base -> buy hub -> sell hub -> base.
        Routes: cash haul, barter run, shortage order or contraband (main road or back roads)."""
        base_r = self.region()
        # risk management: never stake more than a share of the wallet on one trip
        budget = min(max(0.0, ls(self.wallet[0]) - 2 * self.daily_cost(self.region_tier)),
                     self.sa.get("smuggle_max_stake_share", 1.0) * ls(self.wallet[0]))
        if budget < self.sa["smuggle_min_budget"]:
            return self._do_loot(tier)
        cap_kg = 30.0
        best = None
        best_by_kind: dict[str, tuple] = {}
        for src_r in HUBS:
            for dst_r, dst_h in HUBS.items():
                if dst_r == src_r:
                    continue
                days = (travel_days(base_r, src_r) + travel_days(src_r, dst_r) + travel_days(dst_r, base_r)) / 2
                # living costs and repairs are already paid every day (also while travelling):
                # a trip only adds road costs (fees, extra supplies)
                travel = 2 * days * self.sa.get("road_cost_per_day", 15) * self.c.inflation()
                risk = self.t["regions"][dst_r]["loss_chance"] * 0.5
                for plan in self._plans(src_r, dst_r, dst_h, cap_kg, budget):
                    t = travel * plan.get("travel_mult", 1.0)
                    ev = plan["value"] * (1 - risk) * (1 - plan.get("search", 0.0)) - plan["cost"] - t \
                        - plan.get("search", 0.0) * plan.get("fine", 0.0)
                    k = plan["kind"]
                    if k not in best_by_kind or ev > best_by_kind[k][0]:
                        best_by_kind[k] = (ev, plan, dst_r, days * plan.get("travel_mult", 1.0), t, risk)
        # smugglers differ in risk appetite: pick a route type in proportion to its expected profit
        good = {k: v for k, v in best_by_kind.items() if v[0] > 0}
        if not good:
            return self._do_loot(tier)
        kinds = list(good)
        # weight by return on capital (EV / cost), not absolute EV: expensive cargo shouldn't win by size alone
        wts = np.array([good[k][0] / max(1.0, good[k][1]["cost"] + good[k][4]) for k in kinds], dtype=float)
        # smugglers differ: below 1, a route that pays a bit less still gets its share of runners
        wts = wts ** self.sa.get("smuggle_roi_exponent", 1.0)
        best = good[kinds[int(self.rng.choice(len(kinds), p=wts / wts.sum()))]]
        ev, plan, dst_r, days, travel, risk = best
        self.busy_days = max(0, int(math.ceil(2 * days)) - 1)
        self._pay_ls(travel, "consumables")
        profit = self._execute(plan, dst_r, risk) - travel
        cost = plan["cost"] + travel
        self.hauls.append({"kind": plan["kind"], "cost": cost, "profit": profit,
                           "margin": profit / cost if cost > 0 else 0.0})

    def _plans(self, src_r, dst_r, dst_h, cap_kg, budget):
        w, c = self.w, self.c
        src_h = HUBS[src_r]
        plans = []
        cb = self.t.get("living", {}).get("contraband", {})
        for item, spec in c.items.items():
            sellers = [tid for tid in c.hubs[src_h].traders
                       if c.ask(tid, item) is not None and c.traders[tid].inventory.get(item, 0) > 0]
            if not sellers:
                continue
            s_tid = min(sellers, key=lambda x: c.ask(x, item))
            ask = c.ask(s_tid, item)
            units = int(min(cap_kg / spec["kg"], c.traders[s_tid].inventory.get(item, 0), budget / max(ask, 0.01)))
            if units <= 0:
                continue
            cost = ask * units * 1.03   # per-unit pricing pushes the ask up as you buy
            # 1) cash haul to a buyer
            buyers = [tid for tid in c.hubs[dst_h].traders if c.bid(tid, item) is not None]
            if buyers:
                b_tid = max(buyers, key=lambda x: c.bid(x, item))
                value = c.bid(b_tid, item) * units * 0.95
                value = min(value, ls(c.traders[b_tid].cash))
                plan = {"kind": "cash", "item": item, "units": units, "src": s_tid, "dst": b_tid,
                        "cost": cost, "value": value}
                rule = cb.get("items", {}).get(item)
                if rule and dst_r in rule["banned_in"]:
                    for road, rd in cb.get("roads", {"main": {"search": 0.1, "travel_mult": 1.0}}).items():
                        plans.append(dict(plan, kind="contraband", road=road, search=rd["search"],
                                          travel_mult=rd["travel_mult"], fine=cb.get("fine_share", 0) * cost))
                else:
                    plans.append(plan)
            # 2) barter run: a trader who wants this category pays in goods (ammo from its stock)
            g_tid = f"{dst_h}:general"
            bv = c.barter_value(g_tid, item)
            if bv is not None and c.traders[g_tid].want.get(spec["cat"], 0) > 1.0:
                plans.append({"kind": "barter", "item": item, "units": units, "src": s_tid, "dst": g_tid,
                              "cost": cost, "value": bv * units * 0.9})
        # 3) shortage orders posted by traders in the destination region
        for od in w.orders:
            if od["filled"] or od["region"] != dst_r:
                continue
            sellers = [tid for tid in c.hubs[src_h].traders
                       if c.ask(tid, od["item"]) is not None and c.traders[tid].inventory.get(od["item"], 0) >= od["qty"]]
            if not sellers:
                continue
            s_tid = min(sellers, key=lambda x: c.ask(x, od["item"]))
            cost = c.ask(s_tid, od["item"]) * od["qty"] * 1.03
            if cost > budget or c.items[od["item"]]["kg"] * od["qty"] > cap_kg:
                continue
            plans.append({"kind": "order", "item": od["item"], "units": od["qty"], "src": s_tid, "order": od,
                          "cost": cost, "value": od["price"] * od["qty"]})
        return plans

    def _execute(self, plan, dst_r, risk) -> float:
        """Run the trip. Returns gross result in LS (value received minus what was paid)."""
        c = self.c
        before = self.wallet[0]
        got = c.buy_from(plan["src"], plan["item"], plan["units"], self.wallet)
        paid = ls(before - self.wallet[0])
        if got == 0:
            return 0.0
        if self.rng.random() < risk:                       # ambushed on the road: cargo lost
            return -paid
        if plan["kind"] == "contraband" and self.rng.random() < plan.get("search", 0):
            fine = plan.get("fine", 0.0)                   # checkpoint search: confiscation + fine
            self._out(fine, "shocks", "contraband_fine")
            return -paid - fine
        if plan["kind"] == "order":
            od = plan["order"]
            dest = c.traders[od["tid"]]
            pay = min(cents(od["price"] * got), dest.cash)
            dest.cash -= pay
            self.wallet[0] += pay
            dest.inventory[od["item"]] = dest.inventory.get(od["item"], 0) + got
            c.record_cost(od["tid"], od["item"], od["price"], got)
            od["filled"] = True
            self.income["smuggle"] += pay
            return ls(pay) - paid
        if plan["kind"] == "barter":
            # paid in goods: the trader hands over ammo from its own stock (no money is created)
            dest = c.traders[plan["dst"]]
            credit = c.barter_value(plan["dst"], plan["item"]) * got * 0.9
            ammo_ask = c.mid(plan["dst"], "ammo545_pack")   # paid in goods at mid: barter skips the spread
            packs = int(min(dest.inventory.get("ammo545_pack", 0), credit / ammo_ask))
            dest.inventory["ammo545_pack"] = dest.inventory.get("ammo545_pack", 0) - packs
            dest.inventory[plan["item"]] = dest.inventory.get(plan["item"], 0) + got
            if got:
                c.record_cost(plan["dst"], plan["item"], packs * ammo_ask / got, got)
            self.ammo_stock += packs
            value = packs * ammo_ask
            self.income["smuggle"] += cents(value)
            return value - paid
        before = self.wallet[0]
        c.sell_to(plan["dst"], plan["item"], got, self.wallet)
        gained = self.wallet[0] - before
        self.income["smuggle"] += gained
        return ls(gained) - paid

    # ---------------------------------------------------------------- activities
    def _do_loot(self, tier):
        kills = self.rng.poisson(self._sa("loot_kills_by_region", 1.5 + tier) * self.yield_eff() * self._deplete("loot")
                                 * self.sa.get("yield_scale", 1.0))
        t3_share = self._sa("loot_t3_rifle_share_by_region", 1.0 if tier >= 3 else 0.0)
        for _ in range(kills):
            rifle = "rifle_t3" if self.rng.random() < t3_share else "rifle_t1"
            if self.rng.random() < 0.5:
                self._sell(rifle, 1, "loot", cond=self.rng.uniform(20, 60), maxcond=90)
            if self.rng.random() < 0.4:
                self._sell("parts", 1, "loot")
            if self.rng.random() < 0.5:
                # ammo found: goes into stock and replaces a purchase; counted as loot income at base
                self.ammo_stock += 1
                self.income["loot"] += cents(self.c.items["ammo545_pack"]["base"])

    def _do_contract(self, tier):
        ct = self.t["contracts"]
        typ = self.rng.choice(list(ct["types"]))
        spec = ct["types"][typ]
        daily = ct["daily_cost_by_tier"][str(tier)]
        days = self.rng.uniform(*spec["days"])
        consumables = ct["consumables_per_tier"] * tier
        margin = self.rng.uniform(*spec["margin"])
        daily *= self.c.inflation()
        pay = (days * daily + consumables) * margin
        # famous players get exclusive high-pay jobs (doc: Notoriety bands)
        pay *= self.lr.get("notoriety", {}).get("contract_bonus_by_band", [1, 1, 1, 1])[self.notoriety_band()]
        # danger premium by region ("good money only exists where the danger is")
        pay *= ct.get("region_risk_premium", [1.0, 1.0, 1.0])[tier - 1]
        # labour market: fewer stalkers around -> better pay (phase 2)
        pay *= distribution.contract_mult(self.w, self.region())
        # the contract takes its days: the player is busy for the rest of them
        self.busy_days = max(0, int(math.ceil(days)) - 1)
        if self.rng.random() < spec["fail"] / self.eff():
            self._pay_ls(consumables * spec["loss_frac"], "consumables")
            return
        self.wallet[0] += cents(pay)
        self.income["contract"] += cents(pay)
        self.c.log_flow(cents(pay), "contract", "in")

    def _do_hunt(self, tier):
        n = self.rng.poisson(self._sa("hunt_parts_by_region", 1 + tier) * self.yield_eff() * self._deplete("hunt")
                           * self.sa.get("yield_scale", 1.0))
        q = self.rng.choice([0.4, 1.0, 1.8], p=[0.3, 0.5, 0.2])
        # deeper creatures are worth more (doc: hunting 30 -> 250 LS per outing, Outer -> Deep)
        q *= self._sa("hunt_value_mult_by_region", 1.0)
        self._sell("creature_part", n, "hunt", qmult=q)

    def _do_rare(self, tier):
        if self.rng.random() < 0.35 * tier:
            item = "rare_rare" if (tier == 3 and self.rng.random() < 0.3) else "rare_common"
            self._sell(item, 1, "rare", cond=100 * self.rng.uniform(0.7, 1.0))


# ====================================================================== exploit probes

def probe_round_trip(world: World):
    """Buy 1 at ask, sell it straight back at bid, same trader. Must always lose."""
    c = world.core
    worst = -1e9
    for tid, tr in c.traders.items():
        for item in c.items:
            cat = c.items[item]["cat"]
            if cat not in tr.sells or cat not in tr.buys:
                continue
            inv = tr.inventory.get(item, 0)
            if inv <= 0:
                continue
            for barg in (0.0, 1.0):
                a = c.ask(tid, item, barg)
                b = c.bid(tid, item, bargaining=barg, inv_override=inv - 1)
                worst = max(worst, (b - a) / a)
    return worst


def probe_same_hub(world: World, bargaining=1.0):
    """Buy at one counter, sell at another in the same hub."""
    c = world.core
    best = -1e9
    for hub in c.hubs.values():
        for item in c.items:
            for sid in hub.traders:
                if c.traders[sid].inventory.get(item, 0) <= 0:
                    continue
                a = c.ask(sid, item, bargaining)
                if a is None:
                    continue
                for bid_t in hub.traders:
                    if bid_t == sid:
                        continue
                    b = c.bid(bid_t, item, bargaining=bargaining)
                    if b is not None:
                        best = max(best, (b - a) / a)
    return best


def probe_barter(world: World, capped=True, force_want=None):
    """Buy at ask with cash, barter it back to the same trader.
    force_want: test the doc's full want range (up to 1.6) on every category."""
    c = world.core
    best = -1e9
    for tid, tr in c.traders.items():
        saved = tr.want
        if force_want is not None:
            tr.want = {cat: force_want for cat in tr.sells | tr.buys}
        try:
            for item in c.items:
                if tr.inventory.get(item, 0) <= 0:
                    continue
                v = c.barter_value(tid, item, apply_cap=capped)
                for barg in (0.0, 1.0):        # list price and a fully haggled cash buy
                    a = c.ask(tid, item, barg)
                    if a is not None and v is not None:
                        best = max(best, (v - a) / a)
        finally:
            tr.want = saved
    return best


def probe_exchange(band, fee):
    """Max profit of LS->dLS (P2P) -> LS (official) and the reverse loop."""
    r_max = band[1]
    f_min = fee[0]
    return r_max * (1 - f_min) - 1


def probe_cross_hub(world: World, capacity_kg=30.0):
    """Greedy hauler: buy at one hub, sell at another, pay travel + risk. Returns
    best margin and list of all profitable hauls' margins."""
    c, t = world.core, world.t
    margins = []
    for src_r, src_h in HUBS.items():
        for dst_r, dst_h in HUBS.items():
            if src_r == dst_r:
                continue
            days = travel_days(src_r, dst_r)
            tier = max(t["regions"][src_r]["tier"], t["regions"][dst_r]["tier"])
            travel_cost = days * t["contracts"]["daily_cost_by_tier"][str(tier)] * 0.5
            loss = t["regions"][dst_r]["loss_chance"] * 0.5
            for item, spec in c.items.items():
                sellers = [tid for tid in c.hubs[src_h].traders
                           if c.ask(tid, item) is not None and c.traders[tid].inventory.get(item, 0) > 0]
                buyers = [tid for tid in c.hubs[dst_h].traders if c.bid(tid, item) is not None]
                if not sellers or not buyers:
                    continue
                s = min(sellers, key=lambda x: c.ask(x, item))
                b = max(buyers, key=lambda x: c.bid(x, item))
                units = int(min(capacity_kg / spec["kg"], c.traders[s].inventory.get(item, 0)))
                cost = rev = 0.0
                sinv, binv = c.traders[s].inventory.get(item, 0), c.traders[b].inventory.get(item, 0)
                for k in range(units):
                    a = c.ask(s, item, inv_override=sinv - k)
                    bb = c.bid(b, item, inv_override=binv + k, apply_guard=False)
                    low = c.lowest_ask_in_hub(dst_h, item, bargaining=1.0)
                    if low is not None:
                        bb = min(bb, c.guard_cap("same_hub_guard_margin") * low)
                    if bb * (1 - loss) <= a:
                        break
                    cost += a
                    rev += bb * (1 - loss)
                if cost <= 0:
                    continue
                cash_cap = ls(c.traders[b].cash)
                rev = min(rev, cash_cap)
                margins.append((rev - cost - travel_cost) / (cost + travel_cost))
    return margins


def probe_business_share(world: World, weekly_margin_ls: float):
    bs = world.t["business_share"]
    out = []
    for price in bs["price"]:
        monthly = min(bs["share"] * weekly_margin_ls * 30 / 7, bs["monthly_cap_of_price"] * price)
        out.append({"price": price, "monthly": monthly,
                    "payback_game_days": 30 * price / monthly if monthly > 0 else math.inf})
    return out


def probe_bounty(tuning, b0=300.0, daily_cost=0.0, max_wait=14):
    # daily_cost 0: the player does other jobs while the bounty grows, so waiting is free
    """Expected value of waiting w days before taking a bounty (doc rules)."""
    bt = tuning["bounty"]
    rows = []
    for w in range(max_wait + 1):
        growth = 1 + min(bt["kill_cap"], bt["per_kill"] * bt["kills_per_day"] * w)
        value = b0 * bt["daily_decay"] ** w * growth
        stolen_days = max(0, w - bt["hunters_after_days"])
        p_keep = (1 - bt["hunter_steal_chance_per_day"]) ** stolen_days
        rows.append({"wait": w, "ev": value * p_keep - w * daily_cost * 0.2})
    return rows


def probe_bounty_old(b0=300.0, daily_cost=0.0, max_wait=14):
    """Old rule (+15% per kill, no cap, no hunters) for comparison."""
    return [{"wait": w, "ev": b0 * 0.97 ** w * (1 + 0.15 * 0.5 * w) - w * daily_cost * 0.2}
            for w in range(max_wait + 1)]

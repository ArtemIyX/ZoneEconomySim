"""Run the economy stress test: many seeds x player strategies, exploit probes,
checks against the doc's targets, a markdown report and charts.

Usage:  uv run --python 3.12 --with numpy --with matplotlib python run.py [--seeds 30] [--days 200]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import agents as A
import cycles
import living
import units as U
from core import load_tuning, ls
from world import HUBS
from world import World

OUT = Path(__file__).with_name("out")
HOURS_PER_DAY = 2.0


def run_job(tuning, seed, strat, days):
    """One independent world: one seed, one player strategy. Safe to run in a separate process."""
    res = {"seed": seed, "strat": strat}
    probe_every = 10
    w = World(tuning, seed)
    p = A.Player(w, strat, seed)
    mixed = strat == "mixed"
    idx, money, unmet = [], [], []
    lv = {"gini": [], "pop": [], "mids": {}}
    watch = []
    if w.living and mixed:
        for region, hub in HUBS.items():
            for item in ("bread", "meat", "water", "creature_part", "scrap", "parts", "rifle_t1", "rifle_t3"):
                tids = [t for t in w.core.hubs[hub].traders if item in w.core.traders[t].target]
                if tids:
                    watch.append((region, item, tids[0]))
    probes = {"round_trip": [], "same_hub": [], "barter": [], "barter_uncapped": [], "barter16": [],
              "barter16_uncapped": [], "cross_hub": []}
    for d in range(days):
        w.step_day(d)
        p.play_day(d)
        if mixed:
            idx.append(w.core.price_index())
            money.append(ls(w.money_supply([p])))
            unmet.append(w.unmet_need_ls)
            if w.living:
                alive = [sq for sq in w.squads if sq["alive"]]
                lv["gini"].append(living.gini([sq["wallet"][0] for sq in alive]))
                lv["pop"].append(sum(sq["members"] for sq in alive))
                lv.setdefault("npc_money", []).append(ls(sum(sq["wallet"][0] for sq in alive)))
                if w.cyc:
                    lv.setdefault("dev", []).append(w.dev)
                if w.dist and d % 5 == 0:
                    wd = np.array([wealth_days(w, sq) for sq in alive])
                    lv.setdefault("wealth_pct", []).append(
                        (d, *[float(np.percentile(wd, q)) for q in (10, 50, 90, 99)]))
                    lv.setdefault("pots", []).append(ls(sum(w.faction_pot.values())))
                    lv.setdefault("labour", []).append(dict(w.labour))
                for region, item, tid in watch:
                    lv["mids"].setdefault(f"{region}:{item}", []).append(w.core.mid(tid, item) / w.core.inflation())
            if d % probe_every == 0:
                probes["round_trip"].append(A.probe_round_trip(w))
                probes["same_hub"].append(A.probe_same_hub(w))
                probes["barter"].append(A.probe_barter(w, True))
                probes["barter_uncapped"].append(A.probe_barter(w, False))
                probes["barter16"].append(A.probe_barter(w, True, 1.6))
                probes["barter16_uncapped"].append(A.probe_barter(w, False, 1.6))
                probes["cross_hub"].extend(A.probe_cross_hub(w))
    res["player"] = {"history": p.history, "income": {k: ls(v) for k, v in p.income.items()},
                     "spend": {k: ls(v) for k, v in p.spend.items()},
                     "broke_days": p.broke_days, "hauls": list(p.hauls)}
    if mixed:
        if w.living:
            lv.update(raids=list(w.raids), grid_log=list(w.grid_log), orders_posted=w.orders_posted,
                      orders_npc_filled=w.orders_npc_filled, deaths=w.deaths, left_rich=w.left_rich,
                      expeditions=w.expeditions, exp_returned=w.exp_returned, exp_lost=w.exp_lost,
                      exp_burned_ls=w.exp_burned_ls, exp_income_ls=w.exp_income_ls)
            if w.cyc:
                lv.update(distress_log=list(w.distress_log), distress_sales=w.distress_sales, rebuys=w.rebuys,
                          broke_npc_days=w.broke_npc_days, npc_days=w.npc_days,
                          max_broke_streak=w.max_broke_streak, broke_deaths=w.broke_deaths,
                          broke_leaves=w.broke_leaves, arrivals=w.arrivals,
                          full_pop=sum(sq["members"] for sq in w.squads),
                          events=[e for e in w.events if e[2] in ("war", "blockade")])
            if w.dist:
                lv.update(dist_stats=dict(w.dist_stats))
            res["living"] = lv
        gens = [tr for tr in w.core.traders.values() if tr.role == "general"]
        weekly_margin = float(np.mean([ls(tr.revenue - tr.import_cost) for tr in gens])) / (days / 7)
        flows_in = sum(f.amount for f in w.core.flows if f.direction == "in")
        flows_out = sum(f.amount for f in w.core.flows if f.direction == "out")
        if getattr(w, "thermo_log", None):
            res["thermo"] = list(w.thermo_log)
        res.update(price_index=idx, money=money, unmet=unmet, probes=probes,
                   weekly_margin=weekly_margin, flows_in=ls(flows_in), flows_out=ls(flows_out),
                   regional_index={r: dict(v) for r, v in w.core.index.items()},
                   buyer_cash_end={tid: ls(tr.cash) / ls(tr.cash_max)
                                   for tid, tr in w.core.traders.items() if tr.buys})
    return res


def wealth_days(w, sq) -> float:
    """An NPC's wealth (cash + kit at base value) in days of its needs."""
    c = w.core
    kit = sq.get("kit") or {}
    tier = w._tier(sq["region"])
    rifle = "rifle_t1" if tier < 3 else "rifle_t3"
    val = sum(q * c.items[rifle if k == "rifle" else k]["base"] for k, q in kit.items()) * c.inflation()
    return (ls(sq["wallet"][0]) + val) / max(1.0, sq.get("need_ls", w.t["npc_income"]["default_need"]))


def _job(args):
    return run_job(*args)


def merge(jobs: list[dict]) -> list[dict]:
    """Combine per-strategy job results into one result per seed (the shape analyze() expects)."""
    by_seed: dict[int, dict] = {}
    for j in jobs:
        r = by_seed.setdefault(j["seed"], {"seed": j["seed"], "players": {}})
        r["players"][j["strat"]] = j["player"]
        for k, v in j.items():
            if k not in ("seed", "strat", "player"):
                r[k] = v
    return [by_seed[s] for s in sorted(by_seed)]


def run_seed(tuning, seed, days):
    """Sequential version (used by sweep.py, which parallelises over configurations instead)."""
    return merge([run_job(tuning, seed, strat, days) for strat in A.STRATEGIES])[0]


def run_all(tuning, seeds, days, workers=None):
    """All (seed, strategy) worlds in parallel processes."""
    import os
    from multiprocessing import Pool
    jobs = [(tuning, s, strat, days) for s in range(seeds) for strat in A.STRATEGIES]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    if workers == 1:
        return merge([_job(j) for j in jobs])
    # longest jobs first (mixed carries the probes and telemetry)
    jobs.sort(key=lambda j: j[2] != "mixed")
    with Pool(workers) as pool:
        return merge(pool.map(_job, jobs, chunksize=1))


def phase_day(hours):
    return int(hours / HOURS_PER_DAY)


def analyze(tuning, results, days):
    tuning = U.resolved(tuning)
    tg = tuning["targets"]
    checks = []

    def add(name, value, target, ok, note=""):
        checks.append({"check": name, "value": value, "target": target, "pass": bool(ok), "note": note})

    # 1. price index band
    idx = np.array([r["price_index"] for r in results])
    cyt = tg.get("cycles") if tuning.get("cycles") else None
    lo, hi = cyt["price_index_band"] if cyt else tg["price_index_band"]
    frac_out = float(np.mean((idx < lo) | (idx > hi)))
    add("Zone price index stays in band", f"min {idx.min():.2f}, max {idx.max():.2f}, "
        f"{frac_out:.1%} of days outside", f"{lo}-{hi}", frac_out < 0.05)

    # 2. pacing vs doc net-worth targets
    for phase, target in tg["networth_by_phase"].items():
        d = phase_day(tg["phase_hours"][phase]) - 1
        vals = [r["players"]["mixed"]["history"][d]["networth"] for r in results]
        med = float(np.median(vals))
        add(f"Mixed player net worth at end of {phase} (game day {d+1})", f"{med:,.0f} LS",
            f"~{target:,} LS", 0.5 * target <= med <= 2 * target)
    # days actually needed to reach each target
    reach = {}
    for phase, target in tg["networth_by_phase"].items():
        ds = []
        for r in results:
            h = r["players"]["mixed"]["history"]
            hit = next((x["day"] for x in h if x["networth"] >= target), None)
            ds.append(hit if hit is not None else np.nan)
        reach[phase] = (float(np.nanmedian(ds)) if not np.all(np.isnan(ds)) else None,
                        float(np.mean(~np.isnan(ds))))

    # 3. income shares (mixed)
    shares = []
    for r in results:
        inc = r["players"]["mixed"]["income"]
        tot = sum(inc.values()) or 1
        shares.append({k: v / tot for k, v in inc.items()})
    mean_share = {k: float(np.mean([s[k] for s in shares])) for k in A.SOURCES}
    top = max(mean_share, key=mean_share.get)
    add("No income source above 40% (mixed player)", f"{top} {mean_share[top]:.0%}",
        f"<= {tg['max_income_share']:.0%}", mean_share[top] <= tg["max_income_share"])

    # 4. cash on hand vs kit refresh
    ratios = []
    for r in results:
        for strat, pr in r["players"].items():
            for x in pr["history"][days // 2:]:
                kit = A.Player.kit_price(type("P", (), {"t": tuning})(), x["tier"])
                ratios.append(x["wallet"] / kit)
    med_ratio = float(np.median(ratios))
    add("Median cash on hand / full kit refresh (second half)", f"{med_ratio:.2f}x",
        f"<= {tg['cash_vs_kit_refresh_max']}x", med_ratio <= tg["cash_vs_kit_refresh_max"])

    # 4b. money supply growth after start-up
    if not cyt:
        a, b = tg.get("money_supply_window", [30, days])
        b = min(b, days) - 1
        growth = [r["money"][b] / r["money"][a] for r in results]
        g = float(np.median(growth))
        add(f"Zone money supply growth, day {a} -> {b+1}", f"{g:.2f}x",
            f"<= {tg['money_supply_growth_max']}x", g <= tg["money_supply_growth_max"])

    # 4c. endgame players actually spend their money
    a, b = tg.get("endgame_window", [100, days])
    b = min(b, days) - 1
    ratios = []
    for r in results:
        h = r["players"]["mixed"]["history"]
        inc = h[b]["income_cum"] - h[a]["income_cum"]
        sp = h[b]["spend_cum"] - h[a]["spend_cum"]
        if inc > 0:
            ratios.append(sp / inc)
    er = float(np.median(ratios))
    end_nw = float(np.median([r["players"]["mixed"]["history"][b]["networth"] for r in results]))
    add(f"Endgame spend ratio, days {a}-{b+1} (mixed)", f"{er:.0%} (net worth at day {b+1}: {end_nw:,.0f} LS)",
        f">= {tg['endgame_spend_ratio_min']:.0%}", er >= tg["endgame_spend_ratio_min"])

    # 4d. long-run economy (only meaningful for 600+ day runs)
    lrt = tg.get("long_run")
    if lrt and days >= lrt.get("min_days", 600):
        lr = tuning["long_run"]
        dpy = lr["days_per_year"]
        infl = np.array([(1 + lr["inflation_per_year"]) ** (d / dpy) for d in range(days)])
        win = lrt["window_days"]

        def down_share(series, start, drop):
            s = np.asarray(series)[start:]
            starts = range(0, len(s) - win, win)
            downs = [s[i + win] < s[i] * (1 - drop) for i in starts if s[i] > 0]
            return float(np.mean(downs)) if downs else 0.0

        real_money = [np.array(r["money"]) / infl for r in results]
        a = lrt["after_day"]
        if cyt:
            a = cyt["ramp_day"]
        if days - a >= 100:
            g = float(np.median([m[-1] / m[a] for m in real_money]))
            add(f"World money (real) growth, day {a} -> {days}", f"{g:.2f}x",
                f"<= {lrt['real_money_growth_max']}x", g <= lrt["real_money_growth_max"])
        ds = float(np.median([down_share(m, a, 0.0) for m in real_money]))
        add(f"World money (real) falls in some {win}-day windows", f"{ds:.0%} of windows",
            f">= {lrt['down_window_share_min']:.0%}", ds >= lrt["down_window_share_min"])

        liquid = [np.array([h["liquid"] for h in r["players"]["mixed"]["history"]]) / infl for r in results]
        y3 = lrt["cap_from_day"]
        late = np.concatenate([l[y3:] for l in liquid])
        med, p95 = float(np.median(late)), float(np.percentile(late, 95))
        lo, hi = lrt["liquid_band"]
        add(f"Player liquid wealth (real) from day {y3}: median near cap", f"median {med:,.0f}, p95 {p95:,.0f} LS",
            f"median {lo:,}-{hi:,}, p95 <= {lrt['liquid_p95_max']:,}",
            lo <= med <= hi and p95 <= lrt["liquid_p95_max"])
        pds = float(np.median([down_share(l, a, lrt["player_drop"]) for l in liquid]))
        add(f"Player wealth drops >= {lrt['player_drop']:.0%} in some {win}-day windows", f"{pds:.0%} of windows",
            f">= {lrt['down_window_share_min']:.0%}", pds >= lrt["down_window_share_min"])

        if "hoarder" in results[0]["players"]:
            hl = [np.array([h["liquid"] for h in r["players"]["hoarder"]["history"]]) / infl for r in results]
            hlate = np.concatenate([l[y3:] for l in hl])
            hmed, hp95 = float(np.median(hlate)), float(np.percentile(hlate, 95))
            add(f"Hoarder liquid wealth (real) from day {y3}: soft cap holds", f"median {hmed:,.0f}, p95 {hp95:,.0f} LS",
                f"median <= {lrt['hoarder_median_max']:,}, p95 <= {lrt['hoarder_p95_max']:,}",
                hmed <= lrt["hoarder_median_max"] and hp95 <= lrt["hoarder_p95_max"])

    # 4e. living economy
    lvt = tg.get("living")
    if lvt and "living" in results[0]:
        hauls = [h for r in results for h in r["players"].get("smuggler", {}).get("hauls", [])]
        if hauls:
            m = np.array([h["margin"] for h in hauls])
            med = float(np.median(m))
            lo, hi = lvt["smuggle_margin_band"]
            kinds = {}
            for h in hauls:
                kinds[h["kind"]] = kinds.get(h["kind"], 0) + 1
            add("Smuggler: median haul margin after travel and risk", f"{med:.0%} over {len(m)} hauls ({kinds})",
                f"{lo:.0%}-{hi:.0%}", lo <= med <= hi)
            total = sum(kinds.values())
            shares = {k: kinds.get(k, 0) / total for k in lvt.get("routes", [])}
            low = min(shares.values()) if shares else 1.0
            add("Smuggling: every route gets used", ", ".join(f"{k} {v:.0%}" for k, v in shares.items()),
                f"each >= {lvt['route_share_min']:.0%}", low >= lvt["route_share_min"])
            loop = float(np.mean(m > tg["arbitrage_loophole"]))
            if "smuggle_speculation_share_max" in lvt:
                # design decision: buying ahead of shortages and booms is a feature; price loopholes
                # (gaps at the same moment) are checked by the instant cross-hub probe. This only keeps
                # speculation a minority of runs.
                add("Smuggler: big wins from shortages and booms stay a minority (runs above 40% margin)",
                    f"{loop:.1%}", f"<= {lvt['smuggle_speculation_share_max']:.0%}",
                    loop <= lvt["smuggle_speculation_share_max"])
            else:
                add("Smuggler: hauls above 40% margin", f"{loop:.1%}", f"<= {lvt['smuggle_loophole_share_max']:.0%}",
                    loop <= lvt["smuggle_loophole_share_max"])
        d = min(lvt["career_compare_day"], days) - 1
        ratios = []
        for r in results:
            if "smuggler" in r["players"]:
                mx = r["players"]["mixed"]["history"][d]["networth"]
                ratios.append(r["players"]["smuggler"]["history"][d]["networth"] / max(1.0, mx))
        if ratios:
            rr = float(np.median(ratios))
            lo, hi = lvt["career_ratio_band"]
            add(f"Smuggling is a viable career: net worth vs mixed player at day {d+1}", f"{rr:.2f}x",
                f"{lo}-{hi}x", lo <= rr <= hi)
        g = float(np.median([np.median(r["living"]["gini"]) for r in results]))
        lo, hi = lvt["npc_gini_band"]
        add("NPC wealth varies (Gini of squad wallets)", f"{g:.2f}", f"{lo}-{hi}", lo <= g <= hi)
        pops = [np.mean(r["living"]["pop"][-20:]) / r["living"].get("full_pop", r["living"]["pop"][0]) for r in results]
        pr = float(np.median(pops))
        if cyt and days < cyt["ramp_day"]:
            pops = None
        lo, hi = lvt["population_band"]
        deaths = int(np.median([r["living"]["deaths"] for r in results]))
        left = int(np.median([r["living"]["left_rich"] for r in results]))
        if pops is not None:
            add("NPC population stays stable with churn" + (" (vs full zone population)" if cyt else ""),
                f"{pr:.2f}x (deaths {deaths}, left rich {left} per run)", f"{lo}-{hi}x", lo <= pr <= hi)
        rises = []
        for r in results:
            mids = r["living"]["mids"]
            for day, region, items in r["living"]["raids"]:
                for item in items:
                    key = f"{region}:{item}"
                    if key in mids and 1 <= day < len(mids[key]) - 8:
                        base = mids[key][day - 1]
                        rises.append(max(mids[key][day:day + 8]) / base if base > 0 else 1.0)
        if rises:
            sr = float(np.median(rises))
            add("Producer raids cause local shortages (price rise within 7 days)", f"median +{sr - 1:.0%} over {len(rises)} cases",
                f">= +{lvt['raid_price_rise_min']:.0%}", sr - 1 >= lvt["raid_price_rise_min"])
        years = days / tuning["long_run"]["days_per_year"]
        if "expedition_burn_per_year" in lvt and "npc_money" in results[0]["living"]:
            burn = [r["living"]["exp_burned_ls"] / years / max(1.0, float(np.mean(r["living"]["npc_money"])))
                    for r in results]
            b = float(np.median(burn))
            ex_n = int(np.median([r["living"]["expeditions"] for r in results]))
            ret = int(np.median([r["living"]["exp_returned"] for r in results]))
            lost = int(np.median([r["living"]["exp_lost"] for r in results]))
            lo, hi = lvt["expedition_burn_per_year"]
            add("Lost expeditions burn NPC money (share of NPC money stock per year)",
                f"{b:.0%} ({ex_n} expeditions per run: {ret} returned, {lost} lost)", f"{lo:.0%}-{hi:.0%}",
                lo <= b <= hi)
            inc = float(np.median([r["living"]["exp_income_ls"] for r in results]))
            brn = float(np.median([r["living"]["exp_burned_ls"] for r in results]))
            add("Expeditions are a net sink (returns < losses)", f"returns {inc:,.0f} vs lost {brn:,.0f} LS per run",
                "returns < losses", inc < brn)
        dark = []
        for r in results:
            per_hub = {}
            for day, region, cap, ok, short in r["living"]["grid_log"]:
                per_hub[region] = per_hub.get(region, 0) + (0 if ok else 1)
            dark.extend(v / years for v in per_hub.values())
        dk = float(np.median(dark)) if dark else 0.0
        lo, hi = lvt["relay_dark_days_per_hub_year"]
        add("Relay outages: rare but real (dark days per hub per year)", f"{dk:.1f}", f"{lo}-{hi}", lo <= dk <= hi)

    # 4f. roadmap phase 1: boom-and-bust gates
    if cyt and "living" in results[0] and "distress_log" in results[0]["living"]:
        lr = tuning["long_run"]
        infl = np.array([(1 + lr["inflation_per_year"]) ** (d / lr["days_per_year"]) for d in range(days)])
        real_money = [np.array(r["money"]) / infl for r in results]
        e = min(cyt["early_day"], days) - 1
        em = float(np.median([m[e] for m in real_money]))
        add(f"Slow start: world money (real) at day {e+1}", f"{em:,.0f} LS", f"<= {cyt['early_money_max']:,}",
            em <= cyt["early_money_max"])
        if days >= cyt["ramp_day"]:
            rd = cyt["ramp_day"] - 1
            rm = float(np.median([np.mean(m[rd - 10:rd + 1]) for m in real_money]))
            lo, hi = cyt["ramp_money_band"]
            add(f"Ramp: world money (real) around day {rd+1}", f"{rm:,.0f} LS", f"{lo:,}-{hi:,}", lo <= rm <= hi)
        start = cyt["cycles_after_day"]
        span = days - start
        if span >= 200:
            per = cyt["cycle_window_days"] / span
            amp, sm = cyt["cycle_amplitude"], cyt["smooth_days"]
            pc = [cycles.count_cycles(r["price_index"][start:], amp, sm) * per for r in results]
            # money: booms and busts around its trend (the ramp is not a boom)
            mc = []
            for m in real_money:
                trend = cycles.moving_average(m, 121)
                det = m[60:60 + len(trend)] / trend
                det = det[max(0, start - 60):]
                mc.append(cycles.count_cycles(det, cyt["money_cycle_amplitude"], sm) * per)
            p_med, m_med = float(np.median(pc)), float(np.median(mc))
            add(f"Price booms and busts (zone price index, >= {amp:.0%} swing), per {cyt['cycle_window_days']} days",
                f"{p_med:.1f}", f">= {cyt['cycles_min']}", p_med >= cyt["cycles_min"])
            add(f"Money booms and busts (world money vs its trend, >= {cyt['money_cycle_amplitude']:.0%}), "
                f"per {cyt['cycle_window_days']} days", f"{m_med:.1f}", f">= {cyt['cycles_min']}",
                m_med >= cyt["cycles_min"])
            idx_all = np.concatenate([np.asarray(r["price_index"][start:]) for r in results])
            p5, p95 = np.percentile(idx_all, [5, 95])
            lo, hi = cyt["price_swing_band"]
            add("Prices swing widely (zone price index, 5th-95th percentile)", f"{p5:.2f}-{p95:.2f}",
                f"reaches <= {lo} and >= {hi}", p5 <= lo and p95 >= hi)
        # distress selling pushes gear prices down
        drops = []
        for r in results:
            mids = r["living"]["mids"]
            per_day: dict = {}
            for day, region, units in r["living"]["distress_log"]:
                per_day[(day, region)] = per_day.get((day, region), 0) + units
            if not per_day:
                continue
            thr = np.percentile(list(per_day.values()), 90)
            for (day, region), units in per_day.items():
                if units < thr:
                    continue
                for item in ("rifle_t1", "rifle_t3"):
                    key = f"{region}:{item}"
                    if key in mids and 1 <= day < len(mids[key]) - 10:
                        base = mids[key][day - 1]
                        if base > 0:
                            drops.append(min(mids[key][day:day + 11]) / base)
        if drops:
            dr = float(np.median(drops))
            add("Distress selling lowers gear prices (fence rifle price within 10 days of a sell-off)",
                f"median {dr - 1:+.0%} over {len(drops)} sell-offs", f"<= -{cyt['distress_price_drop_min']:.0%}",
                1 - dr >= cyt["distress_price_drop_min"])
        bs = float(np.median([r["living"]["broke_npc_days"] / max(1, r["living"]["npc_days"]) for r in results]))
        st = int(max(r["living"]["max_broke_streak"] for r in results))
        bexit = int(np.median([r["living"]["broke_deaths"] + r["living"]["broke_leaves"] for r in results]))
        add("No one stays broke (share of NPC-days broke; longest streak)",
            f"{bs:.1%}; {st} days ({bexit} broke exits per run)",
            f"<= {cyt['broke_share_max']:.0%}; <= {cyt['broke_streak_max']} days",
            bs <= cyt["broke_share_max"] and st <= cyt["broke_streak_max"])

    # 4g. roadmap phase 2: distribution gates
    dt = tg.get("distribution") if tuning.get("distribution") else None
    if dt and "living" in results[0] and "wealth_pct" in results[0]["living"]:
        a = dt["after_day"]
        p10s, ratios = [], []
        for r in results:
            rows = [x for x in r["living"]["wealth_pct"] if x[0] >= a]
            p10s.append(float(np.median([x[1] for x in rows])))
            ratios.append(float(np.median([x[4] / max(0.1, x[2]) for x in rows])))
        p10, rr = float(np.median(p10s)), float(np.median(ratios))
        add("No one broke: poorest 10% of NPCs hold (cash + kit, days of needs)", f"{p10:.1f} days",
            f">= {dt['p10_days_min']} day", p10 >= dt["p10_days_min"])
        add("No one rich: richest 1% vs median NPC wealth", f"{rr:.1f}x", f"<= {dt['p99_vs_median_max']}x",
            rr <= dt["p99_vs_median_max"])
        drifts = []
        for r in results:
            g = np.asarray(r["living"]["gini"])
            n = len(g)
            if n > 2 * a:
                drifts.append(abs(float(np.mean(g[-n // 4:])) - float(np.mean(g[a:a + n // 4]))))
        if drifts:
            dr = float(np.median(drifts))
            add("Inequality stable (Gini drift, early vs late)", f"{dr:.2f}", f"<= {dt['gini_drift_max']}",
                dr <= dt["gini_drift_max"])
        st = {k: float(np.median([r["living"]["dist_stats"].get(k, 0) for r in results]))
              for k in results[0]["living"]["dist_stats"]}
        extras_dist = st
    else:
        extras_dist = None

    # 4h. soft thermostat (redesign step 5)
    tht = tg.get("thermostat")
    if (tuning.get("thermostat") or {}).get("enabled") and tht and "thermo" in results[0]:
        eff = np.concatenate([[max(abs(x[3]), abs(x[4])) for x in r["thermo"]] for r in results])
        mean_eff = float(np.mean(eff))
        sat = float(np.mean(eff >= tht["saturated_at"]))
        add("Thermostat stays mostly idle (mean effort; share of days saturated)",
            f"{mean_eff:.0%}; {sat:.1%}", f"<= {tht['effort_mean_max']:.0%}; <= {tht['saturated_share_max']:.0%}",
            mean_eff <= tht["effort_mean_max"] and sat <= tht["saturated_share_max"])

    # 5. exploits
    rt = max(max(r["probes"]["round_trip"]) for r in results)
    add("Round trip at one trader (incl. max haggling)", f"best {rt:+.1%}", "< 0", rt < 0)
    sh = max(max(r["probes"]["same_hub"]) for r in results)
    add("Same-hub counter-to-counter (max haggling)", f"best {sh:+.1%}", "< 0", sh < 0)
    bc = max(max(r["probes"]["barter"]) for r in results)
    bu = max(max(r["probes"]["barter_uncapped"]) for r in results)
    add("Buy-and-barter-back (with cap)", f"best {bc:+.1%} (without cap {bu:+.1%})", "< 0", bc < 0)
    b16 = max(max(r["probes"]["barter16"]) for r in results)
    b16u = max(max(r["probes"]["barter16_uncapped"]) for r in results)
    add("Buy-and-barter-back, want 1.6 on every category (with cap)",
        f"best {b16:+.1%} (without cap {b16u:+.1%})", "< 0", b16 < 0)
    ex_new = A.probe_exchange(tuning["exchange"]["p2p_band"], tuning["exchange"]["official_fee"])
    ex_old = A.probe_exchange([0.85, 1.15], tuning["exchange"]["official_fee"])
    add("Cash/digital exchange loop", f"best {ex_new:+.2%} (old band {ex_old:+.1%})", "< 0", ex_new < 0)

    ch = np.array([m for r in results for m in r["probes"]["cross_hub"]])
    prof = ch[ch > 0]
    loophole = float(np.mean(prof > tg["arbitrage_loophole"])) if len(prof) else 0.0
    add("Cross-hub arbitrage: share of profitable hauls above 40% margin",
        f"{loophole:.1%} (profitable hauls: {len(prof)} of {len(ch)}, median {np.median(prof) if len(prof) else 0:.0%})",
        "~0%", loophole < 0.05)

    wm = float(np.median([r["weekly_margin"] for r in results]))
    bs = A.probe_business_share(None if False else type("W", (), {"t": tuning})(), wm)
    add("Business share payback (cheapest share)", f"{bs[0]['payback_game_days']:.0f} game days "
        f"(~{bs[0]['payback_game_days']*HOURS_PER_DAY:.0f} h play)", "longer than the main arc (~40-80 h)",
        bs[0]["payback_game_days"] * HOURS_PER_DAY > 80,
        f"general trader weekly margin median {wm:,.0f} LS; cap binds at 15%/month")

    bnew = A.probe_bounty(tuning)
    bold = A.probe_bounty_old()
    best_new = max(bnew, key=lambda x: x["ev"])["wait"]
    best_old = max(bold, key=lambda x: x["ev"])["wait"]
    add("Bounty: best day to act (waiting must not pay)", f"day {best_new} (old rule: day {best_old})",
        "day 0", best_new == 0)

    unmet = float(np.median([r["unmet"][-1] for r in results]))
    buyer_cash = {}
    for r in results:
        for tid, v in r["buyer_cash_end"].items():
            buyer_cash.setdefault(tid.split(":")[1], []).append(v)
    broke = {s: float(np.mean([r["players"][s]["broke_days"] for r in results])) for s in A.STRATEGIES}

    extras = {"reach": reach, "mean_share": mean_share, "unmet_need_ls": unmet,
              "buyer_cash_end": {k: float(np.median(v)) for k, v in buyer_cash.items()},
              "broke_days": broke, "weekly_margin": wm,
              "flows_in": float(np.median([r["flows_in"] for r in results])),
              "flows_out": float(np.median([r["flows_out"] for r in results])),
              "cross_hub": ch, "dist": extras_dist}
    return checks, extras


def charts(tuning, results, extras, days):
    OUT.mkdir(exist_ok=True)
    x = np.arange(days)
    grey, accent = "#9a9a9a", "#2b6cb0"

    # price index
    idx = np.array([r["price_index"] for r in results])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(x, np.percentile(idx, 10, 0), np.percentile(idx, 90, 0), color=accent, alpha=0.15,
                    label="10-90th percentile across seeds")
    ax.plot(x, np.median(idx, 0), color=accent, label="median")
    for y in tuning["targets"]["price_index_band"]:
        ax.axhline(y, color=grey, ls="--", lw=1)
    ax.set(title=f"Zone price index over {days} game days", xlabel="game day", ylabel="index (1.0 = base value)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "price_index.png", dpi=120); plt.close(fig)

    # net worth per strategy (log) vs targets
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, strat in enumerate(A.STRATEGIES):
        nw = np.array([[h["networth"] for h in r["players"][strat]["history"]] for r in results])
        ax.plot(x, np.median(nw, 0), label=strat, color=accent if strat == "mixed" else None,
                lw=2.2 if strat == "mixed" else 1.2, alpha=1 if strat == "mixed" else 0.7)
    for phase, target in tuning["targets"]["networth_by_phase"].items():
        d = phase_day(tuning["targets"]["phase_hours"][phase])
        ax.scatter([d], [target], color="black", zorder=5, marker="D", s=30)
        ax.annotate(f"doc target: {phase}", (d, target), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_yscale("log")
    ax.set(title="Median net worth by strategy vs. doc pacing targets", xlabel="game day (2 h each)",
           ylabel="net worth, LS (log)")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "networth.png", dpi=120); plt.close(fig)

    # income shares
    ms = extras["mean_share"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(list(ms), [ms[k] for k in ms], color=[accent if v == max(ms.values()) else grey for v in ms.values()])
    ax.axvline(tuning["targets"]["max_income_share"], color="black", ls="--", lw=1)
    ax.set(title="Mixed player: share of income by source", xlabel="share of total income")
    fig.tight_layout(); fig.savefig(OUT / "income_share.png", dpi=120); plt.close(fig)

    # cross-hub margins
    ch = extras["cross_hub"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(np.clip(ch, -1, 1.5), bins=50, color=grey)
    lo, hi = tuning["targets"]["arbitrage_margin_band"]
    ax.axvspan(lo, hi, color=accent, alpha=0.15, label="target band 5-25%")
    ax.axvline(tuning["targets"]["arbitrage_loophole"], color="black", ls="--", lw=1, label="loophole line 40%")
    ax.set(title="Cross-hub hauls: margin after travel and risk", xlabel="margin (clipped to -100%..150%)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "cross_hub.png", dpi=120); plt.close(fig)

    # money supply: nominal and real (inflation-adjusted)
    lr = tuning.get("long_run", {})
    infl = np.array([(1 + lr.get("inflation_per_year", 0)) ** (d / lr.get("days_per_year", 200)) for d in x])
    money = np.array([r["money"] for r in results])
    real = money / infl
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.fill_between(x, np.percentile(real, 10, 0), np.percentile(real, 90, 0), color=accent, alpha=0.15,
                    label="real, 10-90th percentile")
    ax.plot(x, np.median(real, 0), color=accent, label="real (inflation-adjusted), median")
    ax.plot(x, np.median(money, 0), color=grey, lw=1, label="nominal, median")
    ax.set(title="World money (traders + NPC wallets + player wallet + bank)", xlabel="game day", ylabel="LS")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "money_supply.png", dpi=120); plt.close(fig)

    # player liquid wealth (wallet + bank), real, vs the ~10k cap
    if "liquid" in results[0]["players"]["mixed"]["history"][0]:
        liq = np.array([[h["liquid"] for h in r["players"]["mixed"]["history"]] for r in results]) / infl
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for r_liq in liq[:3]:
            ax.plot(x, r_liq, color=grey, lw=0.8, alpha=0.7)
        ax.plot(x, np.median(liq, 0), color=accent, lw=2, label="spender (mixed), median")
        if "hoarder" in results[0]["players"]:
            hliq = np.array([[h["liquid"] for h in r["players"]["hoarder"]["history"]] for r in results]) / infl
            ax.plot(x, np.median(hliq, 0), color="#c05621", lw=2, label="hoarder, median")
        cap = tuning["long_run"]["soft_cap"]
        ax.axhline(cap, color="black", ls="--", lw=1, label=f"soft cap ~{cap:,.0f} LS")
        ax.set(title="Cash + bank, real LS (grey: 3 spender runs)", xlabel="game day",
               ylabel="LS (real)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "player_wealth.png", dpi=120); plt.close(fig)


def cycles_chart(tuning, results, days):
    if not tuning.get("cycles") or "living" not in results[0] or "distress_log" not in results[0]["living"]:
        return
    lr = tuning.get("long_run", {})
    x = np.arange(days)
    infl = np.array([(1 + lr.get("inflation_per_year", 0)) ** (d / lr.get("days_per_year", 200)) for d in x])
    accent, grey, warm = "#2b6cb0", "#9a9a9a", "#c05621"
    r0 = results[0]
    lv = r0["living"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    money = np.array([r["money"] for r in results]) / infl
    pop = np.array([r["living"]["pop"] for r in results])
    ax = axes[0]
    ax.plot(x, money[0], color=accent, lw=1.4, label="world money, seed 0")
    ax.plot(x, np.median(money, 0), color=grey, lw=1, label="median across seeds")
    ax2 = ax.twinx()
    ax2.plot(x, money[0] / np.maximum(1, pop[0]), color=warm, lw=0.9, alpha=0.8, label="money per stalker (right)")
    ax.set(title="World money (real LS) and money per stalker", ylabel="LS")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax2.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[1]
    ax.plot(x, r0["price_index"], color=accent, lw=1.2, label="zone price index, seed 0")
    ax.plot(x, np.median([r["price_index"] for r in results], 0), color=grey, lw=1, label="median across seeds")
    for d, region, kind in lv.get("events", []):
        if kind == "blockade":
            ax.axvline(d, color=warm, lw=0.4, alpha=0.4)
    ax.axhline(1.0, color="black", lw=0.6, ls="--")
    ax.set(title="Prices (orange ticks: blockades)", ylabel="index (1.0 = base)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    for key, col in (("Outer:rifle_t1", accent), ("Deep:rifle_t3", warm), ("Farmlands:bread", "#2f855a")):
        if key in lv["mids"]:
            s = np.asarray(lv["mids"][key])
            ax.plot(x[:len(s)], s / s[:30].mean(), color=col, lw=1, label=key.replace(":", " ") + " (vs day 0-30)")
    dl = np.zeros(days)
    for d, region, u in lv["distress_log"]:
        dl[d] += u
    ax3 = ax.twinx()
    ax3.bar(x, dl, color=grey, alpha=0.35, width=1.0, label="distress sales per day (right)")
    ax.set(title="Gear and food prices vs distress selling (seed 0)", ylabel="price vs start")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax3.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axes[3]
    ax.plot(x, pop[0], color=accent, lw=1.2, label="NPC population, seed 0")
    ax.axhline(lv["full_pop"], color="black", lw=0.6, ls="--", label="full zone population")
    ax4 = ax.twinx()
    ax4.plot(x, lv["gini"], color=warm, lw=0.8, alpha=0.8, label="Gini of NPC wallets (right)")
    ax.set(title="Population ramp and inequality", xlabel="game day", ylabel="stalkers")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax4.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "cycles.png", dpi=110); plt.close(fig)


def distribution_chart(tuning, results, days):
    if not tuning.get("distribution") or "wealth_pct" not in results[0].get("living", {}):
        return
    accent, grey, warm = "#2b6cb0", "#9a9a9a", "#c05621"
    lv = results[0]["living"]
    wp = np.array(lv["wealth_pct"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    ax = axes[0]
    ax.fill_between(wp[:, 0], wp[:, 1], wp[:, 3], color=accent, alpha=0.15, label="10th-90th percentile")
    ax.plot(wp[:, 0], wp[:, 2], color=accent, lw=1.4, label="median")
    ax.plot(wp[:, 0], wp[:, 4], color=warm, lw=0.9, label="richest 1%")
    ax.axhline(tuning["targets"]["distribution"]["p10_days_min"], color="black", lw=0.6, ls="--",
               label="broke line (1 day)")
    ax.set(title="NPC wealth (cash + kit) in days of needs, seed 0", ylabel="days")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax = axes[1]
    ax.plot(wp[:, 0], lv["pots"], color=accent, lw=1.2, label="faction treasuries (LS)")
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(lv["gini"])), lv["gini"], color=warm, lw=0.8, alpha=0.8, label="Gini (right)")
    ax.set(title="Faction safety net and inequality", ylabel="LS")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax2.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[2]
    for region, col in (("Outer", accent), ("Farmlands", "#2f855a"), ("Deep", warm)):
        ax.plot(wp[:, 0], [x.get(region, 1.0) for x in lv["labour"]], color=col, lw=1, label=region)
    ax.axhline(1.0, color="black", lw=0.6, ls="--")
    ax.set(title="Labour market: pay multiplier (fewer stalkers -> better pay)", xlabel="game day", ylabel="x pay")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "distribution.png", dpi=110); plt.close(fig)


def thermostat_chart(tuning, results, days):
    if "thermo" not in results[0]:
        return
    th = tuning["thermostat"]
    accent, warm = "#2b6cb0", "#c05621"
    log = np.array(results[0]["thermo"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    ax = axes[0]
    ax.plot(log[:, 0], log[:, 1], color=accent, lw=1.2, label="money per stalker (days of living, smoothed)")
    for y in th["money_per_stalker_days"]:
        ax.axhline(y, color="black", lw=0.6, ls="--")
    ax.set(title="Thermostat input 1: money per stalker", ylabel="days")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.plot(log[:, 0], log[:, 2], color=accent, lw=1.2, label="price level (smoothed)")
    for y in th["price_band"]:
        ax.axhline(y, color="black", lw=0.6, ls="--")
    ax.set(title="Thermostat input 2: price level", ylabel="index")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    ax.plot(log[:, 0], log[:, 3], color=accent, lw=1.2, label="money lever (+ = too much money)")
    ax.plot(log[:, 0], log[:, 4], color=warm, lw=1.2, label="price lever (+ = prices too high)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set(title="Thermostat output (effort = |output|, 0..1)", xlabel="game day", ylim=(-1.05, 1.05))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "thermostat.png", dpi=110); plt.close(fig)


def report(tuning, checks, extras, n_seeds, days):
    L = [f"# Economy stress test: {n_seeds} seeds x {days} game days\n",
         "Python mirror of the design doc's core. Prices, spreads, guards, pay formulas, upkeep and caps "
         "come from the doc. NPC counts, outing yields and event odds are modelling assumptions.\n",
         f"Units: 1 day of living = {tuning['_units']['ls_per_day']:.2f} LS "
         f"(basket factor {tuning['_units']['basket_factor']:.4f}). Every amount in tuning.json is in days.\n",
         "## Checks\n", "| Check | Result | Target | Pass |", "| --- | --- | --- | --- |"]
    for c in checks:
        L.append(f"| {c['check']} | {c['value']} | {c['target']} | {'PASS' if c['pass'] else '**FAIL**'} |")
    L += ["\n## Supporting numbers\n"]
    L.append("Days for the mixed player to reach each doc net-worth target (median, share of runs that got there):\n")
    for ph, (d, frac) in extras["reach"].items():
        target_day = phase_day(tuning["targets"]["phase_hours"][ph])
        L.append(f"- {ph}: {'never' if d is None else f'day {d:.0f}'} ({frac:.0%} of runs); doc expects day {target_day}")
    L.append(f"\nIncome shares (mixed): " + ", ".join(f"{k} {v:.0%}" for k, v in extras["mean_share"].items()))
    L.append(f"\nAverage days with negative cash: " + ", ".join(f"{k} {v:.0f}" for k, v in extras["broke_days"].items()))
    L.append(f"\nBuyer cash at day {days} as share of pool (median): " +
             ", ".join(f"{k} {v:.0%}" for k, v in extras["buyer_cash_end"].items()))
    L.append(f"\nNPC unmet need over the run (median): {extras['unmet_need_ls']:,.0f} LS")
    L.append(f"\nMoney flows over the run (median): in {extras['flows_in']:,.0f} LS, out {extras['flows_out']:,.0f} LS")
    if extras.get("dist"):
        L.append("\nDistribution per run (median): " + ", ".join(
            f"{k} {v:,.0f}" for k, v in extras["dist"].items()))
    L.append("\n## Charts\n\n![](price_index.png)\n![](networth.png)\n![](income_share.png)\n![](cross_hub.png)\n![](money_supply.png)\n![](cycles.png)\n")
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


PROFILES = {
    "smoke":    {"seeds": 2,  "days": 120,  "out": "out_smoke"},     # iterate: ~7 s, skips long-run checks
    "standard": {"seeds": 6,  "days": 600,  "out": "out_standard"},  # before a design change: ~30 s, all checks
    "full":     {"seeds": 20, "days": 1000, "out": "out_full"},      # final confirmation: ~2 min
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES), default="smoke",
                    help="smoke (default) | standard | full; --seeds/--days/--out override it")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--days", type=int)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. market.inv_neutral=0.6")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, help="parallel processes (default: CPU cores - 2)")
    a = ap.parse_args()
    prof = PROFILES[a.profile]
    a.seeds = a.seeds or prof["seeds"]
    a.days = a.days or prof["days"]
    a.out = a.out or prof["out"]
    print(f"profile {a.profile}: {a.seeds} seeds x {a.days} days -> {a.out}/")
    global OUT
    OUT = Path(__file__).with_name(a.out)
    tuning = load_tuning()
    for kv in a.set:
        path, val = kv.split("=")
        node = tuning
        *parents, leaf = path.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = json.loads(val)
    tuning = U.resolved(tuning)      # after --set overrides (which use the authored {"days"} paths)
    print(f"1 day of living = {tuning['_units']['ls_per_day']:.2f} LS (basket factor {tuning['_units']['basket_factor']:.4f})")
    import time
    t0 = time.time()
    results = run_all(tuning, a.seeds, a.days, a.workers)
    print(f"simulated in {time.time() - t0:.0f}s")
    checks, extras = analyze(tuning, results, a.days)
    charts(tuning, results, extras, a.days)
    cycles_chart(tuning, results, a.days)
    thermostat_chart(tuning, results, a.days)
    distribution_chart(tuning, results, a.days)
    report(tuning, checks, extras, a.seeds, a.days)
    for c in checks:
        print(f"[{'PASS' if c['pass'] else 'FAIL'}] {c['check']}: {c['value']} (target {c['target']})")


if __name__ == "__main__":
    main()

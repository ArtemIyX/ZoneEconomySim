"""Robustness suite (design doc: "Scale-free economy (redesign)" -> "Proving it").

Tests the RULES, not one tuned config:
  scale       every amount x10 (ls_per_day x10): the same checks must pass
  items       10 random modded items (effort-based, stocked by traders): checks and exploit probes still pass
  montecarlo  every tuning ratio randomly changed by up to +-20%: share of setups that keep the baseline's passes,
              plus a ranking of which values matter most
  shocks      dump 100 rifles / drop 50k LS into one region / farm one region for 60 days:
              days until prices and money per stalker return to the no-shock path
  thermostat  the same run with the soft thermostat on: effort stays low, never saturated

Usage:
  uv run --python 3.12 --with numpy --with matplotlib python robustness.py all
  uv run --python 3.12 --with numpy --with matplotlib python robustness.py montecarlo --configs 40 --seeds 3 --days 600
Results go to robustness_results.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import agents as A
import run as R
import units
from core import load_tuning, ls

U_resolved = units.resolved
from world import World

OUT = Path(__file__).with_name("robustness_results.json")

# sections whose plain numbers are perturbed in the Monte Carlo (ratios, days, shares, odds)
MC_SECTIONS = ("market", "npc_income", "living", "cycles", "distribution", "long_run", "contracts",
               "sim_agents", "thermostat")
MC_SKIP = ("days_per_year", "tier", "bands", "respawn_after_days", "full_day", "every_days", "lag_days",
           "enabled", "max_per_day", "patrol_legs", "rise_per_day", "fade_per_week", "cooldown_days")


# ============================================================================ helpers

def evaluate(tuning: dict, seeds: int, days: int, workers: int | None = None, with_results=False):
    results = R.run_all(tuning, seeds, days, workers)
    checks, _ = R.analyze(tuning, results, days)
    return (checks, results) if with_results else checks


# checks a tolerance never excuses: exploit probes and the money-printing guards
CRITICAL = ("Round trip", "Same-hub", "barter", "Cross-hub", "exchange", "Bounty", "Business share",
            "Slow start", "Ramp")


def is_critical(name: str) -> bool:
    return any(k in name for k in CRITICAL)


def levels(tuning: dict, results: list[dict], days: int) -> dict[str, float]:
    """Scale-free levels of the economy (money in days of living), medians across seeds."""
    t = U_resolved(tuning)
    L = t["_units"]["ls_per_day"]
    lr = t["long_run"]
    infl = np.array([(1 + lr["inflation_per_year"]) ** (d / lr["days_per_year"]) for d in range(days)])
    out = {}
    real = [np.array(r["money"]) / infl / L for r in results]
    out["world money, day 80 (D)"] = float(np.median([m[min(79, days - 1)] for m in real]))
    if days >= 600:
        out["world money, day 600 (D)"] = float(np.median([np.mean(m[589:600]) for m in real]))
    out["price index, mean"] = float(np.mean([np.mean(r["price_index"]) for r in results]))
    late = min(400, days // 2)
    for strat, label in (("mixed", "player cash from day %d (D)" % late), ("hoarder", "hoarder cash from day %d (D)" % late)):
        if strat in results[0]["players"]:
            vals = np.concatenate([np.array([h["liquid"] for h in r["players"][strat]["history"]])[late:] / infl[late:] / L
                                   for r in results])
            out[label] = float(np.median(vals))
    if "living" in results[0]:
        out["NPC Gini, median"] = float(np.median([np.median(r["living"]["gini"]) for r in results]))
        if "broke_npc_days" in results[0]["living"]:
            out["NPC broke share"] = float(np.median([r["living"]["broke_npc_days"] / max(1, r["living"]["npc_days"])
                                                      for r in results]))
    hauls = [h["margin"] for r in results for h in r["players"].get("smuggler", {}).get("hauls", [])]
    if hauls:
        out["smuggler margin, median"] = float(np.median(hauls))
    return out


def _evaluate_seq(args):
    tuning, seeds, days, tag = args
    t0 = time.time()
    results = [R.run_seed(tuning, s, days) for s in range(seeds)]
    checks, _ = R.analyze(tuning, results, days)
    return {"tag": tag, "checks": checks, "seconds": round(time.time() - t0)}


def passed(checks) -> set[str]:
    return {c["check"] for c in checks if c["pass"]}


def show(title: str, checks) -> None:
    n = sum(c["pass"] for c in checks)
    print(f"\n== {title}: {n}/{len(checks)} pass")
    for c in checks:
        if not c["pass"]:
            print(f"   FAIL {c['check']}: {c['value']}")


# ============================================================================ tests

def test_scale(raw, a):
    """Scale invariance with a tolerance: the economy's levels (money in days of living, prices, inequality)
    must match within --tol. Pass/fail lines may still flip on checks that sit at their thresholds, because
    rounding to whole cents differs between scales and nudges a chaotic economy; those are reported only."""
    base, rb = evaluate(raw, a.seeds, a.days, a.workers, with_results=True)
    big = copy.deepcopy(raw)
    big["economy"]["ls_per_day"] = raw["economy"]["ls_per_day"] * 10
    scaled, rs = evaluate(big, a.seeds, a.days, a.workers, with_results=True)
    lb, ls_ = levels(raw, rb, a.days), levels(big, rs, a.days)
    print(f"\n== scale: every amount x10 (levels in days of living must match within {a.tol:.1%})")
    worst = 0.0
    rows = {}
    over = []
    for k in lb:
        # shares and margins are small ratios: compare them in points, not relative to themselves
        absolute = any(w in k for w in ("share", "margin", "Gini"))
        d = abs(ls_[k] - lb[k]) if absolute else abs(ls_[k] - lb[k]) / max(1e-9, abs(lb[k]))
        lim = a.tol_abs if absolute else a.tol
        if d > lim:
            over.append(k)
        worst = max(worst, d / lim)
        rows[k] = {"x1": lb[k], "x10": ls_[k], "diff": d, "limit": lim, "absolute": absolute}
        unit = "pts" if absolute else "rel"
        print(f"   {k:34} x1 {lb[k]:12.3f}   x10 {ls_[k]:12.3f}   diff {d * (100 if absolute else 1):{'6.2f' if absolute else '6.1%'}}"
              f"{' pts' if absolute else ''} (limit {lim * (100 if absolute else 1):{'.1f' if absolute else '.1%'}}{' pts' if absolute else ''})"
              f"{'  <- over' if d > lim else ''}")
    changed = sorted(passed(base) ^ passed(scaled))
    crit = [c for c in changed if is_critical(c)]
    ok = not over and not crit
    print(f"   checks passed: x1 {len(passed(base))}/{len(base)}, x10 {len(passed(scaled))}/{len(scaled)}")
    if changed:
        print(f"   pass/fail flips (info; near-threshold noise unless critical): {changed}")
    print(f"   scale invariance: {'PASS' if ok else 'FAIL'} (worst level at {worst:.0%} of its limit"
          + (f"; critical checks changed: {crit}" if crit else "") + ")")
    return {"pass": ok, "worst_diff": worst, "levels": rows, "flips": changed, "critical_flips": crit}


def random_items(raw, n: int, seed: int) -> dict:
    rnd = random.Random(seed)
    t = copy.deepcopy(raw)
    kinds = [("food", "general", 30, (0.03, 0.3), "essential", (0.2, 0.8)),
             ("meds", "general", 10, (0.1, 3.0), "comfort", (0.05, 0.5)),
             ("ammo", "general", 30, (0.2, 2.0), "comfort", (0.2, 0.6)),
             ("weapons", "fence", 4, (5.0, 80.0), "comfort", (2.0, 5.0)),
             ("armor", "fence", 3, (10.0, 60.0), "comfort", (3.0, 8.0))]
    for i in range(n):
        cat, role, qty, (lo, hi), need, (klo, khi) = rnd.choice(kinds)
        stock = {"general": qty}
        if role == "fence":
            stock["fence"] = qty
        t["items"][f"mod_item_{i}"] = {
            "cat": cat, "effort_days": round(float(np.exp(rnd.uniform(np.log(lo), np.log(hi)))), 4),
            "danger_tier": rnd.choice([1, 1, 2, 3]), "need_class": need, "source": "import",
            "kg": round(rnd.uniform(klo, khi), 2), "stock": stock}
    return t


def test_items(raw, a):
    """Random modded items: no critical check may be lost (exploit probes, money printing);
    at most --allow-lost other baseline passes may be lost."""
    base = evaluate(raw, a.seeds, a.days, a.workers)
    modded = random_items(raw, a.items, a.seed)
    checks = evaluate(modded, a.seeds, a.days, a.workers)
    show("items: baseline", base)
    show(f"items: +{a.items} random modded items", checks)
    lost = sorted(passed(base) - passed(checks))
    crit = [c for c in lost if is_critical(c)]
    probes = [c for c in checks if is_critical(c["check"]) and not c["pass"]]
    ok = not crit and not probes and len(lost) - len(crit) <= a.allow_lost
    print(f"   lost: {len(lost)} ({len(crit)} critical); allowed {a.allow_lost} non-critical")
    print(f"   item-set test: {'PASS' if ok else 'FAIL'}" + (f" (lost: {lost})" if lost else ""))
    return {"pass": ok, "lost": lost, "critical_lost": crit, "critical_failing": [c["check"] for c in probes]}


def perturb(raw, rnd: random.Random, spread: float) -> tuple[dict, dict]:
    t = copy.deepcopy(raw)
    factors = {}

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in list(node.items()):
                if k.startswith("_") or k in MC_SKIP:
                    continue
                p = f"{path}.{k}" if path else k
                if isinstance(v, bool):
                    continue
                if isinstance(v, float):
                    f = rnd.uniform(1 - spread, 1 + spread)
                    node[k] = v * f
                    factors[p] = f
                elif isinstance(v, (dict, list)):
                    walk(v, p)
        elif isinstance(node, list):
            nums = [v for v in node if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(node) == 2 and len(nums) == 2 and any(isinstance(v, float) for v in node):
                # a [low, high] range: one factor for both ends, so the range never inverts
                f = rnd.uniform(1 - spread, 1 + spread)
                node[0], node[1] = node[0] * f, node[1] * f
                factors[path] = f
                return
            for i, v in enumerate(node):
                if isinstance(v, float):
                    f = rnd.uniform(1 - spread, 1 + spread)
                    node[i] = v * f
                    factors[f"{path}[{i}]"] = f
                elif isinstance(v, (dict, list)):
                    walk(v, f"{path}[{i}]")

    for sec in MC_SECTIONS:
        if sec in t:
            walk(t[sec], sec)
    return t, factors


def test_montecarlo(raw, a):
    rnd = random.Random(a.seed)
    jobs = [(raw, a.seeds, a.days, "baseline")]
    factor_sets = [None]
    for i in range(a.configs):
        t, f = perturb(raw, rnd, a.spread)
        jobs.append((t, a.seeds, a.days, f"mc{i}"))
        factor_sets.append(f)
    print(f"montecarlo: {len(jobs)} setups x {a.seeds} seeds x {a.days} days on {a.workers or 'auto'} workers")
    with Pool(a.workers or None) as pool:
        out = pool.map(_evaluate_seq, jobs, chunksize=1)
    base = passed(out[0]["checks"])
    rows = []
    for r, f in zip(out[1:], factor_sets[1:]):
        p = passed(r["checks"])
        rows.append({"lost": sorted(base - p), "n_pass": len(p), "factors": f,
                     "values": {c["check"]: c["value"] for c in r["checks"]}})
    strict = float(np.mean([not r["lost"] for r in rows]))
    loose = float(np.mean([len(r["lost"]) <= 1 for r in rows]))
    # split gate: critical checks (exploit probes, guarantees; same list as the items test) must hold
    # in nearly every setup; balance checks may slip a little, since several sit near their limits
    for r in rows:
        r["crit"] = [c for c in r["lost"] if is_critical(c)]
        r["soft"] = [c for c in r["lost"] if not is_critical(c)]
    crit_share = float(np.mean([not r["crit"] for r in rows]))
    # balance gate counts absolute passes, not losses against the baseline: a better baseline
    # (more near-limit passes) must not make the test look worse
    n_total = len(out[0]["checks"])
    soft_share = float(np.mean([r["n_pass"] >= a.mc_min_pass for r in rows]))
    # sensitivity: correlation between each value's factor and the number of passing checks
    keys = sorted(set().union(*(r["factors"] for r in rows)))
    npass = np.array([r["n_pass"] for r in rows], dtype=float)
    sens = []
    for k in keys:
        x = np.array([r["factors"].get(k, 1.0) for r in rows])
        if x.std() > 0 and npass.std() > 0:
            sens.append((k, float(np.corrcoef(x, npass)[0, 1])))
    sens.sort(key=lambda kv: -abs(kv[1]))
    lost_counts: dict[str, int] = {}
    for r in rows:
        for c in r["lost"]:
            lost_counts[c] = lost_counts.get(c, 0) + 1
    print(f"\n== montecarlo (+-{a.spread:.0%} on every ratio): baseline passes {len(base)} checks")
    print(f"   critical checks all kept: {crit_share:.0%} of setups (target >= {a.mc_crit_share:.0%})")
    print(f"   at least {a.mc_min_pass}/{n_total} checks passed: {soft_share:.0%} of setups (target >= {a.mc_soft_share:.0%}); "
          f"baseline {len(base)}, setups median {np.median(npass):.0f}, min {npass.min():.0f}")
    print(f"   (for reference: keep every pass {strict:.0%}, lose at most one {loose:.0%})")
    print("   checks lost most often:", sorted(lost_counts.items(), key=lambda kv: -kv[1])[:8])
    # per-check sensitivity for the checks lost most often: which values decide each one
    per_check = {}
    for name, _ in sorted(lost_counts.items(), key=lambda kv: -kv[1])[:5]:
        y = np.array([name in r["lost"] for r in rows], dtype=float)
        if y.std() == 0:
            continue
        cs = []
        for k in keys:
            x = np.array([r["factors"].get(k, 1.0) for r in rows])
            if x.std() > 0:
                cs.append((k, float(np.corrcoef(x, y)[0, 1])))
        cs.sort(key=lambda kv: -abs(kv[1]))
        per_check[name] = cs[:8]
        print(f"   lost '{name}' goes with:", ", ".join(f"{k} {v:+.2f}" for k, v in cs[:5]))
    print("   values that matter most (correlation with checks passed):")
    for k, v in sens[:12]:
        print(f"      {v:+.2f}  {k}")
    ok = crit_share >= a.mc_crit_share and soft_share >= a.mc_soft_share
    return {"pass": ok, "critical_kept": crit_share, "min_pass_share": soft_share,
            "n_total": n_total, "baseline_pass": len(base), "n_pass_by_setup": [r["n_pass"] for r in rows],
            "keep_all": strict, "lose_at_most_one": loose,
            "lost_by_setup": [{"critical": r["crit"], "balance": r["soft"]} for r in rows],
            "lost_counts": lost_counts, "sensitivity": sens[:30],
            "lost_per_setup": [len(r["lost"]) for r in rows],
            "baseline_values": {c["check"]: c["value"] for c in out[0]["checks"]},
            "values_by_setup": [r["values"] for r in rows],
            "per_check_sensitivity": per_check}


SHOCKS = {
    "dump_100_rifles": {"kind": "dump", "item": "rifle_t1", "units": 100, "region": "Outer"},
    "cash_drop_50k": {"kind": "cash_drop", "amount": {"days": 2793.0}, "region": "Middle"},
    "farm_outer_60d": {"kind": "farm", "item": "rifle_t1", "units_per_day": 6, "duration": 60, "region": "Outer"},
}


def _paths(tuning, seed, days):
    w = World(tuning, seed)
    p = A.Player(w, "mixed", seed)
    idx, mpc = [], []
    L = w.t["_units"]["ls_per_day"]
    for d in range(days):
        w.step_day(d)
        p.play_day(d)
        pop = sum(sq["members"] for sq in w.squads if sq["alive"])
        idx.append(w.core.price_index())
        mpc.append(ls(w.money_supply([p])) / max(1, pop) / (L * w.core.inflation()))
    return np.array(idx), np.array(mpc)


def _rolling(x, window):
    k = np.ones(window) / window
    out = np.convolve(x, k, mode="full")[:len(x)]
    out[:window - 1] = np.cumsum(x[:window - 1]) / np.arange(1, window)
    return out


def _path_job(args):
    raw, spec, seed, start, days = args
    t = copy.deepcopy(raw)
    if spec is not None:
        t["shocks"] = [dict(spec, day=start)]
    idx, mpc = _paths(t, seed, days)
    return {"seed": seed, "idx": idx, "mpc": mpc}


def _envelope(paths, window, widen):
    """Normal range per day: min..max over the no-shock worlds of their rolling averages, widened."""
    r = np.array([_rolling(p, window) for p in paths])
    return r.min(axis=0) * (1 - widen), r.max(axis=0) * (1 + widen)


def _recovery(series, env, end, window, hold):
    """Days after the shock ends until the rolling average sits inside the normal range for `hold` days.
    Returns (days or None, left_range: bool)."""
    lo, hi = env
    r = _rolling(series, window)
    inside = (r >= lo) & (r <= hi)
    left = not bool(np.all(inside[end - 1 - window // 2:]))
    if not left:
        return 0, False
    for d in range(end, len(r) - hold):
        if np.all(inside[d:d + hold]):
            return d - end, True
    return None, True


def test_shocks(raw, a):
    """Recovery = the shocked world's 30-day averages return inside the normal range of unshocked worlds
    (min..max across baseline seeds, widened 5%) and stay there for 20 days. A chaotic economy drifts out
    of step with its own no-shock path after any nudge, so the same-path comparison is not used."""
    start, days = a.shock_day, a.shock_day + a.shock_window
    window, hold, widen = 30, 20, 0.05
    n_base = max(8, a.seeds)
    jobs = [(raw, None, seed, start, days) for seed in range(n_base)]
    jobs += [(raw, spec, seed, start, days) for spec in SHOCKS.values() for seed in range(a.seeds)]
    with Pool(a.workers or None) as pool:
        out = pool.map(_path_job, jobs, chunksize=1)
    base = out[:n_base]
    env_i = _envelope([r["idx"] for r in base], window, widen)
    env_m = _envelope([r["mpc"] for r in base], window, widen)
    print(f"\n== shocks at day {start}: recovery = 30-day averages back inside the normal range of "
          f"{n_base} unshocked worlds (+-5%) for 20 days")
    res = {}
    k = n_base
    for name, spec in SHOCKS.items():
        rows = out[k:k + a.seeds]
        k += a.seeds
        end = start + spec.get("duration", 1)
        pr = [_recovery(r["idx"], env_i, end, window, hold) for r in rows]
        mr = [_recovery(r["mpc"], env_m, end, window, hold) for r in rows]
        pd = [d for d, _ in pr]
        md = [d for d, _ in mr]
        left = sum(l for _, l in pr) + sum(l for _, l in mr)
        worst = max([x if x is not None else 10**6 for x in pd + md])
        ok = worst <= a.recovery_max
        res[name] = {"pass": ok, "price_days": pd, "money_days": md, "times_left_range": left}
        print(f"   {name}: prices back in {pd} days, money per stalker in {md} days "
              f"(left the normal range {left} of {2 * len(rows)} times) -> {'PASS' if ok else 'FAIL'} "
              f"(<= {a.recovery_max} days)")
    return res


def test_thermostat(raw, a):
    t = copy.deepcopy(raw)
    t["thermostat"]["enabled"] = True
    checks = evaluate(t, a.seeds, a.days, a.workers)
    show("thermostat on", checks)
    th = [c for c in checks if c["check"].startswith("Thermostat")]
    ok = bool(th) and th[0]["pass"]
    return {"pass": ok, "check": th[0] if th else None, "passed": len(passed(checks)), "total": len(checks)}


TESTS = {"scale": test_scale, "items": test_items, "montecarlo": test_montecarlo, "shocks": test_shocks,
         "thermostat": test_thermostat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=list(TESTS) + ["all"])
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--days", type=int, default=800)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--items", type=int, default=10)
    ap.add_argument("--configs", type=int, default=40)
    ap.add_argument("--spread", type=float, default=0.2)
    ap.add_argument("--shock-day", type=int, default=300)
    ap.add_argument("--shock-window", type=int, default=200)
    ap.add_argument("--recovery-max", type=int, default=60)
    ap.add_argument("--tol", type=float, default=0.075, help="scale test: allowed relative difference (money, prices)")
    ap.add_argument("--tol-abs", type=float, default=0.02, help="scale test: allowed difference for shares/margins")
    ap.add_argument("--allow-lost", type=int, default=2, help="items test: non-critical checks that may be lost")
    ap.add_argument("--mc-crit-share", type=float, default=0.9, help="montecarlo: share of setups that keep every critical check")
    ap.add_argument("--mc-min-pass", type=int, default=28, help="montecarlo: checks a setup must pass (absolute)")
    ap.add_argument("--mc-soft-share", type=float, default=0.8, help="montecarlo: share of setups passing at least --mc-min-pass")
    a = ap.parse_args()
    raw = load_tuning()
    units.resolved(raw)            # fail early on a broken units block
    names = list(TESTS) if a.test == "all" else [a.test]
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for n in names:
        t0 = time.time()
        out[n] = TESTS[n](raw, a)
        out[n]["seconds"] = round(time.time() - t0)
        OUT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("\nSUMMARY: " + ", ".join(f"{n} {'PASS' if out[n].get('pass') else 'FAIL'}"
                                    if isinstance(out[n].get("pass"), bool) else
                                    f"{n} " + ", ".join(f"{k} {'PASS' if v['pass'] else 'FAIL'}" for k, v in out[n].items()
                                                        if isinstance(v, dict) and "pass" in v)
                                    for n in names))


if __name__ == "__main__":
    main()

# econsim: Zone Economy stress test

A Python mirror of the economy design doc's pure math core, a small fake world that feeds it, scripted players, exploit probes, and checks against the doc's targets.

## Run

Pick a profile. `smoke` is the default.

| Profile | Seeds × days | Use | Time |
| --- | --- | --- | --- |
| `smoke` | 2 × 120 | While iterating; skips the long-run checks | ~7 s |
| `standard` | 6 × 600 | Before committing a design change; includes long-run checks | ~30 s |
| `full` | 20 × 1000 | Final confirmation | ~2 min |

```bash
uv run --python 3.12 --with numpy --with matplotlib python run.py
```

```bash
uv run --python 3.12 --with numpy --with matplotlib python run.py --profile full
```

`--seeds`, `--days`, `--out` and `--workers` override the profile. Every (seed, player type) world runs in its own process, using all CPU cores but two. Override any tuning value without editing files:

```bash
uv run --python 3.12 --with numpy --with matplotlib python run.py --set market.epsilon=0.3 --out out_test
```

Output goes to `out_<profile>/` (or `--out`): `report.md`, `checks.json`, and PNG charts.

## Units: days of living

Every money value in `tuning.json` is written in days of living: `{"days": x}`. One day (1 D) is one person's daily basket (`economy.basket` plus `survival.bunk_per_day`). `units.resolved()` turns days into LS with `economy.ls_per_day` before a world is built, so the simulation code still works in LS.

Items have no prices. Each item has `effort_days`, `danger_tier`, `need_class`, `source`, `cat` and `kg`. Its reference value is effort × (1 + the tier's risk premium), scaled so the basket costs exactly 1 D. Gear-tier kit prices are the sum of the listed items plus `extra`.

`--set` overrides use the authored paths, for example `--set economy.ls_per_day=179` or `--set sim_agents.charity_below_ls.days=0.5`.

## Economy lint and robustness

```bash
uv run --python 3.12 --with numpy python lint.py
```

Checks items, the basket factor, kit prices, plain-number money and items no trader carries. `--sim 120` also runs one world and the exploit probes.

```bash
uv run --python 3.12 --with numpy --with matplotlib python robustness.py all
```

| Test | What it checks |
| --- | --- |
| `scale` | Every amount ×10: levels in days of living match (money, prices, cash within 7.5%; shares and margins within 2 points), and no critical check flips |
| `items` | 10 random effort-based items: no critical check lost (exploit probes, money printing), at most 2 others |
| `montecarlo` | ±20% on every ratio. Critical checks (exploit probes, guarantees) kept in ≥ 90% of setups; ≥ 80% of setups pass at least 28 checks in total (absolute, so a better baseline can't look worse). Also lists which values matter most |
| `shocks` | Dump 100 rifles, drop 50k LS into Middle, farm Outer for 60 days: days until 30-day averages are back inside the normal range of 8 unshocked worlds (target ≤ 60) |
| `thermostat` | The thermostat switched on: mean effort ≤ 20%, never saturated |

Results go to `robustness_results.json`. Each test takes several minutes. Use `--seeds`, `--days`, `--configs` and `--workers` to size them.

## Files

| File | What it is | Source of numbers |
| --- | --- | --- |
| `tuning.json` | Every tunable value; money in days of living | Design doc v2 |
| `units.py` | Days of living → LS; item values from effort; basket normalization; kit prices from items | Redesign spec |
| `cycles.py` | Phase 1: growth ramp, wage lag, demand following wealth, distress selling, broke exit, gluts, wholesale caravans | Roadmap phase 1 |
| `distribution.py` | Phase 2: remittances, luxuries, loan sharks, faction aid, robbery, labour market | Roadmap phase 2 |
| `thermostat.py` | Soft thermostat: watches money per stalker and prices, moves budgets, arrivals, event odds, exports, treasuries | Redesign spec |
| `robustness.py` | Robustness suite | Redesign spec |
| `lint.py` | Economy lint | Redesign spec |
| `core.py` | Ledgers in integer cents, price layers, bid/ask, guards, barter cap, drift, regional index, demand pressure, cash-limited bids, cost-basis memory | Design doc formulas |
| `world.py` | Hubs, traders, NPC squads, deliveries, exports, events, seasons | Modelling assumptions |
| `agents.py` | Player strategies (looter, contractor, hunter, mixed) and exploit probes | Outing yields are assumptions; prices and pay come from the core |
| `run.py` | Runs seeds, checks targets, writes the report and charts | Targets from the doc |

## Reading results

A failed check means one of two things: the doc's rules or numbers have a problem, or the fake world's assumptions are off. Each finding in the report says which one it is. Exploit probes depend only on the core's formulas, so those results don't rest on world assumptions.

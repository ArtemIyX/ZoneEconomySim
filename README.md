<div align="center">

  <!-- Replace the placeholder below with <img src="docs/images/header.png" alt="Zone Economy stress test banner">. -->
  <p><em>Header image placeholder</em></p>

  <h1>econsim</h1>
  <p>Zone Economy stress test</p>

  <p>
    <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white">
    <img alt="Simulation: seeded worlds" src="https://img.shields.io/badge/Simulation-Seeded%20worlds-0F766E">
    <img alt="Outputs: reports and charts" src="https://img.shields.io/badge/Outputs-Reports%20%26%20charts-7C3AED">
  </p>

  <p>
    <a href="#model">Model</a> ·
    <a href="#quick-start">Quick start</a> ·
    <a href="#configuration">Configuration</a> ·
    <a href="#results-gallery">Results gallery</a> ·
    <a href="#robustness-suite">Robustness suite</a>
  </p>

</div>

> [!CAUTION]
> ```diff
> - Simulation only. This repository does not implement a game system.
> ```

**econsim** is a Python harness for testing the math and tuning of the Zone Economy design. It feeds a standalone pricing and trade core with simulated traders, NPC squads, market events, and scripted player behavior. Runs compare outcomes across seeds against targets for prices, player progression, money supply, and trade margins.

## Model

### Trading rules

[`core.py`](core.py) holds trader inventory, cash, and transaction ledgers. It stores money in integer cents and prices goods using reference value, condition, inflation, regional baselines and events, and demand pressure. Trader quotes also account for stock, pricing drift, acquisition cost, and bid–ask spread. Guards limit same-hub resale and barter loops. Buyer liquidity can also constrain bids.

### Simulated world

The six regional hubs have different prices, risk, and access to goods. The world supplies seasonal signals, trader restocks, exports, and NPC demand. The living-economy layer models local production, hub power outages, trade orders, squad turnover, and expeditions.

- **Boom and bust cycles** model growth in population and outside budgets, wages that lag living costs, delayed production responses, distress selling, gluts, and wholesale caravans.
- **Wealth distribution** builds on the cycles layer with remittances, luxury spending, loans, faction aid, robbery, and wages that respond to local labour supply.
- **Optional thermostat** watches smoothed basket prices and real money per stalker. It makes bounded adjustments to outside budgets, arrivals, shortage and glut odds, exports, and faction spending. The default tuning leaves it off.

### Players and checks

Each seed runs six strategies in independent worlds. Looter, contractor, and hunter each favor one activity. Mixed balances those activities, hoarder follows the mixed activity mix without voluntary spending, and smuggler trades across hubs.

The mixed worlds supply most economy telemetry and periodically probe transaction loops, including same-trader resale, trading across counters in one hub, barter, and cross-hub margins after travel and risk. The analyzer also checks cash-to-digital exchange, business-share payback, and bounty timing. The pricing and payment formulas come from the economy design. Outing yields, NPC counts, and event odds are modeling assumptions.

## Quick start

From the repository root, use `uv` to run with Python 3.12, NumPy, and Matplotlib. The first command uses the default smoke profile.

```bash
uv run --python 3.12 --with numpy --with matplotlib python run.py
```

| Profile | Seeds | Days per world | Default output | Use |
| --- | ---: | ---: | --- | --- |
| `smoke` | 2 | 120 | `out_smoke/` | Quick iteration. Skips the long-run checks. |
| `standard` | 6 | 600 | `out_standard/` | Baseline for evaluating a design change. Includes long-run checks. |
| `full` | 20 | 1,000 | `out_full/` | Longer run with more seeds. |

```bash
uv run --python 3.12 --with numpy --with matplotlib python run.py --profile standard
uv run --python 3.12 --with numpy --with matplotlib python run.py --profile full
```

Use `--seeds` and `--days` to override the profile. Keep enough days to cover the configured progression and spending checkpoints. `--out` takes a directory name next to `run.py`. `--workers 1` runs jobs sequentially. By default, the process count is two fewer than the detected CPU count, with a minimum of one and a maximum of the number of jobs.

## Configuration

Edit [`tuning.json`](tuning.json) for a persistent change. For a single run, repeat `--set dotted.path=value` with a JSON value at each path. The runner applies overrides before resolving monetary units.

```bash
uv run --python 3.12 --with numpy --with matplotlib python run.py --set market.epsilon=0.3 --out out_test
uv run --python 3.12 --with numpy --with matplotlib python run.py --profile standard --set thermostat.enabled=true --out out_thermostat
```

### Days of living

**1 D** is the cost of one person's daily survival basket plus a bunk at reference prices. The default basket is three bread, one canned food, and three water. The default conversion is **1 D = 17.9 LS**.

- Author money values as `{"days": x}`. Use `--set economy.ls_per_day=179` to change the conversion or `--set sim_agents.charity_below_ls.days=0.5` to change an individual amount.
- Describe items with `effort_days`, `danger_tier`, `need_class`, `source`, `cat`, and `kg`. Reference value starts at effort × (1 + the danger tier's risk premium). Basket normalization scales item values so the basket plus bunk totals 1 D.
- Kit prices come from the listed items and the tier's `extra` allowance. [`units.py`](units.py) resolves the authored values into LS before the simulation runs.

## Reading results

- **`report.md`** lists pass/fail checks and supporting figures such as time to wealth targets, income shares, trader cash, unmet NPC needs, and money flows.
- **`checks.json`** records the check name, observed value, target, pass flag, and any attached note. Compare this file across runs with the same seed count and day horizon when testing a tuning change.
- **PNG charts** show trends and variation that a single check can hide. Some show cross-seed summaries, while the cycles, distribution, and thermostat charts also expose individual seed traces.

A failed check means the run missed its configured target. Use the check and supporting telemetry to investigate whether it reflects a pricing or tuning problem, or sensitivity to assumptions such as event frequency and NPC demand. Quote-based probes exercise the core's pricing rules against market states that the simulated world supplies.

## Results gallery

The simulation charts come from the `standard` profile, with 6 seeds and 600 simulated days per strategy. The baseline passed **35 of 39 checks**. A second run with `thermostat.enabled=true` passed **36 of 40 checks**, including the thermostat check. Both runs missed targets for declines in real money supply and player wealth, money cycle frequency, and time NPCs spent broke.

### Zone price index

The line is the daily median across seeds, and the shaded area covers the 10th–90th percentiles. The chart guides show the general price band. With cycles enabled, the analyzer instead checks against the cycle-specific band of 0.55–2.00.

![Zone price index with the median and 10th–90th percentiles across six seeds](docs/images/price_index.png)

### Strategy net worth

![Median net worth by player strategy on a log scale, with design pacing targets](docs/images/networth.png)

### Income mix

![Mixed-player income shares by source against the maximum-share target](docs/images/income_share.png)

### Cross-hub margins

![Distribution of cross-hub probe margins after travel and risk](docs/images/cross_hub.png)

### Money supply

![Nominal and inflation-adjusted money supply, with a cross-seed range for real money](docs/images/money_supply.png)

### Player liquid wealth

![Cash and bank balances in real LS for mixed and hoarder players, with the soft cap](docs/images/player_wealth.png)

### Boom and bust cycles

![World money, basket and item prices, distress sales, NPC population, and wallet inequality](docs/images/cycles.png)

### Wealth distribution

![NPC wealth percentiles, faction treasuries, wallet inequality, and regional wage multipliers](docs/images/distribution.png)

### Thermostat response

This chart is from the second standard run. It shows smoothed money per stalker and basket prices, their target bands, and the controller's response.

![Thermostat inputs and controller outputs in the thermostat-enabled run](docs/images/thermostat.png)

### Monte Carlo robustness

The [Monte Carlo run](#robustness-suite) passed both acceptance criteria. All **40 of 40** perturbed configurations retained every critical check the baseline passed. **38 of 40** passed at least 28 checks. Each configuration used 3 seeds and 600 simulated days per strategy. The median configuration passed 30 checks, compared with 35 for the baseline.

![Monte Carlo acceptance rates and distribution of checks passed across 40 configurations](docs/images/montecarlo.png)

## Economy lint

```bash
uv run --python 3.12 --with numpy python lint.py
uv run --python 3.12 --with numpy python lint.py --sim 120
```

Lint checks item metadata, money notation, basket normalization, kit prices, and trader coverage. With `--sim` it also runs one mixed-player world and samples round-trip, same-hub, and capped barter probes.

## Robustness suite

[`robustness.py`](robustness.py) tests whether the rules hold after changes to the currency scale, item catalog, tuning ratios, or world conditions. It writes `robustness_results.json` next to the script and updates the entries for the tests selected.

```bash
uv run --python 3.12 --with numpy --with matplotlib python robustness.py all
uv run --python 3.12 --with numpy --with matplotlib python robustness.py montecarlo --configs 40 --seeds 3 --days 600
```

| Test | Default experiment and acceptance criteria |
| --- | --- |
| `scale` | Multiply LS per day by 10. Money and price levels measured in days of living must match within 7.5%, shares, margins, and Gini within 2 percentage points, and critical check results must agree. |
| `items` | Add 10 randomized effort-based items with trader stock. All critical checks must pass in the modified setup, which may lose at most two other baseline passes. |
| `montecarlo` | Sample 40 configurations with up to ±20% variation in selected settings. At least 90% must keep all baseline critical passes, and at least 80% must pass 28 or more checks. The output includes sensitivity rankings. |
| `shocks` | Dump 100 rifles in Outer, drop roughly 50,000 LS into Middle, or farm Outer for 60 days. After each shock, the 30-day averages for prices and money per stalker should return to the unshocked range within 60 days and stay in range for 20 days. |
| `thermostat` | Enable the thermostat. Mean effort must stay at or below 20%, with at most 1% of samples at or above 95% effort. |

Select a single test by name. Use `--seeds`, `--days`, `--configs`, and `--workers` to size experiments. The shock test uses `--shock-day` and `--shock-window` for its timeline.

## Source map

| File | Responsibility |
| --- | --- |
| [`tuning.json`](tuning.json) | Authored item catalog, geography, market rules, scenario settings, and check targets. |
| [`units.py`](units.py) | Money and item value conversion, basket normalization, and kit pricing. |
| [`core.py`](core.py) | Trader ledgers, price layers, quotes, guardrails, and trade execution. |
| [`world.py`](world.py) | World initialization, daily simulation, trade hubs, deliveries, exports, and events. |
| [`living.py`](living.py) | NPC archetypes and turnover, shopping, production, hub power, and trade orders. |
| [`cycles.py`](cycles.py) | Population and budget growth, lagged wages and supply, distress sales, gluts, and caravans. |
| [`distribution.py`](distribution.py) | Remittances, luxury spending, loan sharks, faction aid, robbery, and labour markets. |
| [`thermostat.py`](thermostat.py) | Optional feedback controller for prices and money per stalker. |
| [`agents.py`](agents.py) | Scripted player strategies, progression, and economy probes. |
| [`run.py`](run.py) | Run profiles, worker scheduling, target analysis, reports, and PNG charts. |
| [`lint.py`](lint.py) | Tuning diagnostics and optional short simulation probes. |
| [`robustness.py`](robustness.py) | Scaling, item changes, sensitivity, shocks, and thermostat experiments. |

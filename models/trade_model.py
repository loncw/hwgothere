"""Two-good, two-group economy over many years: what are trade and storage worth?

Scenarios:
  0. steady_split         - split time 50/50, no trade, every harvest is normal (no luck)
  1. specialise_no_trade - each household makes only its own product and eats only that
  2. split_no_trade       - each household splits its time between both products
  3. specialise_and_trade - each household makes only its own product, then
                            trades at the exchange rate that clears the market
  4. trade_and_store      - as 3, but after trading a household can put some of
                            its basket aside for next year. Storage loses
                            `storage.loss` of its value and must be eaten (or
                            traded) the following year: it can't be stored again.
  5. split_and_store      - as 2 (no trade), but with the same storage option as 4

Scenarios 1-5 face the same random harvests (see harvest_variation in inputs.yaml).

Run:  python models/trade_model.py [path/to/inputs.yaml]
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "outputs"

SCENARIOS = {
    "steady_split": "0. Split time, steady harvests",
    "specialise_no_trade": "1. Specialise, no trade",
    "split_no_trade": "2. Split time, no trade",
    "specialise_and_trade": "3. Specialise + trade",
    "trade_and_store": "4. Trade + store",
    "split_and_store": "5. Split time + store",
}
NORMAL = {"a": 1.0, "b": 1.0}


# ---------------------------------------------------------------- economics
def utility(a, b, u):
    return u["weight_a"] * a ** u["rho"] + u["weight_b"] * b ** u["rho"]


def produce(group, share_own, harvest):
    """Output of one household that spends `share_own` of its time on its own
    product, in a year with harvest factors `harvest` = {"a": .., "b": ..}."""
    own = group["specialises_in"]
    other = "b" if own == "a" else "a"
    time = {own: share_own, other: 1 - share_own}
    return tuple(time[p] * group["max_output"][p] * harvest[p] for p in ("a", "b"))


def demand(rate, endowment, u):
    """Best (a, b) a household can get by trading what it owns, when 1 a swaps for `rate` b."""
    a0, b0 = endowment
    wealth = rate * a0 + b0  # everything valued in units of b
    # From the first-order conditions: a/b = (w_a / (w_b * rate)) ^ (1 / (1 - rho))
    ratio = (u["weight_a"] / (u["weight_b"] * rate)) ** (1 / (1 - u["rho"]))
    b = wealth / (rate * ratio + 1)
    return ratio * b, b


def exchange_rate(groups, endowments, u):
    """How many b one a swaps for, such that total demand for a equals total supply."""
    def excess_a(r):
        return sum(g["households"] * (demand(r, endowments[n], u)[0] - endowments[n][0])
                   for n, g in groups.items())

    lo, hi = 1e-6, 1e6  # excess demand for a falls as its price rises
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if excess_a(mid) > 0 else (lo, mid)
    return (lo * hi) ** 0.5


def trade(groups, holdings, u):
    rate = exchange_rate(groups, holdings, u)
    return rate, {n: demand(rate, holdings[n], u) for n in groups}


def amount_to_store(basket, normal, keep, rho, cap):
    """How much of one good to put aside for next year.

    Store until the last unit eaten today is worth the same as the `keep`
    share of it that survives to next year, assuming next year is a normal one:
        MU(basket - s) = keep * MU(normal + keep * s),   MU(x) ~ x^(rho - 1)
    """
    def gap(s):  # >0 means eating today is still worth more than storing
        return (basket - s) ** (rho - 1) - keep * (normal + keep * s) ** (rho - 1)

    if keep <= 0 or cap <= 0 or gap(0) >= 0:
        return 0.0
    lo, hi = 0.0, min(cap, basket * (1 - 1e-9))
    if gap(hi) <= 0:
        return hi
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return lo


def harvests(cfg):
    """One harvest factor per product per year."""
    rng = np.random.default_rng(cfg.get("seed"))
    var = cfg.get("harvest_variation", {})
    n = cfg.get("years", 1)
    return pd.DataFrame({
        f"harvest_{p}": rng.uniform(1 - var.get(p, 0), 1 + var.get(p, 0), n)
        for p in ("a", "b")
    }, index=pd.RangeIndex(1, n + 1, name="year"))


def row(year, key, name, g, made, eaten, u, stored=(0.0, 0.0)):
    return dict(year=year, scenario=key, group=name, households=g["households"],
                produced_a=made[0], produced_b=made[1],
                consumed_a=eaten[0], consumed_b=eaten[1],
                stored_a=stored[0], stored_b=stored[1],
                utility_per_household=utility(*eaten, u))


def run_simple(cfg, h):
    """Scenarios 0-3: no storage, so each year stands on its own."""
    groups, u = cfg["groups"], cfg["utility"]
    rows, rates = [], []
    for year, r in h.iterrows():
        luck = {"a": r.harvest_a, "b": r.harvest_b}
        for key, harvest, share, traded in [
            ("steady_split", NORMAL, cfg["split_time_share"], False),
            ("specialise_no_trade", luck, 1.0, False),
            ("split_no_trade", luck, cfg["split_time_share"], False),
            ("specialise_and_trade", luck, 1.0, True),
        ]:
            made = {n: produce(g, share, harvest) for n, g in groups.items()}
            if traded:
                rate, eaten = trade(groups, made, u)
                if key == "specialise_and_trade":
                    rates.append(rate)
            else:
                eaten = made
            rows += [row(year, key, n, g, made[n], eaten[n], u) for n, g in groups.items()]
    return rows, rates


def run_storage(cfg, h, loss, traded=True):
    """Scenario 4 (traded) or 5 (split time, no trade): put some aside for next year.
    Stock lasts one year only."""
    groups, u = cfg["groups"], cfg["utility"]
    keep = 1 - loss
    share = 1.0 if traded else cfg["split_time_share"]
    key = "trade_and_store" if traded else "split_and_store"
    normal = {n: produce(g, share, NORMAL) for n, g in groups.items()}  # a normal year's basket
    if traded:
        _, normal = trade(groups, normal, u)
    stock = {n: (0.0, 0.0) for n in groups}  # what each household put aside last year
    rows, rates = [], []
    for year, r in h.iterrows():
        luck = {"a": r.harvest_a, "b": r.harvest_b}
        made = {n: produce(g, share, luck) for n, g in groups.items()}
        old = {n: (keep * stock[n][0], keep * stock[n][1]) for n in groups}  # what survived
        holdings = {n: (made[n][0] + old[n][0], made[n][1] + old[n][1]) for n in groups}
        if traded:
            rate, basket = trade(groups, holdings, u)
            rates.append(rate)
        else:
            basket = holdings
        for n, g in groups.items():
            # Old stock can't be stored again, so only the fresh part of the basket can go back in.
            stored = tuple(amount_to_store(basket[n][i], normal[n][i], keep, u["rho"],
                                           cap=basket[n][i] - old[n][i]) for i in (0, 1))
            eaten = (basket[n][0] - stored[0], basket[n][1] - stored[1])
            rows.append(row(year, key, n, g, made[n], eaten, u, stored))
            stock[n] = stored
    return rows, rates


def run(cfg):
    if not 0 < cfg["utility"]["rho"] < 1:
        sys.exit("utility.rho must be between 0 and 1")
    h = harvests(cfg)
    rows, rates = run_simple(cfg, h)
    srows, srates = run_storage(cfg, h, cfg["storage"]["loss"])
    srows += run_storage(cfg, h, cfg["storage"]["loss"], traded=False)[0]
    h["exchange_rate"] = rates                     # units of b per unit of a, scenario 3
    h["exchange_rate_with_storage"] = srates       # scenario 4
    df = pd.DataFrame(rows + srows)
    df["scenario"] = pd.Categorical(df.scenario, categories=list(SCENARIOS), ordered=True)
    df["group"] = pd.Categorical(df.group, categories=list(cfg["groups"]), ordered=True)
    return df.sort_values(["year", "scenario", "group"]).reset_index(drop=True), h


def economy_average(df, n_years):
    """Average utility per household per year, by scenario."""
    total = (df.utility_per_household * df.households).groupby(df.scenario, observed=True).sum()
    households = df[df.year == 1].groupby("scenario", observed=True).households.sum()
    return total / households / n_years


STORAGE_PAIRS = [  # (with storage, same scenario without storage, traded?)
    ("trade_and_store", "specialise_and_trade", True),
    ("split_and_store", "split_no_trade", False),
]


def storage_sweep(cfg, h, losses):
    """Scenarios 4 and 5 rerun at different storage losses, compared with no storage."""
    base = economy_average(pd.DataFrame(run_simple(cfg, h)[0]), len(h))
    out = []
    for key, without, traded in STORAGE_PAIRS:
        for loss in losses:
            d = pd.DataFrame(run_storage(cfg, h, loss, traded)[0])
            avg = economy_average(d, len(h))[key]
            stores = ((d.stored_a + d.stored_b) > 1e-9).groupby(d.year).any().mean()
            out.append(dict(scenario=key, loss=loss, utility=avg,
                            gain_vs_no_storage=avg / base[without] - 1, years_storing=stores))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- reporting
def stored_by_year(df, key):
    """Whole-economy amounts put aside and produced each year in one scenario."""
    d = df[df.scenario == key]
    tot = pd.DataFrame({"a": d.stored_a * d.households, "b": d.stored_b * d.households,
                        "made_a": d.produced_a * d.households, "made_b": d.produced_b * d.households,
                        "year": d.year}).groupby("year").sum()
    return tot[["a", "b"]], tot[["made_a", "made_b"]].set_axis(["a", "b"], axis=1)


def summarise(df, years, cfg):
    A, B = cfg["products"]["a"], cfg["products"]["b"]
    n = len(years)
    loss = cfg["storage"]["loss"]

    print(f"\nEXCHANGE RATE over {n} years (how much {B} one {A} buys)")
    for col, label in [("exchange_rate", "trade only"), ("exchange_rate_with_storage", "trade + store")]:
        er = years[col]
        print(f"  {label:14s} average {er.mean():.3f}   lowest {er.min():.3f}   highest {er.max():.3f}"
              f"   ups and downs {er.std():.3f}")

    print(f"\nSTORAGE ({loss:.0%} lost per year, one year max)")
    for key, _, _ in STORAGE_PAIRS:
        stored, made = stored_by_year(df, key)
        print(f"  {SCENARIOS[key]}")
        print(f"    years anything was stored: {((stored.a + stored.b) > 1e-9).sum()} of {n}")
        print(f"    average put aside: {stored.a.mean():.0f} {A} ({stored.a.sum() / made.a.sum():.1%} of harvest),"
              f" {stored.b.mean():.0f} {B} ({stored.b.sum() / made.b.sum():.1%} of harvest)")
        print(f"    lost to spoilage per year: {loss * stored.a.mean():.0f} {A}, {loss * stored.b.mean():.0f} {B}")
    stored, _ = stored_by_year(df, "trade_and_store")

    print("\nFIRST 10 YEARS")
    head = years.head(10).copy()
    head[f"{A} stored (4)"] = stored.a.head(10)
    head[f"{B} stored (4)"] = stored.b.head(10)
    head = head.rename(columns={"harvest_a": f"{A} harvest", "harvest_b": f"{B} harvest",
                                "exchange_rate": "rate (trade)",
                                "exchange_rate_with_storage": "rate (store)"})
    print(head.round(2).to_string())

    print(f"\nUTILITY PER HOUSEHOLD across {n} years")
    s = (df.groupby(["scenario", "group"], observed=True).utility_per_household
           .agg(average="mean", worst_year="min", best_year="max", ups_and_downs="std"))
    s = s.rename(index=SCENARIOS, level=0)
    print(s.round(2).to_string())

    avg = economy_average(df, n)
    print("\nWHOLE ECONOMY, average utility per household per year")
    for k, label in SCENARIOS.items():
        print(f"  {label:32s} {avg[k]:6.3f}   vs split {avg[k] / avg['split_no_trade'] - 1:+6.1%}"
              f"   vs trade only {avg[k] / avg['specialise_and_trade'] - 1:+6.2%}")
    print("\n  Storage on its own:")
    for key, without, _ in STORAGE_PAIRS:
        print(f"    {SCENARIOS[key]:24s} vs {SCENARIOS[without]:24s} {avg[key] / avg[without] - 1:+.2%}")


# Reference categorical palette slots, text and grid inks
BLUE, YELLOW = "#257de0", "#f2a600"   # product a / group making a; product b / group making b
SCEN_COLOR = {
    "steady_split": "#999999",         # neutral: it's the benchmark
    "specialise_no_trade": "#f47230",  # orange
    "split_no_trade": "#00b894",       # aqua
    "specialise_and_trade": "#6a4ce2",  # violet
    "trade_and_store": "#ee7fac",       # magenta
    "split_and_store": "#008a17",       # green
}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart(df, years, sweep, cfg):
    A, B = cfg["products"]["a"], cfg["products"]["b"]
    groups = list(cfg["groups"])
    group_color = {g: BLUE if cfg["groups"][g]["specialises_in"] == "a" else YELLOW for g in groups}
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    # 1. Average utility per household by scenario, one bar per group
    avg = df.groupby(["scenario", "group"], observed=True).utility_per_household.mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    style(ax)
    width, gap = 0.36, 0.02
    for i, g in enumerate(groups):
        vals = [avg[(s, g)] for s in SCENARIOS]
        xs = [x + (i - 0.5) * (width + gap) for x in range(len(SCENARIOS))]
        bars = ax.bar(xs, vals, width, color=group_color[g], label=g)
        ax.bar_label(bars, fmt="%.2f", color=INK2, fontsize=9, padding=3)
    ax.set_xticks(range(len(SCENARIOS)), [l.replace(", ", ",\n").replace(" + ", " +\n")
                                         for l in SCENARIOS.values()])
    ax.set_ylabel("Average utility per household")
    ax.set_title(f"Wellbeing per household, average over {len(years)} years",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    fig.tight_layout()
    fig.savefig(OUT / "utility_by_scenario.png", dpi=150)
    plt.close(fig)

    # 2. Over time: harvests -> stock -> wellbeing
    fig, (h_ax, s_ax, u_ax) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax in (h_ax, s_ax, u_ax):
        style(ax)

    h_ax.axhline(1, color=INK2, linewidth=1, linestyle=":")
    h_ax.plot(years.index, years.harvest_a, color=BLUE, linewidth=2, label=A)
    h_ax.plot(years.index, years.harvest_b, color=YELLOW, linewidth=2, label=B)
    h_ax.set_ylabel("Harvest vs normal")
    h_ax.set_title("Harvest luck each year (1 = normal)", loc="left", fontweight="bold")
    h_ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9)

    for key, dash, tag in [("trade_and_store", "-", "with trade (4)"),
                           ("split_and_store", (0, (3, 2)), "no trade (5)")]:
        stock, _ = stored_by_year(df, key)
        s_ax.plot(stock.index, stock.a, color=BLUE, linewidth=2, linestyle=dash, label=f"{A}, {tag}")
        s_ax.plot(stock.index, stock.b, color=YELLOW, linewidth=2, linestyle=dash, label=f"{B}, {tag}")
    s_ax.set_ylabel("Units put aside")
    s_ax.set_ylim(bottom=0)
    s_ax.set_title(f"Put aside for next year ({cfg['storage']['loss']:.0%} spoils)",
                   loc="left", fontweight="bold")
    s_ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=8)

    econ = (df.assign(t=df.utility_per_household * df.households)
              .groupby(["year", "scenario"], observed=True).t.sum()
            / sum(g["households"] for g in cfg["groups"].values())).unstack()
    for key, label in SCENARIOS.items():
        dash = (0, (4, 2)) if key == "steady_split" else "-"
        u_ax.plot(econ.index, econ[key], color=SCEN_COLOR[key], linewidth=2, linestyle=dash,
                  label=label)
    u_ax.set_ylabel("Utility per household")
    u_ax.set_title("Average wellbeing", loc="left", fontweight="bold")
    u_ax.set_xlabel("Year")
    u_ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "over_time.png", dpi=150)
    plt.close(fig)

    # 3. How storage pays as spoilage changes
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    for key, without, _ in STORAGE_PAIRS:
        sw = sweep[sweep.scenario == key]
        ax.plot(sw.loss * 100, sw.gain_vs_no_storage * 100, color=SCEN_COLOR[key],
                linewidth=2, marker="o", markersize=6,
                label=f"{SCENARIOS[key]} (vs {SCENARIOS[without].split('.')[0]})")
        for _, r in sw[np.isclose(sw.loss, cfg["storage"]["loss"])].iterrows():
            ax.annotate(f"{r.gain_vs_no_storage:+.2%} at {r.loss:.0%} loss",
                        (r.loss * 100, r.gain_vs_no_storage * 100), xytext=(10, 6),
                        textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("Share lost in storage per year (%)")
    ax.set_ylabel("Gain from storage (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("What storage adds, with and without trade", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "storage_vs_loss.png", dpi=150)
    plt.close(fig)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "inputs.yaml"
    cfg = yaml.safe_load(path.read_text())
    OUT.mkdir(exist_ok=True)
    df, years = run(cfg)
    summarise(df, years, cfg)

    losses = sorted({0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, cfg["storage"]["loss"]})
    sweep = storage_sweep(cfg, harvests(cfg), losses)
    print("\nWHAT IF storage loss were different? (4 vs 3, and 5 vs 2)")
    print(sweep.assign(scenario=sweep.scenario.map(SCENARIOS), loss=sweep.loss.map("{:.1%}".format),
                       gain_vs_no_storage=sweep.gain_vs_no_storage.map("{:+.2%}".format),
                       years_storing=sweep.years_storing.map("{:.0%}".format))
               .round(3).to_string(index=False))

    df.to_csv(OUT / "results.csv", index=False)
    years.to_csv(OUT / "yearly.csv")
    sweep.to_csv(OUT / "storage_sweep.csv", index=False)
    chart(df, years, sweep, cfg)
    print(f"\nWrote results.csv, yearly.csv, storage_sweep.csv and three charts to {OUT}/")


if __name__ == "__main__":
    main()

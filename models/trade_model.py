"""Two-good, two-group economy over many years: what is trade worth?

Scenarios (each year, everything produced is consumed that year):
  1. specialise_no_trade - each household makes only its own product and eats only that
  2. split_no_trade       - each household splits its time between both products
  3. specialise_and_trade - each household makes only its own product, then
                            trades at the exchange rate that clears the market

Harvests vary at random from year to year (see harvest_variation in inputs.yaml).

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
    "specialise_no_trade": "1. Specialise, no trade",
    "split_no_trade": "2. Split time, no trade",
    "specialise_and_trade": "3. Specialise + trade",
}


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


def harvests(cfg):
    """One harvest factor per product per year."""
    rng = np.random.default_rng(cfg.get("seed"))
    var = cfg.get("harvest_variation", {})
    n = cfg.get("years", 1)
    return pd.DataFrame({
        f"harvest_{p}": rng.uniform(1 - var.get(p, 0), 1 + var.get(p, 0), n)
        for p in ("a", "b")
    }, index=pd.RangeIndex(1, n + 1, name="year"))


def run_year(cfg, harvest):
    groups, u = cfg["groups"], cfg["utility"]
    rows, rate = [], None
    for key in SCENARIOS:
        share = cfg["split_time_share"] if key == "split_no_trade" else 1.0
        made = {n: produce(g, share, harvest) for n, g in groups.items()}
        if key == "specialise_and_trade":
            rate = exchange_rate(groups, made, u)
            eaten = {n: demand(rate, made[n], u) for n in groups}
        else:
            eaten = made
        for n, g in groups.items():
            (pa, pb), (ca, cb) = made[n], eaten[n]
            rows.append(dict(scenario=key, group=n, households=g["households"],
                             produced_a=pa, produced_b=pb,
                             consumed_a=ca, consumed_b=cb,
                             utility_per_household=utility(ca, cb, u)))
    return rows, rate


def run(cfg):
    if not 0 < cfg["utility"]["rho"] < 1:
        sys.exit("utility.rho must be between 0 and 1")
    h = harvests(cfg)
    rows, yearly = [], []
    for year, r in h.iterrows():
        year_rows, rate = run_year(cfg, {"a": r.harvest_a, "b": r.harvest_b})
        rows += [dict(year=year, **row) for row in year_rows]
        yearly.append(rate)
    h["exchange_rate"] = yearly  # units of b per unit of a
    return pd.DataFrame(rows), h


# ---------------------------------------------------------------- reporting
def summarise(df, years, cfg):
    A, B = cfg["products"]["a"], cfg["products"]["b"]
    n = len(years)

    print(f"\nEXCHANGE RATE over {n} years (how much {B} one {A} buys)")
    er = years.exchange_rate
    print(f"  average {er.mean():.3f}   lowest {er.min():.3f} (year {er.idxmin()})"
          f"   highest {er.max():.3f} (year {er.idxmax()})")

    print("\nFIRST 10 YEARS")
    head = years.head(10).rename(columns={"harvest_a": f"{A} harvest", "harvest_b": f"{B} harvest",
                                          "exchange_rate": f"{B} per {A}"})
    print(head.round(2).to_string())

    print(f"\nUTILITY PER HOUSEHOLD across {n} years")
    s = (df.groupby(["scenario", "group"], sort=False).utility_per_household
           .agg(average="mean", worst_year="min", best_year="max", ups_and_downs="std"))
    s.index = s.index.set_levels(s.index.levels[0].map(SCENARIOS), level=0)
    print(s.round(2).to_string())

    df = df.assign(total_u=df.utility_per_household * df.households)
    tot = df.groupby("scenario", sort=False).total_u.sum() / n
    gain = (tot / tot["split_no_trade"] - 1)
    print("\nWHOLE ECONOMY, average year")
    for k, label in SCENARIOS.items():
        print(f"  {label:26s} total utility {tot[k]:7.1f}   vs split {gain[k]:+.1%}")


# Reference categorical palette slots, text and grid inks
BLUE, YELLOW = "#257de0", "#f2a600"            # product a / group making a; product b / group making b
SCEN = ["#f47230", "#00b894", "#6a4ce2"]      # orange, aqua, violet for the three scenarios
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax, xgrid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart(df, years, cfg):
    A, B = cfg["products"]["a"], cfg["products"]["b"]
    groups = list(cfg["groups"])
    group_color = {g: BLUE if cfg["groups"][g]["specialises_in"] == "a" else YELLOW for g in groups}
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    # 1. Average utility per household by scenario, one bar per group
    avg = df.groupby(["scenario", "group"]).utility_per_household.mean()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    style(ax)
    width, gap = 0.36, 0.02
    for i, g in enumerate(groups):
        vals = [avg[(s, g)] for s in SCENARIOS]
        xs = [x + (i - 0.5) * (width + gap) for x in range(len(SCENARIOS))]
        bars = ax.bar(xs, vals, width, color=group_color[g], label=g)
        ax.bar_label(bars, fmt="%.2f", color=INK2, fontsize=9, padding=3)
    ax.set_xticks(range(len(SCENARIOS)), SCENARIOS.values())
    ax.set_ylabel("Average utility per household")
    ax.set_title(f"Wellbeing per household, average over {len(years)} years",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "utility_by_scenario.png", dpi=150)
    plt.close(fig)

    # 2. Over time: harvests -> exchange rate -> wellbeing
    fig, (h_ax, r_ax, u_ax) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax in (h_ax, r_ax, u_ax):
        style(ax)

    h_ax.axhline(1, color=INK2, linewidth=1, linestyle=":")
    h_ax.plot(years.index, years.harvest_a, color=BLUE, linewidth=2, label=A)
    h_ax.plot(years.index, years.harvest_b, color=YELLOW, linewidth=2, label=B)
    h_ax.set_ylabel("Harvest vs normal")
    h_ax.set_title("Harvest luck each year (1 = normal)", loc="left", fontweight="bold")
    h_ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9)

    r_ax.plot(years.index, years.exchange_rate, color=INK, linewidth=2)
    r_ax.set_ylabel(f"{B} per {A}")
    r_ax.set_title(f"Exchange rate: how much {B} one {A} buys", loc="left", fontweight="bold")

    econ = (df.assign(t=df.utility_per_household * df.households)
              .groupby(["year", "scenario"]).t.sum()
            / sum(g["households"] for g in cfg["groups"].values())).unstack()
    for color, (key, label) in zip(SCEN, SCENARIOS.items()):
        u_ax.plot(econ.index, econ[key], color=color, linewidth=2, label=label)
    u_ax.set_ylabel("Utility per household")
    u_ax.set_title("Average wellbeing", loc="left", fontweight="bold")
    u_ax.set_xlabel("Year")
    u_ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncols=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "over_time.png", dpi=150)
    plt.close(fig)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "inputs.yaml"
    cfg = yaml.safe_load(path.read_text())
    OUT.mkdir(exist_ok=True)
    df, years = run(cfg)
    summarise(df, years, cfg)
    df.to_csv(OUT / "results.csv", index=False)
    years.to_csv(OUT / "yearly.csv")
    chart(df, years, cfg)
    print(f"\nWrote results.csv, yearly.csv and two charts to {OUT}/")


if __name__ == "__main__":
    main()

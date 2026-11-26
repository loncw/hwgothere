"""Two-good, two-group economy: what is trade worth?

Scenarios (one year; everything produced is consumed that year):
  1. specialise_no_trade - each household makes only its own product and eats only that
  2. split_no_trade       - each household splits its time between both products
  3. specialise_and_trade - each household makes only its own product, then
                            trades at the price that clears the market

Run:  python models/trade_model.py [path/to/inputs.yaml]
"""

import sys
from pathlib import Path

import matplotlib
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


def produce(group, share_own):
    """Output of one household that spends `share_own` of its time on its own product."""
    own = group["specialises_in"]
    other = "b" if own == "a" else "a"
    out = {own: share_own * group["max_output"][own],
           other: (1 - share_own) * group["max_output"][other]}
    return out["a"], out["b"]


def demand(price_a, endowment, u):
    """Best (a, b) a household can buy with what it owns. Price of b is 1."""
    a0, b0 = endowment
    income = price_a * a0 + b0
    # From the first-order conditions: a/b = (w_a / (w_b * p)) ^ (1 / (1 - rho))
    ratio = (u["weight_a"] / (u["weight_b"] * price_a)) ** (1 / (1 - u["rho"]))
    b = income / (price_a * ratio + 1)
    return ratio * b, b


def clearing_price(groups, endowments, u):
    """Price of a (in units of b) at which total demand for a equals total supply."""
    def excess_a(p):
        return sum(g["households"] * (demand(p, endowments[n], u)[0] - endowments[n][0])
                   for n, g in groups.items())

    lo, hi = 1e-6, 1e6  # excess demand for a falls as its price rises
    for _ in range(200):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if excess_a(mid) > 0 else (lo, mid)
    return (lo * hi) ** 0.5


def run(cfg):
    groups, u = cfg["groups"], cfg["utility"]
    if not 0 < u["rho"] < 1:
        sys.exit("utility.rho must be between 0 and 1")

    rows, price = [], None
    for key in SCENARIOS:
        share = cfg["split_time_share"] if key == "split_no_trade" else 1.0
        made = {n: produce(g, share) for n, g in groups.items()}
        if key == "specialise_and_trade":
            price = clearing_price(groups, made, u)
            eaten = {n: demand(price, made[n], u) for n in groups}
        else:
            eaten = made
        for n, g in groups.items():
            (pa, pb), (ca, cb) = made[n], eaten[n]
            rows.append(dict(scenario=key, group=n, households=g["households"],
                             produced_a=pa, produced_b=pb,
                             consumed_a=ca, consumed_b=cb,
                             utility_per_household=utility(ca, cb, u)))
    return pd.DataFrame(rows), price


# ---------------------------------------------------------------- reporting
def summarise(df, cfg, price):
    A, B = cfg["products"]["a"], cfg["products"]["b"]
    show = df.copy()
    show["scenario"] = show["scenario"].map(SCENARIOS)
    show = show.rename(columns={"produced_a": f"made {A}", "produced_b": f"made {B}",
                                "consumed_a": f"ate {A}", "consumed_b": f"ate {B}",
                                "utility_per_household": "utility/hh"})
    print("\nPER HOUSEHOLD (one year)")
    print(show.drop(columns="households").round(2).to_string(index=False))

    df = df.assign(total_a=df.consumed_a * df.households,
                   total_b=df.consumed_b * df.households,
                   total_u=df.utility_per_household * df.households)
    tot = df.groupby("scenario", sort=False)[["total_a", "total_b", "total_u"]].sum()
    base = tot.loc["split_no_trade", "total_u"]
    tot["vs split"] = (tot.total_u / base - 1).map("{:+.1%}".format)
    tot.index = tot.index.map(SCENARIOS)
    tot.columns = [f"{A} eaten", f"{B} eaten", "total utility", "vs split"]
    print("\nWHOLE ECONOMY")
    print(tot.round(1).to_string())

    if price is not None:
        print(f"\nTrade price: 1 {A} swaps for {price:.3f} {B}")
        for _, r in df[df.scenario == "specialise_and_trade"].iterrows():
            sold_a = r.produced_a - r.consumed_a
            if sold_a > 0:
                print(f"  each {r.group} household sells {sold_a:.1f} {A} for {sold_a * price:.1f} {B}")
            else:
                print(f"  each {r.group} household sells {-sold_a * price:.1f} {B} for {-sold_a:.1f} {A}")
    return tot


# Reference categorical palette (slots 1-3), text and grid inks
C = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart(df, cfg):
    A, B = cfg["products"]["a"], cfg["products"]["b"]
    groups = list(cfg["groups"])
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    # 1. Utility per household by scenario, one bar per group
    fig, ax = plt.subplots(figsize=(8, 4.5))
    style(ax)
    width, gap = 0.36, 0.02
    for i, g in enumerate(groups):
        sub = df[df.group == g].set_index("scenario").loc[list(SCENARIOS)]
        xs = [x + (i - 0.5) * (width + gap) for x in range(len(SCENARIOS))]
        bars = ax.bar(xs, sub.utility_per_household, width, color=C[i], label=g)
        ax.bar_label(bars, fmt="%.2f", color=INK2, fontsize=9, padding=3)
    ax.set_xticks(range(len(SCENARIOS)), SCENARIOS.values())
    ax.set_ylabel("Utility per household")
    ax.set_title("Wellbeing per household, by scenario", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "utility_by_scenario.png", dpi=150)

    # 2. Production possibilities with each scenario's consumption point
    fig, axes = plt.subplots(1, len(groups), figsize=(10, 4.5), sharex=True, sharey=True)
    for ax, g in zip(axes, groups):
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        m = cfg["groups"][g]["max_output"]
        ax.plot([0, m["a"]], [m["b"], 0], color=INK2, linewidth=2, label="can produce")
        sub = df[df.group == g].set_index("scenario")
        for j, s in enumerate(SCENARIOS):
            r = sub.loc[s]
            ax.scatter(r.consumed_a, r.consumed_b, s=90, color=C[j], zorder=3,
                       edgecolor="white", linewidth=2, label=SCENARIOS[s])
        ax.set_title(f"{g}: one household's options", loc="left", fontweight="bold")
        ax.set_xlabel(f"{A} per year")
        lim = 1.08 * max(max(gr["max_output"].values()) for gr in cfg["groups"].values())
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
    axes[0].set_ylabel(f"{B} per year")
    axes[-1].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Trade lets households eat outside what they could make alone",
                 x=0.01, ha="left", color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "consumption_vs_production.png", dpi=150)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "inputs.yaml"
    cfg = yaml.safe_load(path.read_text())
    OUT.mkdir(exist_ok=True)
    df, price = run(cfg)
    summarise(df, cfg, price)
    df.to_csv(OUT / "results.csv", index=False)
    chart(df, cfg)
    print(f"\nWrote {OUT}/results.csv and two charts.")


if __name__ == "__main__":
    main()

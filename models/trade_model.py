"""Three-good economy over many years: what are trade and storage worth?

Products a, b, c (by default Fish, Bread, Wine). Wine is worth more but isn't
food: a household must eat a minimum amount of food each year, or it has a
hungry year (utility 0 that year).

Scenarios:
  0. steady_split         - split time evenly, no trade, every harvest normal (no luck)
  1. specialise_no_trade - each household makes only its own product and eats only that
  2. split_no_trade       - each household splits its time evenly across all products
  3. specialise_and_trade - each household makes only its own product, then trades
                            at the prices that clear every market
  4. trade_and_store      - as 3, plus storage after trading (rules per product in inputs)
  5. split_and_store      - as 2 (no trade), plus the same storage option

Scenarios 1-5 face the same random harvests.

Run:  python models/trade_model.py [path/to/inputs.yaml]
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import root

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "outputs"
P = ("a", "b", "c")
NUMERAIRE = 1  # prices are quoted in units of product b

SCENARIOS = {
    "steady_split": "0. Split time, steady harvests",
    "specialise_no_trade": "1. Specialise, no trade",
    "split_no_trade": "2. Split time, no trade",
    "specialise_and_trade": "3. Specialise + trade",
    "trade_and_store": "4. Trade + store",
    "split_and_store": "5. Split time + store",
}
# key: (how time is used, trade?, store?, steady harvests?)
SETUP = {
    "steady_split": ("split", False, False, True),
    "specialise_no_trade": ("specialise", False, False, False),
    "split_no_trade": ("split", False, False, False),
    "specialise_and_trade": ("specialise", True, False, False),
    "trade_and_store": ("specialise", True, True, False),
    "split_and_store": ("split", False, True, False),
}
STORAGE_PAIRS = [  # (with storage, same scenario without storage)
    ("trade_and_store", "specialise_and_trade"),
    ("split_and_store", "split_no_trade"),
]


class Model:
    def __init__(self, cfg):
        self.cfg = cfg
        u = cfg["utility"]
        self.rho = u["rho"]
        if not 0 < self.rho < 1:
            sys.exit("utility.rho must be between 0 and 1")
        self.w = np.array([u[f"weight_{p}"] for p in P])
        self.food = np.array([p in cfg["subsistence"]["food"] for p in P])
        self.minimum = cfg["subsistence"]["minimum"]
        self.groups = cfg["groups"]
        self.sizes = np.array([g["households"] for g in self.groups.values()], dtype=float)

    # ------------------------------------------------------------ households
    def utility(self, x):
        if x[self.food].sum() < self.minimum - 1e-9:
            return 0.0  # hungry year
        return float(self.w @ x ** self.rho)

    def produce(self, group, mode, harvest):
        if mode == "split":
            time = np.full(len(P), 1 / len(P))
        else:
            time = np.array([p == group["specialises_in"] for p in P], dtype=float)
        return np.array([group["max_output"][p] for p in P]) * time * harvest

    def _free_demand(self, prices, income):
        x = (self.w / prices) ** (1 / (1 - self.rho))
        return x * income / (prices @ x)

    def demand(self, prices, endowment):
        """Best bundle a household can buy by trading `endowment` at `prices`,
        making sure it eats at least the food minimum if it can afford to."""
        income = prices @ endowment
        x = self._free_demand(prices, income)
        if x[self.food].sum() >= self.minimum:
            return x
        cheapest = prices[self.food].min()
        if income <= self.minimum * cheapest:  # can't afford enough food: all on food
            return self._free_demand(np.where(self.food, prices, np.inf), income)
        # Food floor binds. Equivalent to facing food prices cut by t and income
        # cut by t * minimum, for the t that makes food bought exactly = minimum.
        lo, hi = 0.0, cheapest * (1 - 1e-12)
        for _ in range(80):
            t = (lo + hi) / 2
            x = self._free_demand(prices - t * self.food, income - t * self.minimum)
            lo, hi = (t, hi) if x[self.food].sum() < self.minimum else (lo, t)
        return x

    # ------------------------------------------------------------ markets
    def clear(self, holdings, guess=None):
        """Prices (in units of b) at which every market clears. Returns prices, baskets."""
        others = [i for i in range(len(P)) if i != NUMERAIRE]
        supply = self.sizes @ holdings

        def prices_from(z):
            p = np.ones(len(P))
            p[others] = np.exp(z)
            return p

        def excess(z):
            p = prices_from(z)
            d = self.sizes @ np.array([self.demand(p, h) for h in holdings])
            return (d - supply)[others] / supply[others]

        z0 = np.log(guess[others]) if guess is not None else np.zeros(len(others))
        sol = root(excess, z0, method="hybr")
        if not sol.success or np.abs(excess(sol.x)).max() > 1e-6:
            sol = root(excess, z0, method="lm")
        p = prices_from(sol.x)
        return p, np.array([self.demand(p, h) for h in holdings])

    # ------------------------------------------------------------ simulation
    def simulate(self, key, h, storage):
        mode, traded, stores, steady = SETUP[key]
        groups, names = list(self.groups.values()), list(self.groups)
        rules = [storage[p] for p in P]
        keep = np.array([1 - r["loss"] for r in rules])
        normal_made = np.array([self.produce(g, mode, np.ones(len(P))) for g in groups])
        normal = self.clear(normal_made)[1] if traded else normal_made
        # stock[j][i] = amounts held by household j of product i, by age (newest first)
        stock = [[np.zeros(_layers(r)) for r in rules] for _ in groups]
        prices, rows, price_log = None, [], []
        for year, r in h.iterrows():
            harvest = np.ones(len(P)) if steady else np.array([r[f"harvest_{p}"] for p in P])
            made = np.array([self.produce(g, mode, harvest) for g in groups])
            for j in range(len(groups)):          # a year of spoilage
                for i in range(len(P)):
                    stock[j][i] = stock[j][i] * keep[i]
            holdings = made + np.array([[s.sum() for s in st] for st in stock])
            if traded:
                prices, basket = self.clear(holdings, prices)
                price_log.append(prices.copy())
            else:
                basket = holdings
            for j in range(len(groups)):
                put_aside = np.zeros(len(P))
                if stores:
                    layers = [_after_trade(made[j, i], stock[j][i], basket[j, i]) for i in range(len(P))]
                    caps = [_storable(lay, rules[i]).sum() for i, lay in enumerate(layers)]
                    put_aside = np.array([_store_one(basket[j, i], normal[j, i], keep[i], self.rho, caps[i])
                                          for i in range(len(P))])
                    put_aside = self._keep_fed(basket[j], put_aside)
                    stock[j] = [_restock(_storable(lay, rules[i]), put_aside[i], rules[i])
                                for i, lay in enumerate(layers)]
                eaten = basket[j] - put_aside
                rows.append(dict(
                    year=year, scenario=key, group=names[j], households=groups[j]["households"],
                    **{f"produced_{p}": made[j, i] for i, p in enumerate(P)},
                    **{f"consumed_{p}": eaten[i] for i, p in enumerate(P)},
                    **{f"stored_{p}": put_aside[i] for i, p in enumerate(P)},
                    food=eaten[self.food].sum(),
                    hungry=bool(eaten[self.food].sum() < self.minimum - 1e-9),
                    utility_per_household=self.utility(eaten)))
        prices = (pd.DataFrame(price_log, index=h.index, columns=[f"price_{p}" for p in P])
                  if traded else None)
        return rows, prices

    def _keep_fed(self, basket, s):
        """Never store so much food that the household goes hungry."""
        if (basket - s)[self.food].sum() < self.minimum:
            spare = max(0.0, basket[self.food].sum() - self.minimum)
            stored_food = s[self.food].sum()
            s = s.copy()
            s[self.food] *= spare / stored_food if stored_food > 0 else 0
        return s


# ---------------------------------------------------------------- storage helpers
def _layers(rule):
    """How many age layers to track: 0 = no storage, 1 = forever (age doesn't matter)."""
    m = rule["max_years"]
    return 1 if m is None else int(m)


def _after_trade(made, old, basket):
    """Amounts held after trading, by age: [fresh, 1 year old, 2 years old, ...].
    Anything sold goes oldest first; anything bought is fresh."""
    layers = np.concatenate([[made], old])
    extra = basket - layers.sum()
    if extra >= 0:
        layers[0] += extra
    else:
        for k in range(len(layers) - 1, -1, -1):
            take = min(layers[k], -extra)
            layers[k] -= take
            extra += take
    return layers


def _storable(layers, rule):
    """The layers that may go (back) into storage, newest first."""
    if rule["max_years"] is None:
        return np.array([layers.sum()])  # keeps forever: one pool
    return layers[:int(rule["max_years"])]  # the oldest layer has to be used now


def _restock(storable, amount, rule):
    """Put `amount` aside, newest first (households eat the oldest first)."""
    if rule["max_years"] is None:
        return np.array([amount])
    new = np.zeros(int(rule["max_years"]))
    for k, have in enumerate(storable):
        take = min(have, amount)
        new[k] = take  # what was age k becomes age k+1
        amount -= take
    return new


def _store_one(basket, normal, keep, rho, cap):
    """Store until the last unit eaten today is worth the same as the share of it
    that survives to next year, assuming next year is a normal one:
        MU(basket - s) = keep * MU(normal + keep * s),   MU(x) ~ x^(rho - 1)"""
    def gap(s):  # >0 means eating today is still worth more than storing
        return (basket - s) ** (rho - 1) - keep * (normal + keep * s) ** (rho - 1)

    if keep <= 0 or cap <= 0 or normal <= 0 or basket <= 0 or gap(0) >= 0:
        return 0.0
    lo, hi = 0.0, min(cap, basket * (1 - 1e-9))
    if gap(hi) <= 0:
        return hi
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return lo


def harvests(cfg):
    """One harvest factor per product per year."""
    rng = np.random.default_rng(cfg.get("seed"))
    var = cfg.get("harvest_variation", {})
    n = cfg.get("years", 1)
    return pd.DataFrame({
        f"harvest_{p}": rng.uniform(1 - var.get(p, 0), 1 + var.get(p, 0), n) for p in P
    }, index=pd.RangeIndex(1, n + 1, name="year"))


def run(cfg):
    m = Model(cfg)
    h = harvests(cfg)
    rows, years = [], h.copy()
    for key in SCENARIOS:
        r, prices = m.simulate(key, h, cfg["storage"])
        rows += r
        if prices is not None:
            years = years.join(prices.drop(columns=f"price_{P[NUMERAIRE]}").add_suffix(f"_{key}"))
    df = pd.DataFrame(rows)
    df["scenario"] = pd.Categorical(df.scenario, categories=list(SCENARIOS), ordered=True)
    df["group"] = pd.Categorical(df.group, categories=list(cfg["groups"]), ordered=True)
    return df.sort_values(["year", "scenario", "group"]).reset_index(drop=True), years


def economy_average(df):
    """Average utility per household per year, by scenario."""
    n_years = df.year.nunique()
    total = (df.utility_per_household * df.households).groupby(df.scenario, observed=True).sum()
    households = df[df.year == df.year.min()].groupby("scenario", observed=True).households.sum()
    return total / households / n_years


def sweep_products(cfg):
    """Products whose storage loss the sweep varies: storable, but not forever."""
    return [p for p, v in cfg["storage"].items() if v["max_years"]]


def storage_sweep(cfg, losses):
    """Rerun scenarios 4 and 5 with different storage losses on the sweep products."""
    m, h = Model(cfg), harvests(cfg)
    vary = sweep_products(cfg)
    base = {w: economy_average(pd.DataFrame(m.simulate(w, h, cfg["storage"])[0]))[w]
            for _, w in STORAGE_PAIRS}
    out = []
    for key, without in STORAGE_PAIRS:
        for loss in losses:
            st = {p: (dict(v, loss=loss) if p in vary else v) for p, v in cfg["storage"].items()}
            avg = economy_average(pd.DataFrame(m.simulate(key, h, st)[0]))[key]
            out.append(dict(scenario=key, loss=loss, utility=avg,
                            gain_vs_no_storage=avg / base[without] - 1))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- reporting
def stock_by_year(df, key):
    d = df[df.scenario == key]
    return pd.DataFrame({p: d[f"stored_{p}"] * d.households for p in P}).groupby(d.year).sum()


def describe_storage(name, v):
    if not v["max_years"] and v["max_years"] is not None:
        return f"{name}: can't be stored"
    keeps = "keeps forever" if v["max_years"] is None else f"keeps {v['max_years']} years"
    return f"{name}: {keeps}, {v['loss']:.0%} lost per year"


def summarise(df, years, cfg):
    name = cfg["products"]
    num = name[P[NUMERAIRE]]
    n = df.year.nunique()

    print(f"\nPRICES over {n} years, in {num}")
    for key in ("specialise_and_trade", "trade_and_store"):
        print(f"  {SCENARIOS[key]}")
        for p in P:
            if p != P[NUMERAIRE]:
                s = years[f"price_{p}_{key}"]
                print(f"    1 {name[p]:6s} = average {s.mean():.2f} {num}"
                      f"   (lowest {s.min():.2f}, highest {s.max():.2f})")

    print(f"\nHUNGRY YEARS per household (out of {n})")
    hungry = df.groupby(["scenario", "group"], observed=True).hungry.mean() * n
    print(hungry.unstack().rename(index=SCENARIOS).round(0).astype(int).to_string())

    print("\nSTORAGE (" + "; ".join(describe_storage(name[p], v)
                                    for p, v in cfg["storage"].items()) + ")")
    for key, _ in STORAGE_PAIRS:
        st = stock_by_year(df, key)
        print(f"  {SCENARIOS[key]}: average held at year end "
              + ", ".join(f"{st[p].mean():.0f} {name[p]}" for p in P)
              + f"   | held after year {n}: "
              + ", ".join(f"{st[p].iloc[-1]:.0f} {name[p]}" for p in P))

    print(f"\nUTILITY PER HOUSEHOLD across {n} years")
    s = (df.groupby(["scenario", "group"], observed=True).utility_per_household
           .agg(average="mean", worst_year="min", best_year="max"))
    print(s.rename(index=SCENARIOS, level=0).round(2).to_string())

    avg = economy_average(df)
    print("\nWHOLE ECONOMY, average utility per household per year")
    for k, label in SCENARIOS.items():
        print(f"  {label:32s} {avg[k]:6.2f}   vs split {avg[k] / avg['split_no_trade'] - 1:+7.1%}")
    print("\n  Storage on its own:")
    for key, without in STORAGE_PAIRS:
        print(f"    {SCENARIOS[key]:24s} vs {SCENARIOS[without]:24s} {avg[key] / avg[without] - 1:+.2%}")


# Reference categorical palette slots, text and grid inks
PRODUCT_COLOR = {"a": "#257de0", "b": "#f2a600", "c": "#ec4647"}  # blue, yellow, red
SCEN_COLOR = {
    "steady_split": "#999999",          # neutral: benchmark
    "specialise_no_trade": "#f47230",   # orange
    "split_no_trade": "#00b894",        # aqua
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


def legend_above(ax, **kw):
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), fontsize=9, **kw)


def chart(df, years, sweep, cfg):
    name = cfg["products"]
    num = name[P[NUMERAIRE]]
    groups = list(cfg["groups"])
    gcolor = {g: PRODUCT_COLOR[cfg["groups"][g]["specialises_in"]] for g in groups}
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    # 1. Average utility per household by scenario, one bar per group
    avg = df.groupby(["scenario", "group"], observed=True).utility_per_household.mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    style(ax)
    width, gap = 0.26, 0.02
    for i, g in enumerate(groups):
        vals = [avg[(s, g)] for s in SCENARIOS]
        xs = [x + (i - (len(groups) - 1) / 2) * (width + gap) for x in range(len(SCENARIOS))]
        bars = ax.bar(xs, vals, width, color=gcolor[g], label=g)
        ax.bar_label(bars, fmt="%.1f", color=INK2, fontsize=8, padding=3)
    ax.set_xticks(range(len(SCENARIOS)), [l.replace(", ", ",\n").replace(" + ", " +\n")
                                         for l in SCENARIOS.values()])
    ax.set_ylabel("Average utility per household")
    ax.set_title(f"Wellbeing per household, average over {df.year.nunique()} years",
                 loc="left", fontweight="bold")
    legend_above(ax, ncols=len(groups))
    fig.tight_layout()
    fig.savefig(OUT / "utility_by_scenario.png", dpi=150)
    plt.close(fig)

    # 2. Over time
    fig, axes = plt.subplots(5, 1, figsize=(10, 15), sharex=True)
    h_ax, p_ax, s4_ax, s5_ax, u_ax = axes
    for ax in axes:
        style(ax)

    h_ax.axhline(1, color=INK2, linewidth=1, linestyle=":")
    for p in P:
        h_ax.plot(years.index, years[f"harvest_{p}"], color=PRODUCT_COLOR[p], linewidth=1.5,
                  label=name[p])
    h_ax.set_ylabel("Harvest vs normal")
    h_ax.set_title("Harvest luck each year (1 = normal)", loc="left", fontweight="bold")
    legend_above(h_ax, ncols=3)

    for p in P:
        if p == P[NUMERAIRE]:
            continue
        p_ax.plot(years.index, years[f"price_{p}_specialise_and_trade"], color=PRODUCT_COLOR[p],
                  linewidth=2, label=f"{name[p]}, trade only (3)")
        p_ax.plot(years.index, years[f"price_{p}_trade_and_store"], color=PRODUCT_COLOR[p],
                  linewidth=2, linestyle=(0, (3, 2)), label=f"{name[p]}, trade + store (4)")
    p_ax.set_ylabel(f"Price in {num}")
    p_ax.set_ylim(bottom=0)
    p_ax.set_title(f"Prices: how much {num} one unit buys", loc="left", fontweight="bold")
    legend_above(p_ax, ncols=2)

    for ax, key in ((s4_ax, "trade_and_store"), (s5_ax, "split_and_store")):
        st = stock_by_year(df, key)
        for p in P:
            if cfg["storage"][p]["max_years"] != 0:
                ax.plot(st.index, st[p], color=PRODUCT_COLOR[p], linewidth=2, label=name[p])
        ax.set_ylabel("Units held")
        ax.set_ylim(bottom=0)
        ax.set_title(f"Held in storage at year end: {SCENARIOS[key]}", loc="left", fontweight="bold")
        legend_above(ax, ncols=3)

    econ = (df.assign(t=df.utility_per_household * df.households)
              .groupby(["year", "scenario"], observed=True).t.sum()
            / sum(g["households"] for g in cfg["groups"].values())).unstack()
    for key, label in SCENARIOS.items():
        dash = (0, (4, 2)) if key == "steady_split" else "-"
        u_ax.plot(econ.index, econ[key], color=SCEN_COLOR[key], linewidth=1.8, linestyle=dash,
                  label=label)
    u_ax.set_ylabel("Utility per household")
    u_ax.set_ylim(bottom=0)
    u_ax.set_title("Average wellbeing", loc="left", fontweight="bold")
    u_ax.set_xlabel("Year")
    legend_above(u_ax, ncols=3)
    fig.tight_layout()
    fig.savefig(OUT / "over_time.png", dpi=150)
    plt.close(fig)

    # 3. How storage pays as spoilage changes
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    for key, without in STORAGE_PAIRS:
        sw = sweep[sweep.scenario == key]
        ax.plot(sw.loss * 100, sw.gain_vs_no_storage * 100, color=SCEN_COLOR[key],
                linewidth=2, marker="o", markersize=6,
                label=f"{SCENARIOS[key]} (vs {SCENARIOS[without].split('.')[0]})")
    vary = " & ".join(name[p] for p in sweep_products(cfg))
    ax.set_xlabel(f"Share of {vary} lost in storage per year (%)")
    ax.set_ylabel("Gain from storage (%)")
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

    losses = {cfg["storage"][p]["loss"] for p in sweep_products(cfg)}
    sweep = storage_sweep(cfg, sorted({0, 0.05, 0.1, 0.2, 0.5} | losses))
    vary = " & ".join(cfg["products"][p] for p in sweep_products(cfg))
    print(f"\nWHAT IF {vary} storage loss were different? (4 vs 3, and 5 vs 2)")
    print(sweep.assign(scenario=sweep.scenario.map(SCENARIOS), loss=sweep.loss.map("{:.0%}".format),
                       gain_vs_no_storage=sweep.gain_vs_no_storage.map("{:+.2%}".format))
               .round(3).to_string(index=False))

    df.to_csv(OUT / "results.csv", index=False)
    years.to_csv(OUT / "yearly.csv")
    sweep.to_csv(OUT / "storage_sweep.csv", index=False)
    chart(df, years, sweep, cfg)
    print(f"\nWrote results.csv, yearly.csv, storage_sweep.csv and three charts to {OUT}/")


if __name__ == "__main__":
    main()

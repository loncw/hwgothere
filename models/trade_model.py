"""Three-good economy over many years: what are trade, storage and specialisation worth?

Products a, b, c (by default Fish, Bread, Wine). Wine is worth more but isn't
food: a household must eat a minimum amount of food each year, or it has a
hungry year (utility 0 that year).

Fish are a living population (fish.py): the more is caught, the less there is
to catch next year. Bread and wine have random good and bad years.

Scenarios 1-5: each group is better at its own product (comparative advantage).
  1. steady_split         - split time evenly, no trade, every harvest normal (no luck)
  2. split_no_trade       - each household splits its time evenly across all products
  3. specialise_and_trade - each household makes only its own product, then trades
  4. trade_and_store      - as 3, plus storage after trading (rules per product in inputs)
  5. split_and_store      - as 2 (no trade), plus the same storage option

Scenarios 6-8: everyone has the same skills; working full-time on one product
can give a bonus (see full_time_bonus in inputs).
  6. bonus_split          - split time evenly, no trade
  7. bonus_trade          - specialise (same mix as the groups) and trade
  8. choose_product       - specialise and trade, but households can switch
                            product each year, and each extra producer of a
                            product adds less than the one before (crowding)

Scenario 9: gold money instead of barter.
  9. gold                 - as 3, but households sell for gold and buy with gold,
                            saving part of it. Tracked household by household,
                            each with its own luck as well.

Scenarios 10-11: the gold economy with carpenters (see capital.py).
  10. capital             - 25 each of fishers, bakers, winemakers, carpenters.
                            Carpenters make chairs (last 5 years, utility) and
                            machines (last 5 years, raise the owner's output).
  11. loans               - as 10, plus lending gold at interest to buy machines.

All scenarios except 1 face the same random harvests.

Run:  python models/trade_model.py [path/to/inputs.yaml]
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import root

sys.path.insert(0, str(Path(__file__).parent))
from capital import CapitalEconomy  # noqa: E402
from fish import FishStock  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "outputs"
P = ("a", "b", "c")
NUMERAIRE = 1  # prices are quoted in units of product b

SCENARIOS = {
    "steady_split": "1. Split time, steady harvests",
    "split_no_trade": "2. Split time, no trade",
    "specialise_and_trade": "3. Specialise + trade",
    "trade_and_store": "4. Trade + store",
    "split_and_store": "5. Split time + store",
    "bonus_split": "6. Same skills, split time",
    "bonus_trade": "7. Same skills, specialise + trade",
    "choose_product": "8. Choose product, crowding",
    "gold": "9. Gold money",
    "capital": "10. Gold + carpentry",
    "loans": "11. Carpentry + loans",
}
# mode: how time is used; tech: "groups" (each group better at its own product)
# or "bonus" (same skills, full-time bonus); choose: households switch product
SETUP = {
    "steady_split":         dict(mode="split", trade=False, store=False, steady=True),
    "split_no_trade":       dict(mode="split", trade=False, store=False),
    "specialise_and_trade": dict(mode="specialise", trade=True, store=False),
    "trade_and_store":      dict(mode="specialise", trade=True, store=True),
    "split_and_store":      dict(mode="split", trade=False, store=True),
    "bonus_split":          dict(mode="split", trade=False, store=False, tech="bonus"),
    "bonus_trade":          dict(mode="specialise", trade=True, store=False, tech="bonus"),
    "choose_product":       dict(mode="specialise", trade=True, store=False, tech="bonus",
                                 choose=True),
    "gold":                 dict(mode="specialise", trade=True, store=False, money=True),
    "capital":              dict(mode="specialise", trade=True, store=False, money=True, capital=True),
    "loans":                dict(mode="specialise", trade=True, store=False, money=True, capital=True,
                                 loans=True),
}
CAPITAL = [k for k, s in SETUP.items() if s.get("capital")]
STORAGE_PAIRS = [  # (with storage, same scenario without storage)
    ("trade_and_store", "specialise_and_trade"),
    ("split_and_store", "split_no_trade"),
]
TRADED = [k for k, s in SETUP.items() if s["trade"] and not s.get("money")]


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
        self.names = list(self.groups)
        self.own = [P.index(g["specialises_in"]) for g in self.groups.values()]
        self.sizes = np.array([g["households"] for g in self.groups.values()], dtype=float)
        self.bonus = cfg.get("full_time_bonus", {})
        self.choice = cfg.get("choose_product", {})

    # ------------------------------------------------------------ households
    def utility(self, x):
        if x[self.food].sum() < self.minimum - 1e-9:
            return 0.0  # hungry year
        return float(self.w @ x ** self.rho)

    def output(self, setup, sizes, harvest):
        """Output of one household in each group (rows) of each product (columns)."""
        n = len(P)
        out = np.zeros((len(self.names), n))
        for j, g in enumerate(self.groups.values()):
            if setup.get("tech", "groups") == "groups":
                full = np.array([g["max_output"][p] for p in P], dtype=float)
                time = (np.full(n, 1 / n) if setup["mode"] == "split"
                        else np.eye(n)[self.own[j]])
                out[j] = full * time
            elif setup["mode"] == "split":
                out[j] = np.array([self.bonus[p]["part_time_rate"] for p in P]) / n
            else:
                i = self.own[j]
                # fish crowding comes from the fish population itself
                crowd = self.crowding(sizes[j]) if setup.get("choose") and P[i] != "a" else 1.0
                out[j, i] = self.bonus[P[i]]["full_time"] * crowd
        return out * harvest

    def crowding(self, count):
        """Average output per producer, as a share of the first producer's output,
        when each extra producer makes `crowding` less than the one before."""
        d = self.choice.get("crowding", 0)
        if d <= 0 or count <= 0:
            return 1.0
        return (1 - (1 - d) ** count) / (count * d)

    def _free_demand(self, prices, income):
        x = (self.w / prices) ** (1 / (1 - self.rho))
        return x * income / (prices @ x)

    def demand(self, prices, endowment):
        """Best bundle a household can buy by trading `endowment` at `prices`."""
        return self.spend(prices, prices @ endowment)

    def spend(self, prices, income):
        """Best bundle a household can buy with `income`, making sure it eats at
        least the food minimum if it can afford to."""
        x = self._free_demand(prices, income)
        if x[self.food].sum() >= self.minimum:
            return x
        cheapest = prices[self.food].min()
        if income <= self.minimum * cheapest:  # can't afford enough food: all on food
            x = np.zeros(len(prices))
            f = self.food
            x[f] = (self.w[f] / prices[f]) ** (1 / (1 - self.rho))
            return x * income / (prices @ x)
        # Food floor binds. Equivalent to facing food prices cut by t and income
        # cut by t * minimum, for the t that makes food bought exactly = minimum.
        lo, hi = 0.0, cheapest * (1 - 1e-12)
        for _ in range(80):
            t = (lo + hi) / 2
            x = self._free_demand(prices - t * self.food, income - t * self.minimum)
            lo, hi = (t, hi) if x[self.food].sum() < self.minimum else (lo, t)
        return x

    # ------------------------------------------------------------ markets
    def clear(self, holdings, sizes, guess=None):
        """Prices (in units of b) at which every market clears. Returns prices, baskets."""
        others = [i for i in range(len(P)) if i != NUMERAIRE]
        supply = sizes @ holdings

        def prices_from(z):
            p = np.ones(len(P))
            p[others] = np.exp(z)
            return p

        def excess(z):
            p = prices_from(z)
            d = sizes @ np.array([self.demand(p, h) for h in holdings])
            return (d - supply)[others] / supply[others]

        z0 = np.log(guess[others]) if guess is not None else np.zeros(len(others))
        sol = root(excess, z0, method="hybr")
        if not sol.success or np.abs(excess(sol.x)).max() > 1e-6:
            sol = root(excess, z0, method="lm")
        p = prices_from(sol.x)
        return p, np.array([self.demand(p, h) for h in holdings])

    def switch(self, sizes, prices, expect):
        """Scenario 8: up to `switches_per_year` households move, one at a time, from
        the product paying least to the one that would pay them most (at these prices,
        in a normal year)."""
        sizes = sizes.copy()
        full = np.array([self.bonus[P[i]]["full_time"] for i in self.own])
        value = prices[self.own] * full * expect[self.own]  # e.g. fewer fish left = less to catch

        def pay(j, count):
            return value[j] * self.crowding(count)

        for _ in range(int(self.choice.get("switches_per_year", 0))):
            stay = np.array([pay(j, n) if n > 1 else np.inf for j, n in enumerate(sizes)])
            src = int(np.argmin(stay))
            join = np.array([pay(j, n + 1) if j != src else -np.inf for j, n in enumerate(sizes)])
            dst = int(np.argmax(join))
            if join[dst] <= stay[src] + 1e-9:
                break
            sizes[src] -= 1
            sizes[dst] += 1
        return sizes

    # ------------------------------------------------------------ simulation
    def simulate(self, key, h, storage):
        setup = SETUP[key]
        traded, stores, steady = setup["trade"], setup["store"], setup.get("steady", False)
        n_g = len(self.names)
        sizes = (np.array([self.choice["start"][self.groups[g]["specialises_in"]]
                           for g in self.names], dtype=float)
                 if setup.get("choose") else self.sizes.copy())
        rules = [storage[p] for p in P]
        keep = np.array([1 - r["loss"] for r in rules])
        normal_made = self.output(setup, sizes, np.ones(len(P)))
        normal = self.clear(normal_made, sizes)[1] if traded else normal_made
        fish = FishStock(self.cfg, sizes @ normal_made[:, 0])
        # stock[j][i] = amounts held by a household in group j of product i, by age (newest first)
        stock = [[np.zeros(_layers(r)) for r in rules] for _ in range(n_g)]
        prices, rows, log = None, [], []
        for year, r in h.iterrows():
            harvest = np.ones(len(P)) if steady else np.array([r[f"harvest_{p}"] for p in P])
            harvest[0] = fish.factor()
            fish_share = fish.share()
            made = self.output(setup, sizes, harvest)
            fish.update(sizes @ made[:, 0])
            for j in range(n_g):                  # a year of spoilage
                for i in range(len(P)):
                    stock[j][i] = stock[j][i] * keep[i]
            holdings = made + np.array([[s.sum() for s in st] for st in stock])
            if traded:
                prices, basket = self.clear(holdings, sizes, prices)
                log.append(dict(zip([f"price_{p}" for p in P], prices),
                                **{f"makers_{P[self.own[j]]}": sizes[j] for j in range(n_g)}))
            else:
                basket = holdings
            for j in range(n_g):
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
                    year=year, scenario=key, group=self.names[j], households=int(sizes[j]),
                    **{f"produced_{p}": made[j, i] for i, p in enumerate(P)},
                    **{f"consumed_{p}": eaten[i] for i, p in enumerate(P)},
                    **{f"stored_{p}": put_aside[i] for i, p in enumerate(P)},
                    food=eaten[self.food].sum(),
                    hungry=bool(eaten[self.food].sum() < self.minimum - 1e-9),
                    utility_per_household=self.utility(eaten), fish_stock=fish_share))
            if setup.get("choose"):
                expect = np.ones(len(P))
                expect[0] = fish.factor()
                sizes = self.switch(sizes, prices, expect)  # takes effect next year
        yearly = pd.DataFrame(log, index=h.index) if traded else None
        return rows, yearly

    def spend_many(self, prices, budgets):
        """spend() for many households at once."""
        base = (self.w / prices) ** (1 / (1 - self.rho))
        x = np.outer(budgets / (prices @ base), base)
        for i in np.where(x[:, self.food].sum(1) < self.minimum)[0]:
            x[i] = self.spend(prices, budgets[i])
        return x

    def simulate_gold(self, h):
        """Scenario 9: every household sells its output for gold, then spends a share
        of (income + gold held) on goods and keeps the rest as gold."""
        g = self.cfg["gold"]
        phi, luck = g["spend_share"], g.get("household_luck", 0)
        grp = np.repeat(np.arange(len(self.names)), self.sizes.astype(int))
        n_hh = len(grp)
        base = self.output(SETUP["specialise_and_trade"], self.sizes, np.ones(len(P)))[grp]
        rng = np.random.default_rng((self.cfg.get("seed") or 0) + 1)
        own_luck = rng.uniform(1 - luck, 1 + luck, (len(h), n_hh))
        gold = np.full(n_hh, float(g["start"]))
        total_gold = gold.sum()
        # first guess: barter prices, scaled so spending matches the gold in circulation
        rel = self.clear(base[np.unique(grp, return_index=True)[1]], self.sizes)[0]
        prices = rel * (phi / (1 - phi) * total_gold) / (base @ rel).sum()
        rows, log = [], []
        fish = FishStock(self.cfg, base[:, 0].sum())
        for t, (year, r) in enumerate(h.iterrows()):
            harvest = np.array([r[f"harvest_{p}"] for p in P])
            harvest[0] = fish.factor()
            fish_share = fish.share()
            made = base * harvest * own_luck[t][:, None]
            fish.update(made[:, 0].sum())
            supply = made.sum(0)

            def budgets(p):
                have = made @ p + gold
                need = self.minimum * p[self.food].min() * (1 + 1e-9)
                return have, np.maximum(phi * have, np.minimum(have, need))

            def excess(z):
                p = np.exp(z)
                return (self.spend_many(p, budgets(p)[1]).sum(0) - supply) / supply

            sol = root(excess, np.log(prices), method="hybr")
            if not sol.success or np.abs(excess(sol.x)).max() > 1e-6:
                sol = root(excess, np.log(prices), method="lm")
            prices = np.exp(sol.x)
            have, spent = budgets(prices)
            eaten = self.spend_many(prices, spent)
            income = made @ prices
            gold = have - spent
            for i in range(n_hh):
                rows.append(dict(
                    year=year, scenario="gold", group=self.names[grp[i]], households=1,
                    household=i,
                    **{f"produced_{p}": made[i, k] for k, p in enumerate(P)},
                    **{f"consumed_{p}": eaten[i, k] for k, p in enumerate(P)},
                    **{f"stored_{p}": 0.0 for p in P},
                    food=eaten[i, self.food].sum(),
                    hungry=bool(eaten[i, self.food].sum() < self.minimum - 1e-9),
                    utility_per_household=self.utility(eaten[i]),
                    income_gold=income[i], spent_gold=spent[i], gold=gold[i], fish_stock=fish_share))
            log.append(dict(**{f"gold_price_{p}": prices[k] for k, p in enumerate(P)},
                            gini_gold=gini(gold), gini_income=gini(income),
                            total_gold=gold.sum()))
        assert abs(gold.sum() - total_gold) < 1e-6 * total_gold
        return rows, pd.DataFrame(log, index=h.index)

    def _keep_fed(self, basket, s):
        """Never store so much food that the household goes hungry."""
        if (basket - s)[self.food].sum() < self.minimum:
            spare = max(0.0, basket[self.food].sum() - self.minimum)
            stored_food = s[self.food].sum()
            s = s.copy()
            s[self.food] *= spare / stored_food if stored_food > 0 else 0
        return s


def gini(x):
    """0 = everyone has the same, 1 = one household has everything."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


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
        if SETUP[key].get("capital"):
            r, log = CapitalEconomy(m, cfg, h, SETUP[key].get("loans", False)).run(key)
            rows += r
            years = years.join(pd.DataFrame(log, index=h.index).add_suffix(f"_{key}"))
            continue
        if SETUP[key].get("money"):
            r, yearly = m.simulate_gold(h)
            rows += r
            years = years.join(yearly)
            continue
        r, yearly = m.simulate(key, h, cfg["storage"])
        rows += r
        if yearly is not None:
            keep = [c for c in yearly if c != f"price_{P[NUMERAIRE]}"
                    and (c.startswith("price") or SETUP[key].get("choose"))]
            years = years.join(yearly[keep].add_suffix(f"_{key}"))
    df = pd.DataFrame(rows)
    df["scenario"] = pd.Categorical(df.scenario, categories=list(SCENARIOS), ordered=True)
    df["group"] = pd.Categorical(df.group, categories=all_groups(cfg), ordered=True)
    return df.sort_values(["year", "scenario", "group"]).reset_index(drop=True), years


def all_groups(cfg):
    extra = [g for g in cfg.get("capital_economy", {}).get("households", {}) if g not in cfg["groups"]]
    return list(cfg["groups"]) + extra


def group_colors(cfg):
    return {g: (PRODUCT_COLOR[cfg["groups"][g]["specialises_in"]] if g in cfg["groups"]
                else CARPENTER_COLOR) for g in all_groups(cfg)}


def economy_average(df):
    """Average utility per household per year, by scenario."""
    total = (df.utility_per_household * df.households).groupby(df.scenario, observed=True).sum()
    households = (df.households).groupby(df.scenario, observed=True).sum()
    return total / households


def group_average(df):
    """Average utility per household per year, by scenario and group (weighted by
    how many households were in the group each year)."""
    g = df.assign(t=df.utility_per_household * df.households).groupby(
        ["scenario", "group"], observed=True)
    return g.t.sum() / g.households.sum()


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
    if v["max_years"] == 0:
        return f"{name}: can't be stored"
    keeps = "keeps forever" if v["max_years"] is None else f"keeps {v['max_years']} years"
    return f"{name}: {keeps}, {v['loss']:.0%} lost per year"


def summarise(df, years, cfg):
    name = cfg["products"]
    num = name[P[NUMERAIRE]]
    n = df.year.nunique()

    print(f"\nPRICES over {n} years, in {num}")
    for key in TRADED:
        parts = []
        for p in P:
            if p != P[NUMERAIRE]:
                s = years[f"price_{p}_{key}"]
                parts.append(f"1 {name[p]} = {s.mean():.2f} ({s.min():.2f}-{s.max():.2f})")
        print(f"  {SCENARIOS[key]:36s} " + "   ".join(parts))

    print(f"\nHUNGRY YEARS per household (out of {n})")
    hungry = df.groupby(["scenario", "group"], observed=True).hungry.mean() * n
    print(hungry.unstack().rename(index=SCENARIOS).to_string(na_rep="-", float_format="{:.0f}".format))

    print("\nSTORAGE (" + "; ".join(describe_storage(name[p], v)
                                    for p, v in cfg["storage"].items()) + ")")
    for key, _ in STORAGE_PAIRS:
        st = stock_by_year(df, key)
        print(f"  {SCENARIOS[key]}: average held at year end "
              + ", ".join(f"{st[p].mean():.0f} {name[p]}" for p in P)
              + f"   | held after year {n}: "
              + ", ".join(f"{st[p].iloc[-1]:.0f} {name[p]}" for p in P))

    key = "choose_product"
    cols = [f"makers_{p}_{key}" for p in P]
    print(f"\nSCENARIO 8: households making each product "
          f"({cfg['choose_product']['crowding']:.0%} crowding, "
          f"{cfg['choose_product']['switches_per_year']} switches a year)")
    for y in sorted({1, 2, 5, 10, 20, 50, n} & set(years.index)):
        print(f"  year {y:3d}: " + ", ".join(f"{years.loc[y, c]:.0f} {name[p]}" for p, c in zip(P, cols)))
    d8 = df[df.scenario == key]
    avg_out = {p: (d8[f"produced_{p}"] * d8.households).sum()
               / d8.households[d8[f"produced_{p}"] > 0].sum() for p in P}
    print("  average output per producer: " + ", ".join(f"{avg_out[p]:.0f} {name[p]}" for p in P))

    gold_summary(df, years, cfg)
    capital_summary(df, years, cfg)

    print(f"\nUTILITY PER HOUSEHOLD across {n} years (by what they make)")
    s = df.groupby(["scenario", "group"], observed=True).utility_per_household.agg(
        worst_year="min", best_year="max")
    s.insert(0, "average", group_average(df))
    print(s.rename(index=SCENARIOS, level=0).round(2).to_string())

    avg = economy_average(df)
    print("\nWHOLE ECONOMY, average utility per household per year")
    for k, label in SCENARIOS.items():
        print(f"  {label:36s} {avg[k]:6.2f}   vs 2 {avg[k] / avg['split_no_trade'] - 1:+7.1%}"
              f"   vs 6 {avg[k] / avg['bonus_split'] - 1:+7.1%}")
    print("\n  Storage on its own:")
    for key, without in STORAGE_PAIRS:
        print(f"    {SCENARIOS[key]:24s} vs {SCENARIOS[without]:24s} {avg[key] / avg[without] - 1:+.2%}")


def gold_summary(df, years, cfg):
    name = cfg["products"]
    d = df[df.scenario == "gold"]
    n = d.year.nunique()
    print(f"\nSCENARIO 9: GOLD ({cfg['gold']['start']} each to start, "
          f"spend {cfg['gold']['spend_share']:.0%} of income + gold each year, "
          f"household luck ±{cfg['gold']['household_luck']:.0%})")
    print("  prices in gold, average (lowest-highest): " + ", ".join(
        f"{name[p]} {years[f'gold_price_{p}'].mean():.2f} "
        f"({years[f'gold_price_{p}'].min():.2f}-{years[f'gold_price_{p}'].max():.2f})" for p in P))
    num = P[NUMERAIRE]
    print(f"  same prices in {name[num]}: " + ", ".join(
        f"{name[p]} {(years[f'gold_price_{p}'] / years[f'gold_price_{num}']).mean():.2f}"
        for p in P if p != num) + "   (compare scenario 3 above)")
    by = d.groupby(["year", "group"], observed=True)[["income_gold", "gold"]].mean().unstack()
    print("  average per household, by what they make:")
    for y in sorted({1, 2, 5, 10, 25, 50, n} & set(by.index)):
        print(f"    year {y:3d}  income " + "  ".join(f"{g} {by.loc[y, ('income_gold', g)]:6.1f}"
                                            for g in cfg["groups"])
              + "   | gold held " + "  ".join(f"{g} {by.loc[y, ('gold', g)]:6.1f}" for g in cfg["groups"]))
    last = d[d.year == n].gold
    print(f"  gold held after year {n}: poorest {last.min():.0f}, median {last.median():.0f}, "
          f"richest {last.max():.0f}; richest 10% hold {last.nlargest(len(last) // 10).sum() / last.sum():.0%} of all gold")
    print(f"  inequality (Gini, 0 = equal): gold year 1 {years.gini_gold.iloc[0]:.3f} -> year {n} "
          f"{years.gini_gold.iloc[-1]:.3f}; income averages {years.gini_income.mean():.3f}")


def capital_summary(df, years, cfg):
    name = cfg["products"]
    n = df.year.nunique()
    groups = list(cfg["capital_economy"]["households"])
    print(f"\nSCENARIOS 10 and 11: CARPENTRY"
          f" (machines return {cfg['machines']['first_return']:.0%}, then "
          f"{cfg['machines']['drop_per_machine']:.0%} less each; loans at {cfg['loans']['interest']:.0%})")
    for key in CAPITAL:
        d = df[df.scenario == key]
        y = years
        print(f"  {SCENARIOS[key]}")
        print("    prices in gold, average: " + ", ".join(
            f"{name[p]} {y[f'price_{p}_{key}'].mean():.2f}" for p in "abc")
              + f", chair {y[f'price_chair_{key}'].mean():.2f}, machine {y[f'price_machine_{key}'].mean():.2f}")
        print(f"    per year: {y[f'machines_bought_{key}'].mean():.1f} machines and "
              f"{y[f'chairs_bought_{key}'].mean():.1f} chairs bought; "
              f"{y[f'machines_in_use_{key}'].mean():.0f} machines in use on average")
        if SETUP[key].get("loans"):
            print(f"    debt outstanding: average {y[f'debt_{key}'].mean():.0f} gold, "
                  f"peak {y[f'debt_{key}'].max():.0f}; lost to defaults over {n} years: "
                  f"{y[f'defaults_{key}'].sum():.1f} gold")
        by = d.groupby(["year", "group"], observed=True)[
            ["income_gold", "net_wealth", "machines_owned", "chairs_owned", "owed", "lent"]].mean()
        print("    average per household, by what they make:")
        print("      " + " " * 10 + "".join(f"{g:>34s}" for g in groups))
        print("      " + " " * 10 + "".join(f"{'income  wealth  machines chairs':>34s}" for g in groups))
        for yr in sorted({1, 5, 10, 25, 50, n} & set(by.index.get_level_values(0))):
            line = "".join(f"{by.loc[(yr, g), 'income_gold']:8.0f}{by.loc[(yr, g), 'net_wealth']:8.0f}"
                           f"{by.loc[(yr, g), 'machines_owned']:9.1f}{by.loc[(yr, g), 'chairs_owned']:9.1f}"
                           for g in groups)
            print(f"      year {yr:3d} {line}")
        if SETUP[key].get("loans"):
            last = by.loc[n]
            print("    after year " + str(n) + ": " + ", ".join(
                f"{g} owe {last.loc[g, 'owed']:.0f} / are owed {last.loc[g, 'lent']:.0f}" for g in groups))
        w = d[d.year == n].net_wealth
        print(f"    wealth after year {n}: poorest {w.min():.0f}, median {w.median():.0f}, "
              f"richest {w.max():.0f}; richest 10% hold {w.nlargest(len(w) // 10).sum() / w.sum():.0%}; "
              f"Gini {gini(w):.3f} (income Gini {gini(d[d.year == n].income_gold):.3f})")


# Reference categorical palette slots, text and grid inks
PRODUCT_COLOR = {"a": "#257de0", "b": "#f2a600", "c": "#ec4647"}  # blue, yellow, red
CARPENTER_COLOR = "#6a4ce2"  # violet
# Scenarios 6a/6b reuse the hue of their counterpart (2 split, 3 trade) dashed.
SCEN_STYLE = {
    "steady_split":         ("#999999", (0, (4, 2))),
    "split_no_trade":       ("#00b894", "-"),
    "specialise_and_trade": ("#6a4ce2", "-"),
    "trade_and_store":      ("#ee7fac", "-"),
    "split_and_store":      ("#008a17", "-"),
    "bonus_split":          ("#00b894", (0, (3, 2))),
    "bonus_trade":          ("#6a4ce2", (0, (3, 2))),
    "choose_product":       ("#191919", "-"),
    "gold":                 ("#6a4ce2", (0, (1, 1))),
    "capital":              ("#f47230", "-"),
    "loans":                ("#ee7fac", "-"),
}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def legend_above(ax, **kw):
    """Legend in its own row between the title and the plot."""
    items = len([l for l in ax.get_legend_handles_labels()[1] if not l.startswith("_")])
    rows = -(-items // kw.get("ncols", 1))
    ax.set_title(ax.get_title(loc="left"), loc="left", fontweight="bold", pad=10 + 16 * rows)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9,
              borderaxespad=0.2, handlelength=2.2, columnspacing=1.4, **kw)


def wellbeing(ax, df, cfg, keys):
    econ = (df.assign(t=df.utility_per_household * df.households)
              .groupby(["year", "scenario"], observed=True).t.sum()
            / df.groupby(["year", "scenario"], observed=True).households.sum()).unstack()
    for key in keys:
        color, dash = SCEN_STYLE[key]
        ax.plot(econ.index, econ[key], color=color, linewidth=1.8, linestyle=dash,
                label=SCENARIOS[key])
    ax.set_ylabel("Utility per household")
    ax.set_ylim(bottom=0)
    ax.set_title("Average wellbeing", loc="left", fontweight="bold")
    ax.set_xlabel("Year")


def chart(df, years, sweep, cfg):
    name = cfg["products"]
    num = name[P[NUMERAIRE]]
    groups = all_groups(cfg)
    gcolor = group_colors(cfg)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    # 1. Average utility per household by scenario, one bar per group
    avg = group_average(df)
    fig, ax = plt.subplots(figsize=(17, 5.4))
    style(ax)
    width, gap = 0.2, 0.015
    for i, g in enumerate(groups):
        vals = [avg.get((s, g), np.nan) for s in SCENARIOS]
        xs = [x + (i - (len(groups) - 1) / 2) * (width + gap) for x in range(len(SCENARIOS))]
        label = (f"{g} (or makers of {name[cfg['groups'][g]['specialises_in']]})" if g in cfg["groups"]
                 else g)
        bars = ax.bar(xs, vals, width, color=gcolor[g], label=label)
        ax.bar_label(bars, labels=["" if np.isnan(v) else f"{v:.1f}" for v in vals],
                     color=INK2, fontsize=7, padding=3)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    for x, text in ((4.5, "same skills for everyone →"), (7.5, "gold money →"),
                    (8.5, "carpentry →")):
        ax.axvline(x, color=GRID, linewidth=1)
        ax.text(x + 0.1, ax.get_ylim()[1] * 0.97, text, color=INK2, fontsize=9, va="top")
    ax.set_xticks(range(len(SCENARIOS)), [l.replace(", ", ",\n").replace(" + ", " +\n")
                                         for l in SCENARIOS.values()], fontsize=8.5)
    ax.set_ylabel("Average utility per household")
    ax.set_title(f"Wellbeing per household, average over {df.year.nunique()} years",
                 loc="left", fontweight="bold")
    legend_above(ax, ncols=len(groups))
    fig.tight_layout()
    fig.savefig(OUT / "utility_by_scenario.png", dpi=150)
    plt.close(fig)

    # 2. Over time, scenarios 0-5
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

    wellbeing(u_ax, df, cfg, list(SCENARIOS)[:5])
    legend_above(u_ax, ncols=3)
    fig.tight_layout()
    fig.savefig(OUT / "over_time.png", dpi=150)
    plt.close(fig)

    # 3. Scenarios 6 and 8: who makes what, prices, wellbeing
    fig, (c_ax, p_ax, u_ax) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for ax in (c_ax, p_ax, u_ax):
        style(ax)
    for p in P:
        c_ax.plot(years.index, years[f"makers_{p}_choose_product"], color=PRODUCT_COLOR[p],
                  linewidth=2, label=name[p])
    c_ax.set_ylabel("Households")
    c_ax.set_ylim(bottom=0)
    c_ax.set_title("Scenario 8: how many households make each product", loc="left", fontweight="bold")
    legend_above(c_ax, ncols=3)

    for p in P:
        if p == P[NUMERAIRE]:
            continue
        p_ax.plot(years.index, years[f"price_{p}_bonus_trade"], color=PRODUCT_COLOR[p],
                  linewidth=2, linestyle=(0, (3, 2)), label=f"{name[p]}, 7 fixed mix")
        p_ax.plot(years.index, years[f"price_{p}_choose_product"], color=PRODUCT_COLOR[p],
                  linewidth=2, label=f"{name[p]}, 8 choose product")
    p_ax.set_ylabel(f"Price in {num}")
    p_ax.set_ylim(bottom=0)
    p_ax.set_title(f"Prices: how much {num} one unit buys", loc="left", fontweight="bold")
    legend_above(p_ax, ncols=2)

    wellbeing(u_ax, df, cfg, ["split_no_trade", "specialise_and_trade", "bonus_split",
                              "bonus_trade", "choose_product"])
    legend_above(u_ax, ncols=3)
    fig.tight_layout()
    fig.savefig(OUT / "same_skills.png", dpi=150)
    plt.close(fig)

    gold_chart(df, years, cfg)
    capital_chart(df, years, cfg)

    # 4. How storage pays as spoilage changes
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax)
    for key, without in STORAGE_PAIRS:
        sw = sweep[sweep.scenario == key]
        ax.plot(sw.loss * 100, sw.gain_vs_no_storage * 100, color=SCEN_STYLE[key][0],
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


def gold_chart(df, years, cfg):
    name = cfg["products"]
    d = df[df.scenario == "gold"]
    gcolor = {g: PRODUCT_COLOR[cfg["groups"][g]["specialises_in"]] for g in cfg["groups"]}
    fig, axes = plt.subplots(5, 1, figsize=(10, 16), sharex=True)
    p_ax, i_ax, w_ax, g_ax, u_ax = axes
    for ax in axes:
        style(ax)

    for p in P:
        p_ax.plot(years.index, years[f"gold_price_{p}"], color=PRODUCT_COLOR[p], linewidth=2, label=name[p])
    p_ax.set_ylabel("Gold per unit")
    p_ax.set_ylim(bottom=0)
    p_ax.set_title("Scenario 9: prices in gold", loc="left", fontweight="bold")
    legend_above(p_ax, ncols=3)

    inc = d.groupby(["year", "group"], observed=True).income_gold.mean().unstack()
    for g in inc:
        i_ax.plot(inc.index, inc[g], color=gcolor[g], linewidth=2, label=g)
    i_ax.set_ylabel("Gold per year")
    i_ax.set_ylim(bottom=0)
    i_ax.set_title("Income: average gold earned per household", loc="left", fontweight="bold")
    legend_above(i_ax, ncols=3)

    for (g, hh), one in d.groupby(["group", "household"], observed=True):
        w_ax.plot(one.year, one.gold, color=gcolor[g], linewidth=0.6, alpha=0.35)
    avg = d.groupby(["year", "group"], observed=True).gold.mean().unstack()
    for g in avg:
        w_ax.plot(avg.index, avg[g], color=gcolor[g], linewidth=2.5, label=f"{g} (average)")
    w_ax.axhline(cfg["gold"]["start"], color=INK2, linewidth=1, linestyle=":")
    w_ax.set_ylabel("Gold held")
    w_ax.set_ylim(bottom=0)
    w_ax.set_title("Wealth: gold held per household", loc="left", fontweight="bold")
    w_ax.text(0, -0.13, "Thin lines: each household. Thick: group average. Dotted: starting gold.",
              transform=w_ax.transAxes, color=INK2, fontsize=8.5)
    legend_above(w_ax, ncols=3)

    g_ax.plot(years.index, years.gini_gold, color=INK, linewidth=2, label="gold held")
    g_ax.plot(years.index, years.gini_income, color=INK2, linewidth=2, linestyle=(0, (3, 2)),
              label="income")
    g_ax.set_ylabel("Gini (0 = equal)")
    g_ax.set_ylim(bottom=0)
    g_ax.set_title("Inequality between households", loc="left", fontweight="bold")
    legend_above(g_ax, ncols=2)

    wellbeing(u_ax, df, cfg, ["specialise_and_trade", "gold"])
    legend_above(u_ax, ncols=2)
    fig.tight_layout()
    fig.savefig(OUT / "gold.png", dpi=150)
    plt.close(fig)


def capital_chart(df, years, cfg):
    gcolor = group_colors(cfg)
    groups = list(cfg["capital_economy"]["households"])
    fig, axes = plt.subplots(6, 1, figsize=(10, 19), sharex=True)
    p_ax, m_ax, w_ax, d_ax, g_ax, u_ax = axes
    for ax in axes:
        style(ax)
    dash = {"capital": "-", "loans": (0, (3, 2))}
    tag = {"capital": "10", "loans": "11"}

    for key in CAPITAL:
        p_ax.plot(years.index, years[f"price_machine_{key}"], color=CARPENTER_COLOR, linewidth=2,
                  linestyle=dash[key], label=f"machine ({tag[key]})")
        p_ax.plot(years.index, years[f"price_chair_{key}"], color=INK2, linewidth=2,
                  linestyle=dash[key], label=f"chair ({tag[key]})")
    p_ax.set_ylabel("Gold")
    p_ax.set_ylim(bottom=0)
    p_ax.set_title("Prices of machines and chairs (solid = 10, dashed = 11 with loans)",
                   loc="left", fontweight="bold")
    legend_above(p_ax, ncols=4)

    for key in CAPITAL:
        d = df[df.scenario == key]
        mach = d.groupby(["year", "group"], observed=True).machines_owned.mean().unstack()
        wealth = d.groupby(["year", "group"], observed=True).net_wealth.mean().unstack()
        for g in groups:
            m_ax.plot(mach.index, mach[g], color=gcolor[g], linewidth=2, linestyle=dash[key],
                      label=g if key == "capital" else None)
            w_ax.plot(wealth.index, wealth[g], color=gcolor[g], linewidth=2, linestyle=dash[key],
                      label=g if key == "capital" else None)
    m_ax.set_ylabel("Machines")
    m_ax.set_ylim(bottom=0)
    m_ax.set_title("Machines owned per household (solid = 10, dashed = 11)", loc="left", fontweight="bold")
    legend_above(m_ax, ncols=4)
    w_ax.set_ylabel("Gold")
    w_ax.set_title("Wealth per household: gold + loans - debt + machines & chairs",
                   loc="left", fontweight="bold")
    legend_above(w_ax, ncols=4)

    d = df[df.scenario == "loans"]
    owed = d.groupby(["year", "group"], observed=True).owed.mean().unstack()
    lent = d.groupby(["year", "group"], observed=True).lent.mean().unstack()
    for g in groups:
        d_ax.plot(owed.index, owed[g], color=gcolor[g], linewidth=2, label=f"{g} owe")
        d_ax.plot(lent.index, -lent[g], color=gcolor[g], linewidth=1.2, linestyle=(0, (1, 1)))
    d_ax.axhline(0, color=INK2, linewidth=1)
    d_ax.set_ylabel("Gold (owed up, lent down)")
    d_ax.set_title("Scenario 11: debt owed (solid) and lent out (dotted, below 0)",
                   loc="left", fontweight="bold")
    legend_above(d_ax, ncols=4)

    for key, color, label in (("gold", INK2, "9. gold only"), ("capital", INK, "10. carpentry"),
                              ("loans", "#ee7fac", "11. carpentry + loans")):
        sub = df[df.scenario == key]
        col = "net_wealth" if key in CAPITAL else "gold"
        gi = sub.groupby("year")[col].apply(gini)
        g_ax.plot(gi.index, gi, color=color, linewidth=2, label=label)
    g_ax.set_ylabel("Gini (0 = equal)")
    g_ax.set_ylim(bottom=0)
    g_ax.set_title("Wealth inequality between households", loc="left", fontweight="bold")
    legend_above(g_ax, ncols=3)

    wellbeing(u_ax, df, cfg, ["gold", "capital", "loans"])
    legend_above(u_ax, ncols=3)
    fig.tight_layout()
    fig.savefig(OUT / "carpentry.png", dpi=150)
    plt.close(fig)


def fish_chart(df, cfg):
    """Fish population over time. Scenarios with the same fishing effort share a line."""
    stock = df.groupby(["year", "scenario"], observed=True).fish_stock.first().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    style(ax)
    lines = {}
    for key in SCENARIOS:
        path = tuple(np.round(stock[key].values, 6))
        lines.setdefault(path, []).append(key)
    for keys in lines.values():
        color, dash = SCEN_STYLE[keys[0]]
        nums = ", ".join(SCENARIOS[k].split(".")[0] for k in keys)
        ax.plot(stock.index, stock[keys[0]] * 100, color=color, linewidth=2, linestyle=dash,
                label=f"scenario {nums}")
    ax.axhline(50, color=INK2, linewidth=1, linestyle=":")
    ax.text(stock.index.max(), 51, "half the limit: fastest regrowth", color=INK2, fontsize=8.5, ha="right")
    ax.set_ylabel("Fish population (% of natural limit)")
    ax.set_xlabel("Year")
    ax.set_ylim(0, 105)
    f = cfg["fish_stock"]
    ax.set_title(f"Fish population: regrows up to {f['growth']:.0%} a year, "
                 f"fishers take {1 / f['limit_multiple']:.0%} of it", loc="left", fontweight="bold")
    legend_above(ax, ncols=3)
    fig.tight_layout()
    fig.savefig(OUT / "fish.png", dpi=150)
    plt.close(fig)


ABOUT = {
    "steady_split": "Everyone splits time evenly across all products, no trade, and bread and wine have no good or bad years.",
    "split_no_trade": "Everyone splits time evenly, no trade. Bread and wine have good and bad years.",
    "specialise_and_trade": "Each group makes only what it's best at, then trades at prices that clear the markets.",
    "trade_and_store": "As 3, plus storage: fish can't be stored, bread keeps 5 years, wine keeps forever.",
    "split_and_store": "As 2 (no trade), plus the same storage rules.",
    "bonus_split": "Everyone has the same skills; full-time work gets a bonus (bread +20%, wine 120 vs 90). Split time, no trade.",
    "bonus_trade": "Same skills and bonus, but each household works full-time on one product and trades.",
    "choose_product": "As 7, but households switch to whatever pays best, and each extra producer of bread or wine makes 2% less.",
    "gold": "As 3, but trade uses gold: each household starts with 100 gold and spends half of income + savings each year.",
    "capital": "Gold economy with 25 each of fishers, bakers, winemakers and carpenters. Carpenters make chairs (last 5 years) and machines (raise output for 5 years).",
    "loans": "As 10, plus households with spare gold lend it at interest to households that want machines.",
}


def write_report(text, df, cfg):
    """One HTML page with every table and chart, rebuilt on each run."""
    import base64
    import html
    from datetime import date

    avg = economy_average(df)
    hungry = df.groupby("scenario", observed=True).apply(
        lambda d: (d.hungry * d.households).sum() / d.households.sum(), include_groups=False)
    end = df[df.year == df.year.max()]
    rows = []
    for key, label in SCENARIOS.items():
        e = end[end.scenario == key]
        rows.append(f"<tr><td class=name>{html.escape(label)}</td>"
                    f"<td class=desc>{html.escape(ABOUT.get(key, ''))}</td>"
                    f"<td class=num>{avg[key]:.2f}</td>"
                    f"<td class=num>{avg[key] / avg['split_no_trade'] - 1:+.0%}</td>"
                    f"<td class=num>{hungry[key]:.0%}</td>"
                    f"<td class=num>{e.fish_stock.iloc[0]:.0%}</td></tr>")
    charts = [
        ("utility_by_scenario.png", "Wellbeing by scenario and group"),
        ("fish.png", "Fish population"),
        ("over_time.png", "Scenarios 1-5 over time: harvests, prices, storage, wellbeing"),
        ("same_skills.png", "Scenarios 6-8: same skills, specialisation and choosing what to make"),
        ("gold.png", "Scenario 9: gold money, income and wealth"),
        ("carpentry.png", "Scenarios 10-11: carpentry, machines, loans and wealth"),
        ("storage_vs_loss.png", "Storage: what it adds as spoilage changes"),
    ]
    figs = []
    for fname, caption in charts:
        f = OUT / fname
        if f.exists():
            b64 = base64.b64encode(f.read_bytes()).decode()
            figs.append(f"<figure id='{fname[:-4]}'><figcaption>{html.escape(caption)}</figcaption>"
                        f"<img alt='{html.escape(caption)}' src='data:image/png;base64,{b64}'></figure>")
    nav = " · ".join(f"<a href='#{f[:-4]}'>{html.escape(c.split(':')[0])}</a>" for f, c in charts)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trade Model Results</title>
<style>
:root {{ --bg:#ffffff; --surface:#f6f6f4; --text:#191919; --muted:#666666; --line:#e5e5e5; --accent:#257de0; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg:#191919; --surface:#222222; --text:#efefef; --muted:#9c9c9c; --line:#333333; --accent:#338ced; }} }}
:root[data-theme="dark"] {{ --bg:#191919; --surface:#222222; --text:#efefef; --muted:#9c9c9c; --line:#333333; --accent:#338ced; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text);
  font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:24px 16px 64px; }}
h1 {{ font-size:26px; margin:0 0 4px; }}
h2 {{ font-size:18px; margin:36px 0 12px; }}
.meta, .desc, figcaption {{ color:var(--muted); }}
nav {{ margin:12px 0 8px; font-size:14px; }}
a {{ color:var(--accent); }}
.table-wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }}
th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ font-weight:600; white-space:nowrap; }}
td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
td.name {{ font-weight:600; white-space:nowrap; }}
figure {{ margin:32px 0; }}
figcaption {{ font-weight:600; color:var(--text); margin-bottom:8px; }}
img {{ max-width:100%; height:auto; background:#fff; border-radius:6px; }}
pre {{ background:var(--surface); padding:16px; border-radius:8px; overflow-x:auto; font-size:12px; line-height:1.4; }}
</style></head>
<body><main>
<h1>Trade model results</h1>
<div class=meta>{df.year.nunique()} years · seed {cfg.get('seed')} · generated {date.today().isoformat()} from models/inputs.yaml</div>
<nav>{nav} · <a href='#details'>All numbers</a></nav>
<h2>Scenarios at a glance</h2>
<div class=table-wrap><table>
<thead><tr><th>Scenario</th><th>What happens</th><th class=num>Utility per household</th>
<th class=num>vs 2</th><th class=num>Hungry years</th><th class=num>Fish left at end</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class=meta>Utility is the average per household per year. Hungry years: share of household-years below the food minimum (utility 0).
Scenarios 10-11 have a different population (25 of each of 4 groups) and chairs add utility, so compare them with each other and with 9.</p>
{''.join(figs)}
<h2 id=details>All numbers</h2>
<pre>{html.escape(text)}</pre>
</main></body></html>"""
    (OUT / "report.html").write_text(page)


def main():
    import contextlib
    import io

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "inputs.yaml"
    cfg = yaml.safe_load(path.read_text())
    OUT.mkdir(exist_ok=True)
    df, years = run(cfg)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        summarise(df, years, cfg)
    print(buf.getvalue(), end="")

    losses = {cfg["storage"][p]["loss"] for p in sweep_products(cfg)}
    sweep = storage_sweep(cfg, sorted({0, 0.05, 0.1, 0.2, 0.5} | losses))
    vary = " & ".join(cfg["products"][p] for p in sweep_products(cfg))
    sweep_text = (f"\nWHAT IF {vary} storage loss were different? (4 vs 3, and 5 vs 2)\n"
                  + sweep.assign(scenario=sweep.scenario.map(SCENARIOS), loss=sweep.loss.map("{:.0%}".format),
                                 gain_vs_no_storage=sweep.gain_vs_no_storage.map("{:+.2%}".format))
                  .round(3).to_string(index=False))
    print(sweep_text)

    df.to_csv(OUT / "results.csv", index=False)
    years.to_csv(OUT / "yearly.csv")
    sweep.to_csv(OUT / "storage_sweep.csv", index=False)
    chart(df, years, sweep, cfg)
    fish_chart(df, cfg)
    write_report(buf.getvalue() + sweep_text, df, cfg)
    print(f"\nWrote results.csv, yearly.csv, storage_sweep.csv, charts and report.html to {OUT}/")


if __name__ == "__main__":
    main()

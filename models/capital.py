"""Scenarios 10 and 11: a gold economy with carpenters, who make chairs (lasting
consumer goods) and machines (capital goods that raise a household's output).
Scenario 11 adds loans at interest so households can borrow to buy machines.

Every household is tracked individually. Goods traded each year:
  fish, bread, wine (eaten that year) and carpentry work ("chair units");
  a machine costs `chairs_per_machine` chair units.
"""

import numpy as np
from scipy.optimize import root

from fish import FishStock

GOODS = ("a", "b", "c", "d")  # d = carpentry work, measured in chairs


def annuity(r, life):
    """Share of a machine's price it must earn back each year, over `life` years,
    to return r a year on top of its cost."""
    r = np.asarray(r, dtype=float)
    safe = np.where(np.abs(r) < 1e-9, 1e-9, r)
    return np.where(np.abs(r) < 1e-9, 1 / life, safe / (1 - (1 + safe) ** -life))


class CapitalEconomy:
    def __init__(self, model, cfg, h, loans):
        self.m, self.cfg, self.h, self.loans = model, cfg, h, loans
        groups = cfg["capital_economy"]["households"]
        self.names = list(groups)
        self.grp = np.repeat(np.arange(len(groups)), list(groups.values()))
        self.n = len(self.grp)
        carp = cfg["carpentry"]
        self.per_machine = carp["chairs_per_machine"]
        own, base = [], []
        for g in self.names:
            if g in cfg["groups"]:
                p = cfg["groups"][g]["specialises_in"]
                own.append(GOODS.index(p))
                base.append(cfg["groups"][g]["max_output"][p])
            else:  # carpenters
                own.append(3)
                base.append(carp["chairs_per_year"])
        self.own = np.array(own)[self.grp]
        self.base = np.array(base, dtype=float)[self.grp]

        ch, mc = cfg["chairs"], cfg["machines"]
        self.u0, self.decay, self.chair_life = ch["first_chair_utility"], ch["each_extra"], ch["life"]
        self.r0, self.slope, self.machine_life = mc["first_return"], mc["drop_per_machine"], mc["life"]
        self.rate = cfg["loans"]["interest"] if loans else 0.0
        self.loan_years = cfg["loans"]["years"]
        self.hurdle = self.rate  # what spare gold could earn instead
        grid = np.linspace(-0.9, 3, 4000)
        self._ann_grid = (annuity(grid, self.machine_life), grid)

        g = cfg["gold"]
        self.phi, self.start = g["spend_share"], g["start"]
        self.reserve = g.get("reserve_share", 0.25)
        rng = np.random.default_rng((cfg.get("seed") or 0) + 1)
        self.luck = rng.uniform(1 - g.get("household_luck", 0), 1 + g.get("household_luck", 0),
                                (len(h), self.n))

    # ------------------------------------------------------------ choices
    def chair_utility(self, count):
        return self.u0 * (1 - self.decay ** count) / (1 - self.decay)

    def choose_chairs(self, budget, owned, p_chair, p_cons, need):
        """How many chairs to buy out of this year's spending budget: buy until the
        last chair's value over its life equals the utility of spending that gold
        on fish, bread and wine this year."""
        m = self.m
        sig = 1 / (1 - m.rho)
        S = p_cons @ (m.w / p_cons) ** sig  # utility of B on goods = B^rho * S^(1-rho)
        k = self.u0 * -np.log(self.decay) / (1 - self.decay) * self.chair_life

        def gap(c):  # >0 means another chair is worth more than the goods it replaces
            spend = np.maximum(budget - p_chair * c, 1e-9)
            return k * self.decay ** (owned + c) - p_chair * m.rho * spend ** (m.rho - 1) * S ** (1 - m.rho)

        cmax = np.maximum(0.0, (budget - need) / p_chair)
        lo, hi = np.zeros(self.n), cmax.copy()
        buy = (gap(lo) > 0) & (cmax > 0)
        hi = np.where(buy, hi, 0.0)
        top = buy & (gap(hi) > 0)
        for _ in range(50):
            mid = (lo + hi) / 2
            pos = gap(mid) > 0
            lo, hi = np.where(pos, mid, lo), np.where(pos, hi, mid)
        return np.where(top, cmax, np.where(buy, lo, 0.0))

    def machines_wanted(self, owned, prices):
        """How many machines a household wants in total: up to the one whose return,
        at today's prices, just beats the hurdle (0% or the loan rate)."""
        p_machine = prices[3] * self.per_machine
        # a machine adds less when there is less to work with (e.g. few fish left)
        dearer = ((p_machine / (prices[self.own] * self.expect[self.own]))
                  / (self.p_machine0 / self.p0[self.own]))
        target = annuity(self.hurdle, self.machine_life) * dearer
        r_star = np.interp(target, *self._ann_grid)
        return np.maximum(0.0, (self.r0 - r_star) / self.slope)

    def boost_for(self, owned, buying):
        """Extra output a year (in the household's own product) from buying machines
        number owned+1 ... owned+buying, sized from the normal-year prices."""
        mid = owned + buying / 2
        r = self.r0 - self.slope * mid
        return buying * annuity(r, self.machine_life) * self.p_machine0 / self.p0[self.own]

    # ------------------------------------------------------------ one year
    def decide(self, p, made, st, allow_machines=True):
        m = self.m
        p_cons, p_chair = p[:3], p[3]
        p_machine = p_chair * self.per_machine
        income = (made * p).sum(1)
        paid = np.minimum(st["due"], income + st["gold"])
        claims = st["claims"]
        receipts = paid.sum() * claims / claims.sum() if claims.sum() > 0 else np.zeros(self.n)
        have = income + st["gold"] - paid + receipts
        need = m.minimum * p_cons[m.food].min() * (1 + 1e-9)
        spend = np.maximum(self.phi * have, np.minimum(have, need))
        chairs = self.choose_chairs(spend, st["chairs_owned"], p_chair, p_cons, need)
        goods = m.spend_many(p_cons, spend - p_chair * chairs)
        spare = np.maximum(0.0, have - spend - self.reserve * have)  # above the reserve
        k_own = borrow = lend = np.zeros(self.n)
        if allow_machines:
            want = np.maximum(0.0, self.machines_wanted(st["machines_owned"], p) - st["machines_owned"])
            k_own = np.minimum(want, spare / p_machine)
            if self.loans:
                wish = (want - k_own) * p_machine
                offer = spare - k_own * p_machine
                deal = min(wish.sum(), offer.sum())
                borrow = wish * deal / wish.sum() if wish.sum() > 0 else wish * 0
                lend = offer * deal / offer.sum() if offer.sum() > 0 else offer * 0
        bought = k_own + borrow / p_machine
        demand = np.concatenate([goods.sum(0), [chairs.sum() + self.per_machine * bought.sum()]])
        return dict(income=income, paid=paid, receipts=receipts, have=have, spend=spend,
                    chairs=chairs, goods=goods, machines=bought, k_own=k_own,
                    borrow=borrow, lend=lend, demand=demand)

    def clear(self, made, st, guess, allow_machines=True):
        supply = made.sum(0)

        def excess(z):
            return (self.decide(np.exp(z), made, st, allow_machines)["demand"] - supply) / supply

        def worst(z):
            return np.abs(excess(z)).max()

        z = np.log(guess)
        best = z
        for attempt in range(4):
            sol = root(excess, z, method="hybr")
            if worst(sol.x) < worst(best):
                best = sol.x
            if worst(best) < 1e-8:
                break
            # nudge prices towards clearing (raise where demand exceeds supply), then retry
            z = best.copy()
            for _ in range(200):
                z = np.clip(z + 0.3 * np.clip(excess(z), -1, 1), -60, 60)
            if worst(z) < worst(best):
                best = z
        if worst(best) > 1e-2:
            print(f"  note: markets only cleared to {worst(best):.1e}; purchases scaled to supply")
        p = np.exp(best)
        return p, self._match_supply(self.decide(p, made, st, allow_machines), supply, p)

    def _match_supply(self, d, supply, p):
        """Scale purchases so exactly what was made is bought, and charge buyers for
        what they actually get. Keeps every gold coin accounted for even if the
        solver left markets slightly out of balance."""
        ratio = np.where(d["demand"] > 0, supply / np.maximum(d["demand"], 1e-300), 1.0)
        d = dict(d)
        d["goods"] = d["goods"] * ratio[:3]
        d["chairs"] = d["chairs"] * ratio[3]
        d["machines"] = d["machines"] * ratio[3]
        p_machine = p[3] * self.per_machine
        # what buyers pay for machines out of their own gold (borrowed gold is used first)
        d["k_own"] = (d["machines"] * p_machine - d["borrow"]) / p_machine
        d["spend"] = d["goods"] @ p[:3] + d["chairs"] * p[3]
        return d

    def fresh_state(self):
        L = self.machine_life + 1  # slot 0 = bought this year; slots 1..life produce
        return dict(gold=np.full(self.n, float(self.start)),
                    mach=np.zeros((self.n, L)), boost=np.zeros((self.n, L)), mach_cost=np.zeros((self.n, L)),
                    chair=np.zeros((self.n, self.chair_life)), chair_cost=np.zeros((self.n, self.chair_life)),
                    loan_orig=np.zeros((self.n, self.loan_years + 1)),
                    loan_bal=np.zeros((self.n, self.loan_years + 1)),
                    claims=np.zeros(self.n))

    # ------------------------------------------------------------ simulation
    def run(self, key):
        m, h = self.m, self.h
        # Normal-year prices with no machines yet: machines are sized from these.
        st = self.fresh_state()
        self._derived(st)
        made0 = self._made(st, np.ones(3), np.ones(self.n))
        guess = np.array([0.6, 0.6, 1.2, 1.5])
        self.p0, _ = self.clear(made0, st, guess, allow_machines=False)
        self.p0 = np.asarray(self.p0)
        self.expect = np.ones(4)
        self.p_machine0 = self.p0[3] * self.per_machine
        prices = self.p0.copy()
        rows, log = [], []
        fish = FishStock(self.cfg, made0[:, 0].sum())
        total_gold = st["gold"].sum()
        for t, (year, r) in enumerate(h.iterrows()):
            _age(st)
            self._derived(st)
            harvest = np.array([r[f"harvest_{p}"] for p in "abc"])
            harvest[0] = fish.factor()
            fish_share = fish.share()
            self.expect[0] = fish.factor()  # what a fishing machine can expect to work with
            made = self._made(st, harvest, self.luck[t])
            fish.update(made[:, 0].sum())
            prices, d = self.clear(made, st, prices)
            self._settle(st, d, prices)
            chairs_now = st["chair"].sum(1)
            fun = np.array([m.utility(x) for x in d["goods"]])
            util = np.where(fun > 0, fun + self.chair_utility(chairs_now), 0.0)
            wealth = self._wealth(st)
            for i in range(self.n):
                rows.append(dict(
                    year=year, scenario=key, group=self.names[self.grp[i]], households=1, household=i,
                    **{f"produced_{p}": made[i, k] for k, p in enumerate("abc")},
                    produced_chairs=made[i, 3],
                    **{f"consumed_{p}": d["goods"][i, k] for k, p in enumerate("abc")},
                    **{f"stored_{p}": 0.0 for p in "abc"},
                    food=d["goods"][i, m.food].sum(),
                    hungry=bool(d["goods"][i, m.food].sum() < m.minimum - 1e-9),
                    utility_per_household=util[i],
                    income_gold=d["income"][i], spent_gold=d["spend"][i], gold=st["gold"][i],
                    chairs_bought=d["chairs"][i], chairs_owned=chairs_now[i],
                    machines_bought=d["machines"][i], machines_owned=st["mach"][i, 1:].sum() + d["machines"][i],
                    lent=st["claims"][i], owed=st["loan_bal"][i].sum(), net_wealth=wealth[i],
                    fish_stock=fish_share))
            log.append(dict(
                **{f"price_{p}": prices[k] for k, p in enumerate("abc")},
                price_chair=prices[3], price_machine=prices[3] * self.per_machine,
                machines_bought=d["machines"].sum(), chairs_bought=d["chairs"].sum(),
                machines_in_use=st["mach"][:, 1:].sum(), debt=st["loan_bal"].sum(),
                lent_this_year=d["lend"].sum(), defaults=(st["_due"] - d["paid"]).sum(),
                gold_check=st["gold"].sum() - total_gold))
        return rows, log

    def _derived(self, st):
        st["machines_owned"] = st["mach"][:, 1:].sum(1)
        st["chairs_owned"] = st["chair"].sum(1)
        orig, bal = st["loan_orig"][:, 1:], st["loan_bal"][:, 1:]
        st["due"] = (orig / self.loan_years + self.rate * bal).sum(1)

    def _made(self, st, harvest, luck):
        made = np.zeros((self.n, 4))
        h4 = np.concatenate([harvest, [1.0]])
        boost = st["boost"][:, 1:].sum(1)
        made[np.arange(self.n), self.own] = (self.base + boost) * h4[self.own] * luck
        return made

    def _settle(self, st, d, p):
        p_machine = p[3] * self.per_machine
        st["_due"] = st["due"].copy()
        # loan payments: principal comes off as scheduled; anything unpaid is lost
        before = st["loan_bal"].sum()
        st["loan_bal"][:, 1:] = np.maximum(0.0, st["loan_bal"][:, 1:] - st["loan_orig"][:, 1:] / self.loan_years)
        after = st["loan_bal"].sum()
        if before > 0:
            st["claims"] *= after / before
        st["claims"] += d["lend"]
        st["loan_orig"][:, 0] = st["loan_bal"][:, 0] = d["borrow"]
        st["gold"] = d["have"] - d["spend"] - d["k_own"] * p_machine - d["lend"]
        st["boost"][:, 0] = self.boost_for(st["machines_owned"], d["machines"])
        st["mach"][:, 0] = d["machines"]
        st["mach_cost"][:, 0] = d["machines"] * p_machine
        st["chair"][:, 0] = d["chairs"]
        st["chair_cost"][:, 0] = d["chairs"] * p[3]

    def _wealth(self, st):
        """Gold + loans owed to you - debt + what machines and chairs are still worth
        (price paid, written down evenly over their life)."""
        Lm, Lc = self.machine_life, self.chair_life
        left_m = (Lm - np.arange(Lm + 1)) / Lm  # bought this year: all of it left
        left_c = (Lc - np.arange(Lc)) / Lc
        return (st["gold"] + st["claims"] - st["loan_bal"].sum(1)
                + st["mach_cost"] @ np.clip(left_m, 0, 1) + st["chair_cost"] @ left_c)


def _age(st):
    """A year passes: everything moves one slot older; the oldest drops off."""
    for k in ("mach", "boost", "mach_cost", "chair", "chair_cost", "loan_orig", "loan_bal"):
        a = st[k]
        a[:, 1:] = a[:, :-1].copy()
        a[:, 0] = 0.0

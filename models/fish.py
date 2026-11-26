"""Fish as a living population instead of random good and bad years.

The population starts at its natural limit, `limit_multiple` times what the
fishers catch in year 1. Each year fishers catch the same share of whatever is
there (so a full-time fisher catches normal output x population / limit), and
the population regrows logistically: by up to `growth` a year, fastest at half
the limit and not at all at the limit.
"""


class FishStock:
    def __init__(self, cfg, normal_catch):
        f = cfg["fish_stock"]
        self.growth = f["growth"]
        self.limit = f["limit_multiple"] * normal_catch
        self.size = self.limit

    def factor(self):
        """Catch per unit of fishing effort, compared with year 1."""
        return self.size / self.limit if self.limit > 0 else 0.0

    def share(self):
        return self.factor()

    def update(self, catch):
        """A year passes: the population regrows, then this year's catch comes out."""
        regrow = self.growth * self.size * (1 - self.size / self.limit)
        # never quite zero, so there is always a (very expensive) fish market
        self.size = max(1e-4 * self.limit, self.size + regrow - catch)

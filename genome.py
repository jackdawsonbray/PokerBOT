"""Genome: a decision tree whose leaves hold a random (stochastic) betting policy."""

import copy
import itertools
import math
import random

from baseline_bots import Bot

MAX_DEPTH = 4                 # most splits from root to any leaf

# c(e), q(e) and mu(e) are continuous curves pinned at these points (knots);
# between knots the curve is a straight line, so there are no jumps
N_KNOTS = 10
KNOTS = [i * 3.0 / (N_KNOTS - 1) for i in range(N_KNOTS)]


# maybe add more features here!!!
# vvvvvvvvvvvvvvv

# what a Split can test: name -> (how to read it from an Observation, lowest value, highest value)
# the range only sets where thresholds can sit; values outside it are fine
FEATURES = {
    "street":       (lambda o: o.street,                              0.0, 3.0),   # 0 preflop ... 3 river
    "position":     (lambda o: o.position,                            1.0, 8.0),   # 1 acts first ... 8 last
    "n_active":     (lambda o: o.n_active,                            2.0, 8.0),   # players still in
    "win_chance":   (lambda o: o.equity,                              0.0, 1.0),
    "rel_equity":   (lambda o: o.rel_equity,                          0.0, 3.0),
    "edge":         (lambda o: o.equity - o.pot_odds,                -0.5, 0.5),   # > 0 means priced in
    "facing_raise": (lambda o: float(o.facing_raise),                 0.0, 1.0),
    "bet_faced":    (lambda o: o.to_call / o.pot if o.pot else 0.0,   0.0, 2.0),   # bet to call, in pots
    "spr":          (lambda o: o.stack / o.pot if o.pot else 0.0,     0.0, 20.0),  # stack-to-pot ratio
}

def curve(values, x):
    """Value of the curve at x: straight line between the two knots on either side.
     q(e) = q_k + t * (q_k+1 - q_k)"""
    if x <= KNOTS[0]:
        return values[0]
    for k in range(N_KNOTS - 1):
        lo, hi = KNOTS[k], KNOTS[k + 1]
        if x <= hi:
            t = (x - lo) / (hi - lo)
            return values[k] + t * (values[k + 1] - values[k])
    return values[-1]



# TREE LEAF NODES

class Leaf:
    def __init__(self, c, q, mu, sigma):
        self.c = c            # call-ceiling curve: call any bet up to c(e) * pot, value at each knot
                              # (pot includes the bet we face, so c = 0 always folds, c >= 1 never folds)
        self.q = q            # bet-probability curve: value at each knot
        self.mu = mu          # bet-size curve (in pots): value at each knot
        self.sigma = sigma    # how much bet sizes vary around mu

    @classmethod
    def random(cls, rng):
        return cls(
            c=[rng.random() for _ in range(N_KNOTS)],
            q=[rng.random() for _ in range(N_KNOTS)],
            mu=[rng.uniform(0, 1.5) for _ in range(N_KNOTS)],
            sigma=rng.uniform(0.05, 0.5),
        )

    def leaf_for(self, obs):
        return self

    def depth(self):
        return 0

    def act(self, obs, rng):
        # with probability q(e): bet, size = mu(e) * exp(sigma * Z) * pot
        q = curve(self.q, obs.rel_equity)
        if obs.can_raise and rng.random() < q:
            mu = curve(self.mu, obs.rel_equity)
            size = mu * math.exp(self.sigma * rng.gauss(0, 1)) * obs.pot
            return ("raise", obs.current_bet + size)   # apply_action clamps to min raise / all-in
        # free to check then check (might as well!)
        if obs.to_call == 0:
            return ("call",)
        # bet is under the call ceiling then just call
        if obs.to_call <= curve(self.c, obs.rel_equity) * obs.pot:
            return ("call",)
        # 4. otherwise fold
        return ("fold",)

    def mutate(self, rng, s):
        self.c = [min(1.0, max(0.0, x + rng.gauss(0, s))) for x in self.c]
        self.q = [min(1.0, max(0.0, x + rng.gauss(0, s))) for x in self.q]
        self.mu = [max(0.0, x + rng.gauss(0, s)) for x in self.mu]
        self.sigma *= math.exp(rng.gauss(0, s))        # same as adding noise to log(sigma)


class Split:
    def __init__(self, feature, threshold, yes, no):
        self.feature = feature
        self.threshold = threshold
        self.yes = yes
        self.no = no

    @classmethod
    def random(cls, rng, yes, no):
        feature = rng.choice(list(FEATURES))
        _, lo, hi = FEATURES[feature]
        return cls(feature, rng.uniform(lo, hi), yes, no)

    def leaf_for(self, obs):
        read, _, _ = FEATURES[self.feature]
        branch = self.yes if read(obs) > self.threshold else self.no
        return branch.leaf_for(obs)

    def depth(self):
        return 1 + max(self.yes.depth(), self.no.depth())

    def mutate(self, rng, s):
        _, lo, hi = FEATURES[self.feature]
        self.threshold += rng.gauss(0, s * (hi - lo))
        self.threshold = min(hi, max(lo, self.threshold))


# BUILDING TREES
def seed_tree(rng):
    """The example tree from the proposal, with random leaves."""
    return Split("street", 0.5,
                 yes=Split("n_active", 2.5,                       # postflop
                           yes=Leaf.random(rng),                  #   multiway
                           no=Split("edge", 0.0,                  #   heads-up
                                    yes=Leaf.random(rng),         #     priced in
                                    no=Leaf.random(rng))),        #     priced out
                 no=Split("position", 6.5,                        # preflop
                          yes=Leaf.random(rng),                   #   late position
                          no=Leaf.random(rng)))                   #   early position


def random_tree(rng, depth=MAX_DEPTH, p_split=0.6):
    """Random shape: at each level split with probability p_split, else stop with a leaf."""
    if depth == 0 or rng.random() > p_split:
        return Leaf.random(rng)
    return Split.random(rng,
                        random_tree(rng, depth - 1, p_split),
                        random_tree(rng, depth - 1, p_split))

# TREE OPS

def mutate(tree, rng, s=0.1, structural_rate=0.05):
    """Return a mutated copy; the parent is never changed."""
    tree = copy.deepcopy(tree)

    # structural mutation (rare): split a leaf in two, or collapse a split into one side
    if rng.random() < structural_rate:
        trial = copy.deepcopy(tree)
        parent, side, node = rng.choice(list(nodes(trial)))
        if isinstance(node, Leaf):
            new = Split.random(rng, node, copy.deepcopy(node))
        else:
            new = rng.choice([node.yes, node.no])
        trial = replace(trial, parent, side, new)
        if trial.depth() <= MAX_DEPTH:
            tree = trial
        # parameter mutation (nudge every number in every node)
    for _, _, node in nodes(tree):
        node.mutate(rng, s)
    return tree


def crossover(a, b, rng, tries=10):
    """Child = copy of a, with one random subtree replaced by a random subtree of b."""
    for _ in range(tries):
        child = copy.deepcopy(a)
        parent, side, _ = rng.choice(list(nodes(child)))
        _, _, donor = rng.choice(list(nodes(b)))
        child = replace(child, parent, side, copy.deepcopy(donor))
        if child.depth() <= MAX_DEPTH:
            return child
    return copy.deepcopy(a)          # every try was too deep just copy a parent

def nodes(node, parent=None, side=None):
    """Every node in the tree, with where it hangs: (parent, 'yes' or 'no', node).
    The root's parent is None."""
    yield parent, side, node
    if isinstance(node, Split):
        yield from nodes(node.yes, node, "yes")
        yield from nodes(node.no, node, "no")


def count_leaves(tree):
    return sum(isinstance(node, Leaf) for _, _, node in nodes(tree))


def replace(root, parent, side, new):
    """Put `new` where (parent, side) points. Returns the (possibly new) root."""
    if parent is None:
        return new
    setattr(parent, side, new)
    return root

# SAVED BOT per permutation
_ids = itertools.count()


class EvolvedBot(Bot):
    def __init__(self, tree, name=None):
        self.tree = tree
        self.name = name or f"evo_{next(_ids)}"
        self.rng = random.Random(0)

    def new_hand(self, seed):
        """Called by the game at the start of each hand, so replays draw the same numbers."""
        self.rng.seed(seed)

    def act(self, obs):
        return self.tree.leaf_for(obs).act(obs, self.rng)


# run: uv genome.py
if __name__ == "__main__":
    from games import play_hand

    rng = random.Random(1)

    # half the proposal's tree, half random shapes
    bots = [EvolvedBot(seed_tree(rng)) for _ in range(4)] + \
           [EvolvedBot(random_tree(rng)) for _ in range(4)]
    for bot in bots:
        print(f"{bot.name}: depth {bot.tree.depth()}, {count_leaves(bot.tree)} leaves")

    # duplicate dealing: every deck played from all 8 seats
    totals = {bot.name: 0 for bot in bots}
    for deck in range(25):
        for rotation in range(8):
            seated = bots[rotation:] + bots[:rotation]
            payoffs = play_hand(seated, deck)
            for bot, chips in zip(seated, payoffs):
                totals[bot.name] += chips

    print()
    for name, chips in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"{name:8s} {chips:+6d}")
    print("sum:", sum(totals.values()))

    # the operators always produce legal trees
    for _ in range(100):
        a, b = rng.sample(bots, 2)
        child = mutate(crossover(a.tree, b.tree, rng), rng, structural_rate=0.5)
        assert child.depth() <= MAX_DEPTH
    print("100 crossover + mutation children, all within depth", MAX_DEPTH)
"""experiment.py: run the evolution in evolve.py and save slide-ready pictures of it.

Quick check:     uv run experiment.py --quick
Real run:        uv run experiment.py
Redraw a run:    uv run experiment.py --replot experiments/run_...
Hall of fame:    uv run experiment.py --hall
With vs without: uv run experiment.py --compare experiments/run_*

Everything goes in experiments/run_<date>_<time>/. Data is saved after every
generation, and Ctrl+C stops early but still draws the charts.

AI helped with formatting and syntax, but the illustrations and implenentations of 
key topics are ours
"""

import argparse
import copy
import csv
import itertools
import math
import pickle
import random
import textwrap
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")                  # draw to files, not to a window, AI help on how to implement this
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter

import evolve
from baseline_bots import Bot, CallBot, EquityBot, RaiseBot, RandomBot, TightAggressiveBot
from games import play_hand
from genome import FEATURES, EvolvedBot, Leaf, count_leaves, curve, random_tree, seed_tree

SPOTS_PER_STREET = 100                 # test situations= 100 each of preflop, flop, turn, river
WEAK = 0.25                            # the proposal's bluff line: win chance below 25%
STRONG = 0.50
BLUFF = 0.5                            # a bluff is a bet with under half an average hand
                                       # (25% with 2 players left, 12.5% with 4, 6.25% with 8)
                                       
CHAMPIONS = 6                          # how many champions enter the champion tournament

# fixed opponents from baseline_bots.py
BASELINES = {"Random": RandomBot, "Always call": CallBot, "Always raise": RaiseBot,
             "Tight-aggressive": TightAggressiveBot, "Equity": EquityBot}
OURS = "Our best 3"

BLUE, LIGHT_BLUE, ORANGE = "#257de0", "#84b9f3", "#f47230"
INK, GRAY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ACTION_FILL = {"folds": "#efefef", "calls": "#cce3fd", "raises": "#fde0d0"}



# Measuring bots
# ask every bot what it would do in the same fixed situations


class Recorder(Bot):
    """Plays like the bot inside it, but writes down every (situation, action)."""

    def __init__(self, bot, seen):
        self.bot = bot
        self.seen = seen
        self.name = bot.name

    def new_hand(self, seed):
        self.bot.new_hand(seed)

    def act(self, obs):
        action = self.bot.act(obs)
        self.seen.append((obs, action))
        return action


def collect_spots():
    """Real situations from games between fixed bots, the same number from each street."""
    seen = []
    table = [Recorder(bot, seen) for bot in (
        RandomBot(), CallBot(), TightAggressiveBot(), EquityBot(),
        RandomBot(), CallBot(), TightAggressiveBot(), EquityBot())]
    for deck in range(2_000_000, 2_000_060):       # decks that evolution never uses
        play_hand(table, deck)

    rng = random.Random(0)
    spots = []
    for street in range(4):
        on_street = [obs for obs, _ in seen if obs.street == street]
        spots += rng.sample(on_street, min(SPOTS_PER_STREET, len(on_street)))
    return spots


def action_chances(leaf, obs):
    """Chance that this leaf (folds, checks or calls, raises). Mirrors Leaf.act."""
    raises = curve(leaf.q, obs.rel_equity) if obs.can_raise else 0.0
    if obs.to_call == 0 or obs.to_call <= curve(leaf.c, obs.rel_equity) * obs.pot:
        return (0.0, 1 - raises, raises)
    return (1 - raises, 0.0, raises)


def diversity(behavior):
    """How differently two random bots play, on average over all pairs and spots.
    0 = every bot plays identically, 1 = no two bots ever do the same thing."""
    gaps = [np.abs(a - b).sum(axis=1).mean() / 2
            for a, b in itertools.combinations(behavior, 2)]
    return float(np.mean(gaps))


def average(values):
    return float(np.mean(values)) if values.size else math.nan


def bet_spread(tree, spots):
    """Average sigma of a bot's bets after the flop. Leaves that bet more count more,
    because sigma does nothing in a leaf that never bets."""
    total = weight = 0.0
    for obs in spots:
        if obs.street > 0 and obs.can_raise:
            leaf = tree.leaf_for(obs)
            q = curve(leaf.q, obs.rel_equity)
            total += q * leaf.sigma
            weight += q
    return total / weight if weight else math.nan


def measure(population, chips, spots):
    """All the numbers we keep for one generation."""
    # behavior[bot, spot] = (fold chance, call chance, raise chance)
    behavior = np.array([[action_chances(bot.tree.leaf_for(obs), obs) for obs in spots]
                         for bot in population])
    facing_bet = np.array([obs.to_call > 0 for obs in spots])
    can_bet = np.array([obs.street > 0 and obs.can_raise for obs in spots])
    win_chance = np.array([obs.equity for obs in spots])
    weak = can_bet & (win_chance < WEAK)
    strong = can_bet & (win_chance >= STRONG)

    best = max(population, key=lambda bot: chips[bot.name])
    return {
        "best_name": best.name,
        "best_tree": best.tree,
        "best_chips": chips[best.name],
        "median_chips": median(chips.values()),
        "diversity": diversity(behavior),
        "bet_weak": average(behavior[:, weak, 2]),
        "bet_strong": average(behavior[:, strong, 2]),
        "mean_leaves": mean(count_leaves(bot.tree) for bot in population),
        "mean_sigma": float(np.nanmean([bet_spread(bot.tree, spots) for bot in population])),
        # one dot per bot: how often it stays in against a bet, how often it raises
        "styles": [(average(1 - b[facing_bet, 0]), average(b[:, 2])) for b in behavior],
    }


# ---------------------------------------------------------------------------
# Running and saving (AI help here on folders and some syntax)
# ---------------------------------------------------------------------------

CSV_COLUMNS = ["generation", "best_name", "best_chips", "median_chips", "report_card",
               "diversity", "bet_weak", "bet_strong", "mean_leaves", "mean_sigma"]


def save_data(data, folder):
    with open(folder / "data.pkl", "wb") as f:
        pickle.dump(data, f)
    with open(folder / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data["history"])


def first_population(settings, rng):
    """Generation 0. The same seed always gives the same bots."""
    half = settings["population"] // 2
    population = [EvolvedBot(seed_tree(rng)) for _ in range(half)]
    return population + [EvolvedBot(random_tree(rng)) for _ in range(half)]


def run(settings, folder):
    """The same loop as evolve.py, with measuring and saving added."""
    evolve.SEATINGS = settings["seatings"]
    evolve.TEST_DECKS = settings["test_decks"]
    rng = random.Random(settings["seed"])
    population = first_population(settings, rng)

    data = {"settings": settings, "spots": collect_spots(), "history": []}
    hall = []                              # past champions, only used with --hall
    start = time.time()
    try:
        for generation in range(settings["generations"]):
            chips = evolve.play_generation(population, generation, rng, hall)
            if settings["hall"]:
                evolve.add_to_hall(hall, population, chips)
            row = measure(population, chips, data["spots"])
            row["generation"] = generation
            row["report_card"] = evolve.report_card(population, chips)
            data["history"].append(row)
            data["population"] = sorted(population, key=lambda b: chips[b.name], reverse=True)
            save_data(data, folder)

            done = generation + 1
            left = (time.time() - start) / done * (settings["generations"] - done) / 60
            print(f"generation {generation}: best {row['best_chips']:+d} chips, "
                  f"{row['report_card']:+.0f} mbb/hand vs fixed bots, "
                  f"diversity {row['diversity']:.0%}, about {left:.0f} min left", flush=True)

            if done < settings["generations"]:
                population = evolve.next_generation(population, chips, rng)
    except KeyboardInterrupt:
        print("\nstopped early, drawing what we have")
    return data



# Matches against the baseline bots

def play_match(table, labels, decks, rotations=8):
    """Play one table of 8 with duplicate dealing. labels[i] says which side table[i] is on.
    Returns {label: (mbb won per hand per bot, 95% margin of error)}."""
    results = {label: [] for label in labels}
    for deck in range(3_000_000, 3_000_000 + decks):     # decks nothing else uses
        won = dict.fromkeys(labels, 0)
        for rotation in range(rotations):
            order = [(i + rotation) % 8 for i in range(8)]
            payoffs = play_hand([table[i] for i in order], deck)
            for i, chips in zip(order, payoffs):
                won[labels[i]] += chips
        for label, chips in won.items():
            hands = rotations * labels.count(label)
            results[label].append(chips / hands / evolve.BIG_BLIND * 1000)
    # each deck is one independent result, so the margin comes from how much decks differ
    return {label: (mean(r), 1.96 * stdev(r) / math.sqrt(len(r)))
            for label, r in results.items()}


def play_baselines(data):
    """Leaderboard: our best 3 and the 5 baselines at one table.
    Matchups: the first and latest champion, each alone against 7 copies of one baseline."""
    history, decks = data["history"], data["settings"]["test_decks"]

    print("playing the baseline bots...", flush=True)
    table = data["population"][:3] + [bot() for bot in BASELINES.values()]
    leaderboard = play_match(table, [OURS] * 3 + list(BASELINES), decks)

    matchups = {}
    for row in [history[0], history[-1]]:
        g = row["generation"]
        if g in matchups:                                # only one generation finished
            continue
        matchups[g] = {}
        for name, bot in BASELINES.items():
            table = [EvolvedBot(row["best_tree"])] + [bot() for _ in range(7)]
            matchups[g][name] = play_match(table, ["champion"] + [name] * 7, decks)["champion"]
            print(f"  generation {g} champion vs 7 x {name}: {matchups[g][name][0]:+.0f} mbb/hand",
                  flush=True)
    return {"leaderboard": leaderboard, "matchups": matchups}


def save_baselines_csv(baselines, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test", "bot", "opponent", "mbb_per_hand", "margin_95"])
        for name, (score, margin) in baselines["leaderboard"].items():
            writer.writerow(["leaderboard", name, "mixed table", round(score), round(margin)])
        for g, scores in baselines["matchups"].items():
            for name, (score, margin) in scores.items():
                writer.writerow(["matchup", f"generation {g} champion", f"7 x {name}",
                                 round(score), round(margin)])



# Champion tournament 
# do later champions beat earlier ones?
# better than just plotting total chips over time

def pick_champions(history):
    """Up to CHAMPIONS different winners, evenly spaced, always including the latest.
    A bot that won several generations enters once, under the last one it won."""
    last_win = {row["best_name"]: row for row in history}
    rows = sorted(last_win.values(), key=lambda row: row["generation"])
    if len(rows) > CHAMPIONS:
        rows = [rows[round(i * (len(rows) - 1) / (CHAMPIONS - 1))] for i in range(CHAMPIONS)]
    return {row["generation"]: row["best_tree"] for row in rows}


def play_champions(data):
    """Every pair of champions: 4 copies of each, in alternating seats.
    Returns {(a, b): (mbb per hand a wins from b, 95% margin)}."""
    champions = pick_champions(data["history"])
    # with alternating seats only 2 rotations are different, so play 4x the decks instead
    decks = 4 * data["settings"]["test_decks"]
    print("playing the champions against each other...", flush=True)
    results = {}
    for a, b in itertools.combinations(champions, 2):
        table = [EvolvedBot(champions[g]) for g in (a, b) * 4]
        score, margin = play_match(table, [a, b] * 4, decks, rotations=2)[a]
        results[a, b] = (score, margin)
        results[b, a] = (-score, margin)                 # zero-sum
        print(f"  generation {b} vs generation {a}: {-score:+.0f} mbb/hand", flush=True)
    return {"generations": list(champions), "results": results}



# Bluff profit (RQ2)
# do bets with weak hands win chips?


def find_bluffs(log, payoffs, hand):
    """Each player's first bluff in one finished hand.
    A bluff is a bet or raise after the flop with a hand under BLUFF times average."""
    bluffs, done = [], set()
    for i, (obs, action) in enumerate(log):
        if (obs.street == 0 or obs.rel_equity >= BLUFF or action[0] != "raise"
                or obs.seat in done):
            continue
        done.add(obs.seat)
        later = [act[0] for _, act in log[i + 1:]]
        bluffs.append({
            "hand": hand,
            "street": obs.street,
            # it worked right away if every opponent still in the hand folded
            "folded": float(later == ["fold"] * (obs.n_active - 1)),
            # stack at the end minus stack before the bet. Giving up would score 0
            "profit": (200 + payoffs[obs.seat] - obs.stack) / evolve.BIG_BLIND,
        })
    return bluffs


def average_with_margin(bluffs, key):
    """Average and 95% margin. Bluffs from the same hand are not independent, so they
    are added up per hand first."""
    if len(bluffs) < 2:
        return math.nan, math.nan
    middle = mean(b[key] for b in bluffs)
    per_hand = {}
    for b in bluffs:
        per_hand[b["hand"]] = per_hand.get(b["hand"], 0) + b[key] - middle
    return middle, 1.96 * math.sqrt(sum(x * x for x in per_hand.values())) / len(bluffs)


def bluff_summary(population, hands):
    """Let a population play itself, and summarize its bluffs by street."""
    rng, log, bluffs, hand = random.Random(0), [], [], 0
    players = [Recorder(EvolvedBot(bot.tree), log) for bot in population]
    while hand < hands:
        rng.shuffle(players)                             # new tables each round
        for start in range(0, len(players), 8):
            log.clear()
            payoffs = play_hand(players[start:start + 8], 4_000_000 + hand)
            bluffs += find_bluffs(log, payoffs, hand)
            hand += 1

    groups = {name: [b for b in bluffs if b["street"] == street]
              for street, name in enumerate(["Flop", "Turn", "River"], start=1)}
    groups["All"] = bluffs
    return {name: {"count": len(group),
                   "folded": average_with_margin(group, "folded"),
                   "profit": average_with_margin(group, "profit")}
            for name, group in groups.items()}


def play_bluffs(data):
    """Bluffs in generation 0 (rebuilt from the seed) and in the last generation."""
    print("measuring bluffs...", flush=True)
    settings, hands = data["settings"], 40 * data["settings"]["test_decks"]
    first = first_population(settings, random.Random(settings["seed"]))
    summaries = {0: bluff_summary(first, hands)}
    last = data["history"][-1]["generation"]
    if last > 0:
        summaries[last] = bluff_summary(data["population"], hands)
    return summaries


def save_research_csv(champions, bluffs, folder):
    with open(folder / "champions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["champion", "opponent", "mbb_per_hand", "margin_95"])
        for (a, b), (score, margin) in champions["results"].items():
            writer.writerow([a, b, round(score), round(margin)])
    with open(folder / "bluffs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "street", "bluffs", "everyone_folded", "folded_margin_95",
                         "profit_big_blinds", "profit_margin_95"])
        for g, streets in bluffs.items():
            for street, row in streets.items():
                writer.writerow([g, street, row["count"], *row["folded"], *row["profit"]])



# Betting curves =what shape are q(e) and mu(e)?

def betting_curve(trees, spots, win_chances):
    """Take real situations, change only the hand strength, and see how the bots bet.
    Returns (chance of betting, typical bet size in pots) at every win chance."""
    chances, sizes = [], []
    for e in win_chances:
        q_total = size_total = 0.0
        for obs in spots:
            obs = copy.copy(obs)
            obs.equity = e
            obs.rel_equity = e * obs.n_active
            for tree in trees:
                leaf = tree.leaf_for(obs)
                q = curve(leaf.q, obs.rel_equity)
                q_total += q
                size_total += q * curve(leaf.mu, obs.rel_equity)
        chances.append(q_total / (len(spots) * len(trees)))
        sizes.append(size_total / q_total if q_total else math.nan)   # size when it does bet
    return chances, sizes


# ---------------------------------------------------------------------------
# Line charts and style map (AI help here on implementation, our idea)
# ---------------------------------------------------------------------------

def style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=GRAY, length=0)


def save_figure(fig, path):
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def line_chart(path, history, lines, title, ylabel, percent=False, zero_line=None):
    """lines: list of (key in history, label, color). One 16:9 chart."""
    fig, ax = plt.subplots(figsize=(13.33, 7.5), layout="constrained")
    generations = [row["generation"] for row in history]
    for key, label, color in lines:
        ax.plot(generations, [row[key] for row in history], color=color, label=label,
                linewidth=3, marker="o", markersize=8)
    style_axes(ax)
    if zero_line:
        ax.axhline(0, color=GRAY, linewidth=1.5, linestyle="--")
        ax.annotate(zero_line, (0, 0), xycoords=("axes fraction", "data"),
                    xytext=(4, 5), textcoords="offset points", color=GRAY, fontsize=13)
    if percent:
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(title, loc="left", fontsize=24, color=INK, pad=44 if len(lines) > 1 else 18)
    ax.set_xlabel("Generation", color=GRAY)
    ax.set_ylabel(ylabel, color=GRAY)
    if len(lines) > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=len(lines),
                  frameon=False, labelcolor=INK)
    save_figure(fig, path)


def style_map(path, history):
    """One dot per bot, in the first, middle and last generation."""
    picks = sorted({0, len(history) // 2, len(history) - 1})
    fig, axes = plt.subplots(1, len(picks), figsize=(13.33, 6), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    for ax, i in zip(axes[0], picks):
        x, y = zip(*history[i]["styles"])
        ax.scatter(x, y, s=90, color=BLUE, alpha=0.6, edgecolor="white", linewidth=1)
        style_axes(ax)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(f"Generation {history[i]['generation']}", fontsize=17, color=INK)
    axes[0][0].set_ylabel("Raises (share of test spots)", color=GRAY)
    fig.supxlabel("Stays in when facing a bet", color=GRAY, fontsize=15)
    fig.suptitle("Playing styles in the population (one dot = one bot)", fontsize=24, color=INK)
    save_figure(fig, path)


def leaderboard_chart(path, leaderboard):
    """One bar per bot at the mixed table, winner on top, ours in blue."""
    ranked = sorted(leaderboard.items(), key=lambda kv: kv[1][0])
    names = [name for name, _ in ranked]
    scores = [score for _, (score, _) in ranked]
    margins = [margin for _, (_, margin) in ranked]

    fig, ax = plt.subplots(figsize=(13.33, 7.5), layout="constrained")
    ax.barh(names, scores, height=0.6, color=[BLUE if n == OURS else AXIS for n in names],
            xerr=margins, error_kw={"ecolor": GRAY, "elinewidth": 1.5, "capsize": 4})
    for y, (score, margin) in enumerate(zip(scores, margins)):
        side = 1 if score >= 0 else -1
        ax.annotate(f"{score:+,.0f}", (score + side * margin, y), xytext=(8 * side, 0),
                    textcoords="offset points", va="center",
                    ha="left" if side > 0 else "right", color=INK)
    style_axes(ax)
    ax.grid(visible=False, axis="y")
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.axvline(0, color=GRAY, linewidth=1.5)
    ax.margins(x=0.15)
    ax.set_title("Everyone at one table: our best 3 and the baseline bots",
                 loc="left", fontsize=24, color=INK, pad=18)
    ax.set_xlabel("Milli-big-blinds won per hand, per bot (lines show 95% confidence)", color=GRAY)
    save_figure(fig, path)


def matchup_chart(path, matchups):
    """First and latest champion, each alone against 7 copies of every baseline."""
    fig, ax = plt.subplots(figsize=(13.33, 7.5), layout="constrained")
    generations = sorted(matchups)
    width = 0.8 / len(generations)
    for i, g in enumerate(generations):
        x = np.arange(len(BASELINES)) + (i - (len(generations) - 1) / 2) * width
        scores = [matchups[g][name][0] for name in BASELINES]
        margins = [matchups[g][name][1] for name in BASELINES]
        ax.bar(x, scores, width=width * 0.94, label=f"Generation {g} champion",
               color=BLUE if g == generations[-1] else LIGHT_BLUE,
               yerr=margins, error_kw={"ecolor": GRAY, "elinewidth": 1.5, "capsize": 4})
        for xi, score, margin in zip(x, scores, margins):
            side = 1 if score >= 0 else -1
            ax.annotate(f"{score:+,.0f}", (xi, score + side * margin), xytext=(0, 6 * side),
                        textcoords="offset points", ha="center",
                        va="bottom" if side > 0 else "top", fontsize=13, color=INK)
    style_axes(ax)
    ax.axhline(0, color=GRAY, linewidth=1.5)
    ax.margins(y=0.12)
    ax.set_xticks(range(len(BASELINES)), [f"vs 7 x\n{name}" for name in BASELINES])
    ax.set_title("Our champion against each baseline bot",
                 loc="left", fontsize=24, color=INK, pad=44)
    ax.set_ylabel("Milli-big-blinds won per hand (95% confidence)", color=GRAY)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, labelcolor=INK)
    save_figure(fig, path)


def champion_chart(path, champions):
    """Grid of champion against champion. Blue = the row's champion wins."""
    generations, results = champions["generations"], champions["results"]
    if len(generations) < 2:
        print("only one champion so far, skipping the champion chart")
        return
    grid = np.array([[results.get((a, b), (0, 0))[0] for b in generations]
                     for a in generations], dtype=float)
    limit = np.abs(grid).max() or 1
    colors = LinearSegmentedColormap.from_list("wins", ["#f9b48f", "#f5f5f5", LIGHT_BLUE])

    fig, ax = plt.subplots(figsize=(13.33, 7.5), layout="constrained")
    ax.imshow(grid, cmap=colors, vmin=-limit, vmax=limit, aspect="auto")
    for y, a in enumerate(generations):
        for x, b in enumerate(generations):
            if a == b:
                continue
            score, margin = results[a, b]
            clear = abs(score) > margin                  # bigger than luck can explain
            ax.text(x, y, f"{score:+,.0f}\n± {margin:,.0f}", ha="center", va="center",
                    fontsize=13, color=INK if clear else GRAY,
                    fontweight="bold" if clear else "normal")
    labels = [f"Gen {g}" for g in generations]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=GRAY, length=0)
    ax.set_xlabel("Opponent", color=GRAY)
    ax.set_ylabel("Champion", color=GRAY)
    ax.set_title("Do later champions beat earlier ones?", loc="left", fontsize=24,
                 color=INK, pad=18)
    fig.supxlabel("Milli-big-blinds the row wins per hand. Blue = row wins, orange = row loses. "
                  "Bold = clear at 95% confidence.", fontsize=12, color=GRAY)
    save_figure(fig, path)


def bluff_chart(path, bluffs):
    """Left: how often a bluff makes everyone fold. Right: what it wins."""
    generations = sorted(bluffs)
    streets = list(bluffs[generations[0]])
    width = 0.8 / len(generations)
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7), layout="constrained")
    panels = [("folded", "Everyone folds right away", "{:.0%}"),
              ("profit", "Average result, in big blinds (0 = giving up)", "{:+.1f}")]
    for ax, (key, title, number) in zip(axes, panels):
        for i, g in enumerate(generations):
            for x, street in enumerate(streets):
                score, margin = bluffs[g][street][key]
                if math.isnan(score):                    # too few bluffs to say
                    continue
                at = x + (i - (len(generations) - 1) / 2) * width
                ax.bar(at, score, width=width * 0.94,
                       color=BLUE if g == generations[-1] else LIGHT_BLUE,
                       yerr=margin, error_kw={"ecolor": GRAY, "elinewidth": 1.5, "capsize": 4})
                side = 1 if score >= 0 else -1
                ax.annotate(number.format(score), (at, score + side * margin),
                            xytext=(0, 5 * side), textcoords="offset points", ha="center",
                            va="bottom" if side > 0 else "top", fontsize=12, color=INK)
        style_axes(ax)
        ax.axhline(0, color=GRAY, linewidth=1.5)
        ax.margins(y=0.12)
        ax.set_xticks(range(len(streets)), streets)
        ax.set_title(title, loc="left", fontsize=17, color=INK)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE if g == generations[-1] else LIGHT_BLUE)
               for g in generations]
    names = [f"Generation {g} ({bluffs[g]['All']['count']:,} bluffs)" for g in generations]
    fig.legend(handles, names, loc="outside lower center", ncols=2, frameon=False, labelcolor=INK)
    fig.suptitle("Do bluffs pay? (bluff = bet with under half an average hand)",
                 fontsize=24, color=INK)
    save_figure(fig, path)


def betting_curve_chart(path, data):
    """q(e) and mu(e) for the first champion, the latest champion and the whole population."""
    first, last = data["history"][0], data["history"][-1]
    lines = [(f"Generation {last['generation']} average bot",
              [bot.tree for bot in data["population"]], ORANGE),
             (f"Generation {last['generation']} champion", [last["best_tree"]], BLUE)]
    if first is not last:
        lines.insert(0, (f"Generation {first['generation']} champion",
                         [first["best_tree"]], LIGHT_BLUE))

    win_chances = np.linspace(0, 1, 51)
    fig, axes = plt.subplots(2, 2, figsize=(13.33, 8.5), sharex=True, sharey="col",
                             layout="constrained")
    for row, (name, streets) in zip(axes, [("Flop and turn", (1, 2)), ("River", (3,))]):
        spots = [obs for obs in data["spots"] if obs.street in streets and obs.can_raise]
        for label, trees, color in lines:
            chances, sizes = betting_curve(trees, spots, win_chances)
            row[0].plot(win_chances, chances, color=color, linewidth=3, label=label)
            row[1].plot(win_chances, sizes, color=color, linewidth=3)
        row[0].set_title(f"{name}: chance of betting", loc="left", fontsize=17, color=INK)
        row[1].set_title(f"{name}: typical bet, in pots", loc="left", fontsize=17, color=INK)
        for ax in row:
            style_axes(ax)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        row[0].set_ylim(0, 1)
        row[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax in axes[1]:
        ax.set_xlabel("Win chance", color=GRAY)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False, labelcolor=INK)
    fig.suptitle("How betting depends on hand strength", fontsize=24, color=INK)
    save_figure(fig, path)


# ---------------------------------------------------------------------------
# Tree pictures (AI help here on implementation, our idea)
# ---------------------------------------------------------------------------

def question(split):
    """A split written as a plain question."""
    t = split.threshold
    if split.feature == "street":
        return {0: "Flop or later?", 1: "Turn or later?"}.get(math.floor(t), "River?")
    if split.feature == "n_active":
        return f"{math.floor(t) + 1}+ players left?"
    wording = {
        "position":     f"Position above {t:.1f} of 8?",
        "win_chance":   f"Win chance above {t:.0%}?",
        "rel_equity":   f"Hand above {t:.1f}x average?",
        "edge":         f"Win chance minus pot odds above {t:+.0%}?",
        "facing_raise": "Facing a bet or raise?",
        "bet_faced":    f"Bet to call above {t:.1f} pot?",
        "spr":          f"Stack above {t:.1f} pots?",
    }
    return wording.get(split.feature, f"{split.feature} above {t:.2f}?")


def live_view(node, spots):
    """The tree as nested dicts, skipping splits where every test spot goes the same way."""
    if isinstance(node, Leaf):
        return {"leaf": node, "spots": spots}
    read = FEATURES[node.feature][0]
    yes = [obs for obs in spots if read(obs) > node.threshold]
    no = [obs for obs in spots if read(obs) <= node.threshold]
    if not yes:
        return live_view(node.no, no)
    if not no:
        return live_view(node.yes, yes)
    return {"split": node, "yes": live_view(node.yes, yes), "no": live_view(node.no, no)}


def place(view, next_x, level=0):
    """Leaves go left to right; every split sits above the middle of its two branches."""
    view["y"] = -level
    if "leaf" in view:
        view["x"] = next(next_x)
    else:
        place(view["yes"], next_x, level + 1)
        place(view["no"], next_x, level + 1)
        view["x"] = (view["yes"]["x"] + view["no"]["x"]) / 2


def deepest(view):
    """Lowest y used by the drawing."""
    if "leaf" in view:
        return view["y"]
    return min(deepest(view["yes"]), deepest(view["no"]))


def leaf_text(view, total):
    """What the bot actually does in the spots that reach this leaf."""
    leaf, spots = view["leaf"], view["spots"]
    folds, calls, raises = np.mean([action_chances(leaf, obs) for obs in spots], axis=0)
    size = np.mean([curve(leaf.mu, obs.rel_equity) for obs in spots])
    chances = {"folds": folds, "calls": calls, "raises": raises}
    main = max(chances, key=chances.get)
    text = (f"Mostly {main}\nraise {raises:.0%}\ncall {calls:.0%}\nfold {folds:.0%}\n"
            f"bet {size:.1f}x pot\n({len(spots) / total:.0%} of spots)")
    return text, ACTION_FILL[main]


def draw_node(ax, view, total, size):
    if "leaf" in view:
        text, fill = leaf_text(view, total)
    else:
        text, fill = textwrap.fill(question(view["split"]), 16), "white"
        for side in ("yes", "no"):
            child = view[side]
            ax.plot([view["x"], child["x"]], [view["y"], child["y"]],
                    color=AXIS, linewidth=2, zorder=1)
            ax.text((view["x"] + child["x"]) / 2, (view["y"] + child["y"]) / 2, side,
                    ha="center", va="center", fontsize=size, color=GRAY, zorder=2,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
            draw_node(ax, child, total, size)
    ax.text(view["x"], view["y"], text, ha="center", va="center", fontsize=size,
            color=INK, zorder=3,
            bbox={"facecolor": fill, "edgecolor": AXIS, "boxstyle": "round,pad=0.5"})


def tree_chart(path, tree, spots, title):
    view = live_view(tree, spots)
    next_x = itertools.count()
    place(view, next_x)
    leaves = next(next_x)                          # the counter has handed out one x per leaf
    size = 13 if leaves <= 6 else 10 if leaves <= 10 else 7.5 if leaves <= 13 else 6.5

    fig, ax = plt.subplots(figsize=(13.33, 7.5), layout="constrained")
    draw_node(ax, view, len(spots), size)
    ax.set_xlim(-0.6, leaves - 0.4)
    ax.set_ylim(deepest(view) - 0.6, 0.4)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=22, color=INK)
    fig.supxlabel(f"Percentages are over {len(spots)} test spots. "
                  "Branches no test spot reaches are hidden. \"call\" includes free checks.",
                  fontsize=11, color=GRAY)
    save_figure(fig, path)


# ---------------------------------------------------------------------------
# All pictures for one run (AI help)
# ---------------------------------------------------------------------------

def draw_everything(data, folder):
    history, spots = data["history"], data["spots"]
    if not history:
        print("no finished generations, nothing to draw")
        return
    plt.rcParams.update({"font.size": 15, "font.family": "sans-serif"})

    line_chart(folder / "1_chips.png", history,
               [("best_chips", "Best bot", BLUE), ("median_chips", "Median bot", ORANGE)],
               "Chips won in each generation", "Net chips")
    line_chart(folder / "2_vs_fixed_bots.png", history,
               [("report_card", "Best 3 bots", BLUE)],
               "Our best 3 bots against the 5 fixed bots", "Milli-big-blinds won per hand",
               zero_line="break even")
    line_chart(folder / "3_diversity.png", history,
               [("diversity", "Diversity", BLUE)],
               "How differently do two random bots play?", "Average difference in play",
               percent=True)
    line_chart(folder / "4_bluffing.png", history,
               [("bet_weak", f"Weak hand (win chance under {WEAK:.0%})", ORANGE),
                ("bet_strong", f"Strong hand ({STRONG:.0%} or more)", BLUE)],
               "How often bots bet or raise after the flop", "Chance of betting or raising",
               percent=True)
    style_map(folder / "5_styles.png", history)

    trees = folder / "trees"
    trees.mkdir(exist_ok=True)
    for row in history:
        g = row["generation"]
        tree_chart(trees / f"gen_{g:02d}.png", row["best_tree"], spots,
                   f"Winning tree, generation {g} ({row['best_name']}, {row['best_chips']:+d} chips)")

    # last, because it plays more hands; saved so that --replot only does it once
    if "baselines" not in data:
        data["baselines"] = play_baselines(data)
        save_data(data, folder)
    save_baselines_csv(data["baselines"], folder / "baselines.csv")
    leaderboard_chart(folder / "6_leaderboard.png", data["baselines"]["leaderboard"])
    matchup_chart(folder / "7_vs_each_baseline.png", data["baselines"]["matchups"])

    # charts for the proposal's research questions
    if "champions" not in data:
        data["champions"] = play_champions(data)
        save_data(data, folder)
    if "bluffs" not in data:
        data["bluffs"] = play_bluffs(data)
        save_data(data, folder)
    save_research_csv(data["champions"], data["bluffs"], folder)
    champion_chart(folder / "8_champion_tournament.png", data["champions"])
    bluff_chart(folder / "9_bluff_profit.png", data["bluffs"])
    betting_curve_chart(folder / "10_betting_curves.png", data)

    rows = [{**row,
             "best_sigma": bet_spread(row["best_tree"], spots),
             "stays_in": mean(x for x, _ in row["styles"]),
             "raises": mean(y for _, y in row["styles"])} for row in history]
    lines = [("best_sigma", "Best bot", BLUE)]
    if all("mean_sigma" in row for row in rows):         # older runs did not save this
        lines.append(("mean_sigma", "Average bot", ORANGE))
    line_chart(folder / "11_bet_size_spread.png", rows, lines,
               "How random are bet sizes? (0 = always the same size)", "Spread (sigma)")
    line_chart(folder / "12_style_over_time.png", rows,
               [("stays_in", "Stays in when facing a bet", BLUE), ("raises", "Raises", ORANGE)],
               "The population's average style", "Share of test spots", percent=True)
    print(f"saved everything in {folder}")


# ---------------------------------------------------------------------------
# Hall of fame experiment (RQ4): runs with it against runs without it
# ---------------------------------------------------------------------------

GROUPS = {False: ("Without hall of fame", ORANGE), True: ("With hall of fame", BLUE)}


def load_groups(folders):
    """Finished full-size runs as {with hall?: {seed: data}}. Says what it skips."""
    runs = []
    for folder in folders:
        if not (folder / "data.pkl").exists():
            continue
        with open(folder / "data.pkl", "rb") as f:
            runs.append((folder, pickle.load(f)))

    def size(data):
        s = data["settings"]
        return s["population"], s["generations"], s["seatings"], s["test_decks"]

    biggest = max((size(data) for _, data in runs), default=None)
    groups = {False: {}, True: {}}
    for folder, data in runs:
        s = data["settings"]
        if size(data) != biggest:
            print(f"skipping {folder.name}: smaller run")
        elif len(data["history"]) < s["generations"]:
            print(f"skipping {folder.name}: not finished")
        elif "champions" not in data:
            print(f"skipping {folder.name}: run --replot on it first")
        else:
            groups[s.get("hall", False)][s["seed"]] = data
            print(f"using {folder.name}: seed {s['seed']}, {GROUPS[s.get('hall', False)][0].lower()}")
    return groups


def against_earlier(data):
    """How the latest champion does against the earlier ones, on average.
    Below 0 suggests forgetting. The average margin is a safe (slightly wide) margin."""
    *earlier, latest = data["champions"]["generations"]
    if not earlier:
        return math.nan, math.nan
    results = [data["champions"]["results"][latest, g] for g in earlier]
    return mean(score for score, _ in results), mean(margin for _, margin in results)


def head_to_head(with_hall, without):
    """Best 4 final bots of each run at one table. Returns what the hall of fame side wins."""
    pairs = zip(with_hall["population"][:4], without["population"][:4])
    table = [EvolvedBot(bot.tree) for pair in pairs for bot in pair]
    return play_match(table, ["with", "without"] * 4,
                      8 * with_hall["settings"]["test_decks"], rotations=2)["with"]


def compare_lines(path, groups):
    """Strength and diversity over time. Thin line = one seed, thick line = average."""
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7), layout="constrained")
    panels = [("report_card", "Best 3 bots vs the fixed bots, mbb/hand"),
              ("diversity", "Diversity (average difference in play)")]
    for ax, (key, title) in zip(axes, panels):
        for hall, runs in groups.items():
            label, color = GROUPS[hall]
            curves = np.array([[row[key] for row in data["history"]] for data in runs.values()])
            for values in curves:
                ax.plot(values, color=color, linewidth=1.2, alpha=0.45)
            ax.plot(curves.mean(axis=0), color=color, linewidth=3.5,
                    label=f"{label} (average of {len(curves)})")
        style_axes(ax)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(title, loc="left", fontsize=17, color=INK)
        ax.set_xlabel("Generation", color=GRAY)
    axes[0].axhline(0, color=GRAY, linewidth=1.5, linestyle="--")
    axes[1].set_ylim(bottom=0)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
               frameon=False, labelcolor=INK)
    fig.suptitle("Does a hall of fame change evolution? (thin line = one seed)",
                 fontsize=24, color=INK)
    save_figure(fig, path)


def compare_bars(path, seeds, duels, memory):
    """Left: the two versions play each other. Right: latest champion vs earlier champions."""
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7), layout="constrained")

    def bar(ax, x, result, width, color):
        score, margin = result
        if math.isnan(score):
            return
        side = 1 if score >= 0 else -1
        ax.bar(x, score, width=width, color=color, yerr=margin,
               error_kw={"ecolor": GRAY, "elinewidth": 1.5, "capsize": 4})
        ax.annotate(f"{score:+,.0f}", (x, score + side * margin), xytext=(0, 5 * side),
                    textcoords="offset points", ha="center",
                    va="bottom" if side > 0 else "top", fontsize=12, color=INK)

    for x, seed in enumerate(seeds):
        bar(axes[0], x, duels[seed], 0.5, BLUE)
        for hall, shift in ((False, -0.2), (True, 0.2)):
            bar(axes[1], x + shift, memory[hall][seed], 0.37, GROUPS[hall][1])
    titles = ["Hall of fame bots vs the others\n(above 0 = hall of fame side wins)",
              "Latest champion vs earlier champions\n(below 0 = forgot how to beat them)"]
    for ax, title in zip(axes, titles):
        style_axes(ax)
        ax.axhline(0, color=GRAY, linewidth=1.5)
        ax.margins(y=0.12)
        ax.set_xticks(range(len(seeds)), [f"Seed {seed}" for seed in seeds])
        ax.set_title(title, loc="left", fontsize=17, color=INK)
    axes[0].set_ylabel("Milli-big-blinds won per hand (95% confidence)", color=GRAY)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in GROUPS.values()]
    fig.legend(handles, [label for label, _ in GROUPS.values()], loc="outside lower center",
               ncols=2, frameon=False, labelcolor=INK)
    fig.suptitle("Does a hall of fame make better bots?", fontsize=24, color=INK)
    save_figure(fig, path)


def compare(folders):
    groups = load_groups(folders)
    seeds = sorted(set(groups[False]) & set(groups[True]))
    if not seeds:
        print("need at least one seed that was run both with and without --hall")
        return
    # only use seeds that have both versions, so the comparison is fair
    groups = {hall: {seed: runs[seed] for seed in seeds} for hall, runs in groups.items()}
    plt.rcParams.update({"font.size": 15, "font.family": "sans-serif"})

    print("playing the two versions against each other...", flush=True)
    duels = {seed: head_to_head(groups[True][seed], groups[False][seed]) for seed in seeds}
    memory = {hall: {seed: against_earlier(data) for seed, data in runs.items()}
              for hall, runs in groups.items()}

    folder = Path("experiments") / "hall_of_fame_comparison"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "test", "mbb_per_hand", "margin_95"])
        for seed in seeds:
            writer.writerow([seed, "hall of fame bots vs the others", *duels[seed]])
            for hall, (label, _) in GROUPS.items():
                writer.writerow([seed, f"latest vs earlier champions, {label.lower()}",
                                 *memory[hall][seed]])
    compare_lines(folder / "1_over_time.png", groups)
    compare_bars(folder / "2_head_to_head.png", seeds, duels, memory)
    print(f"saved everything in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the evolution and save charts for slides.")
    parser.add_argument("--quick", action="store_true", help="tiny run, to check that it works")
    parser.add_argument("--replot", type=Path, metavar="FOLDER", help="redraw an earlier run")
    parser.add_argument("--hall", action="store_true", help="evolve with a hall of fame")
    parser.add_argument("--compare", type=Path, nargs="+", metavar="FOLDER",
                        help="compare runs with and without --hall")
    parser.add_argument("--population", type=int, default=evolve.POPULATION_SIZE)
    parser.add_argument("--generations", type=int, default=evolve.GENERATIONS)
    parser.add_argument("--seatings", type=int, default=evolve.SEATINGS)
    parser.add_argument("--seed", type=int, default=evolve.SEED)
    args = parser.parse_args()

    if args.compare:
        compare(args.compare)
    elif args.replot:
        with open(args.replot / "data.pkl", "rb") as f:
            draw_everything(pickle.load(f), args.replot)
    else:
        settings = {"population": args.population, "generations": args.generations,
                    "seatings": args.seatings, "seed": args.seed, "hall": args.hall,
                    "test_decks": evolve.TEST_DECKS}
        if args.quick:
            settings.update(population=16, generations=4, seatings=1, test_decks=10)
        if settings["population"] < 8 or settings["population"] % 8:
            parser.error("--population must be a multiple of 8")
        if settings["generations"] < 1 or settings["seatings"] < 1:
            parser.error("--generations and --seatings must be at least 1")

        name = datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S") + f"_seed{args.seed}"
        folder = Path("experiments") / (name + ("_hall" if args.hall else ""))
        folder.mkdir(parents=True)
        draw_everything(run(settings, folder), folder)

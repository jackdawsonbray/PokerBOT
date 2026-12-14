"""experiment.py: run the evolution in evolve.py and save slide-ready pictures of it.

Quick check:     uv run experiment.py --quick
Real run:        uv run experiment.py
Redraw a run:    uv run experiment.py --replot experiments/run_...

Everything goes in experiments/run_<date>_<time>/. Data is saved after every
generation, and Ctrl+C stops early but still draws the charts.

AI helped with formatting and syntax, but the illustrations and implenentations of 
key topics are ours
"""

import argparse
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
from matplotlib.ticker import MaxNLocator, PercentFormatter

import evolve
from baseline_bots import Bot, CallBot, EquityBot, RaiseBot, RandomBot, TightAggressiveBot
from games import play_hand
from genome import FEATURES, EvolvedBot, Leaf, count_leaves, curve, random_tree, seed_tree

SPOTS_PER_STREET = 100                 # test situations= 100 each of preflop, flop, turn, river
WEAK = 0.25                            # the proposal's bluff line: win chance below 25%
STRONG = 0.50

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
    """Plays like the bot inside it, but writes down every situation it sees."""

    def __init__(self, bot, seen):
        self.bot = bot
        self.seen = seen
        self.name = bot.name

    def new_hand(self, seed):
        self.bot.new_hand(seed)

    def act(self, obs):
        self.seen.append(obs)
        return self.bot.act(obs)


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
        on_street = [obs for obs in seen if obs.street == street]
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
        # one dot per bot: how often it stays in against a bet, how often it raises
        "styles": [(average(1 - b[facing_bet, 0]), average(b[:, 2])) for b in behavior],
    }


# ---------------------------------------------------------------------------
# Running and saving (AI help here on folders and some syntax)
# ---------------------------------------------------------------------------

CSV_COLUMNS = ["generation", "best_name", "best_chips", "median_chips", "report_card",
               "diversity", "bet_weak", "bet_strong", "mean_leaves"]


def save_data(data, folder):
    with open(folder / "data.pkl", "wb") as f:
        pickle.dump(data, f)
    with open(folder / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data["history"])


def run(settings, folder):
    """The same loop as evolve.py, with measuring and saving added."""
    evolve.SEATINGS = settings["seatings"]
    evolve.TEST_DECKS = settings["test_decks"]
    rng = random.Random(settings["seed"])

    half = settings["population"] // 2
    population = [EvolvedBot(seed_tree(rng)) for _ in range(half)]
    population += [EvolvedBot(random_tree(rng)) for _ in range(half)]

    data = {"settings": settings, "spots": collect_spots(), "history": []}
    start = time.time()
    try:
        for generation in range(settings["generations"]):
            chips = evolve.play_generation(population, generation, rng)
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

def play_match(table, labels, decks):
    """Play one table of 8 with duplicate dealing. labels[i] says which side table[i] is on.
    Returns {label: (mbb won per hand per bot, 95% margin of error)}."""
    results = {label: [] for label in labels}
    for deck in range(3_000_000, 3_000_000 + decks):     # decks nothing else uses
        won = dict.fromkeys(labels, 0)
        for rotation in range(8):
            order = [(i + rotation) % 8 for i in range(8)]
            payoffs = play_hand([table[i] for i in order], deck)
            for i, chips in zip(order, payoffs):
                won[labels[i]] += chips
        for label, chips in won.items():
            hands = 8 * labels.count(label)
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
    print(f"saved everything in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the evolution and save charts for slides.")
    parser.add_argument("--quick", action="store_true", help="tiny run, to check that it works")
    parser.add_argument("--replot", type=Path, metavar="FOLDER", help="redraw an earlier run")
    parser.add_argument("--population", type=int, default=evolve.POPULATION_SIZE)
    parser.add_argument("--generations", type=int, default=evolve.GENERATIONS)
    parser.add_argument("--seatings", type=int, default=evolve.SEATINGS)
    parser.add_argument("--seed", type=int, default=evolve.SEED)
    args = parser.parse_args()

    if args.replot:
        with open(args.replot / "data.pkl", "rb") as f:
            draw_everything(pickle.load(f), args.replot)
    else:
        settings = {"population": args.population, "generations": args.generations,
                    "seatings": args.seatings, "seed": args.seed,
                    "test_decks": evolve.TEST_DECKS}
        if args.quick:
            settings.update(population=16, generations=4, seatings=1, test_decks=10)
        if settings["population"] < 8 or settings["population"] % 8:
            parser.error("--population must be a multiple of 8")
        if settings["generations"] < 1 or settings["seatings"] < 1:
            parser.error("--generations and --seatings must be at least 1")

        folder = Path("experiments") / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
        folder.mkdir(parents=True)
        draw_everything(run(settings, folder), folder)

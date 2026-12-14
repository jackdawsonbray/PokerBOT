"""evolve.py: breed poker bots by having them play each other.

Run it with:   uv run python evolve.py
"""

import pickle
import random

from games import play_hand
from genome import EvolvedBot, seed_tree, random_tree, crossover, mutate
from baseline_bots import RandomBot, CallBot, RaiseBot, TightAggressiveBot, EquityBot

POPULATION_SIZE = 80    # must be a multiple of 8
GENERATIONS = 25
SEATINGS = 5            # how many times the tables are reshuffled each generation
DECKS = 25              # each deck is played 8 times, once from every seat
KEEP_BEST = 4           # the best bots survive unchanged
TOP_FRACTION = 0.25     # the top group is the best 25% of bots
TOP_SHARE = 0.7         # 70% of parents come from the top group, 30% from everyone else
SEED = 1
TEST_EVERY = 5          # give the report card every 5 generations
TEST_DECKS = 100        # 100 decks x 8 seats = 800 test hands
BIG_BLIND = 2


def play_generation(population, generation, rng):
    """Seat the bots at tables of 8, play, and return each bot's total chips."""
    chips = {bot.name: 0 for bot in population}
    # new decks every generation: gen 0 plays decks 0-24, gen 1 plays 25-49, ...
    decks = range(generation * DECKS, (generation + 1) * DECKS)

    for seating in range(SEATINGS):
        rng.shuffle(population)                       # new tables each time
        for start in range(0, len(population), 8):
            table = population[start:start + 8]
            for deck in decks:
                for rotation in range(8):             # same cards, everyone moves one seat
                    seated = table[rotation:] + table[:rotation]
                    payoffs = play_hand(seated, deck)
                    for bot, won in zip(seated, payoffs):
                        chips[bot.name] += won
    return chips


def pick_parent(ranked, rng):
    """Usually pick a top bot, but sometimes a lower-ranked one to keep styles diverse."""
    cutoff = int(len(ranked) * TOP_FRACTION)
    if rng.random() < TOP_SHARE:
        return rng.choice(ranked[:cutoff])
    return rng.choice(ranked[cutoff:])


def next_generation(population, chips, rng):
    """Keep the best bots, and fill the rest with children of parents drawn by rank."""
    ranked = sorted(population, key=lambda bot: chips[bot.name], reverse=True)

    new_population = ranked[:KEEP_BEST]
    while len(new_population) < len(population):
        mom = pick_parent(ranked, rng)
        dad = pick_parent(ranked, rng)
        child = crossover(mom.tree, dad.tree, rng)    # mix the parents' trees
        child = mutate(child, rng)                    # plus small random tweaks
        new_population.append(EvolvedBot(child))
    return new_population


def report_card(population, chips):
    """Our best 3 bots against the 5 fixed bots from the proposal.
    Returns how much each of our bots wins on average, in milli-big-blinds per hand."""
    ranked = sorted(population, key=lambda bot: chips[bot.name], reverse=True)
    table = ranked[:3] + [RandomBot(), CallBot(), RaiseBot(), TightAggressiveBot(), EquityBot()]

    our_chips = 0
    for deck in range(1_000_000, 1_000_000 + TEST_DECKS):    # same test decks every time
        for rotation in range(8):
            seated = table[rotation:] + table[:rotation]
            payoffs = play_hand(seated, deck)
            for bot, won in zip(seated, payoffs):
                if isinstance(bot, EvolvedBot):               # only count our bots
                    our_chips += won

    hands = TEST_DECKS * 8
    return our_chips / 3 / hands / BIG_BLIND * 1000


if __name__ == "__main__":
    rng = random.Random(SEED)

    # half start from the proposal's tree, half are random trees
    population = [EvolvedBot(seed_tree(rng)) for _ in range(POPULATION_SIZE // 2)]
    population += [EvolvedBot(random_tree(rng)) for _ in range(POPULATION_SIZE // 2)]

    for generation in range(GENERATIONS):
        chips = play_generation(population, generation, rng)
        best = max(population, key=lambda bot: chips[bot.name])
        print(f"generation {generation}: best is {best.name} with {chips[best.name]} chips")
        if generation % TEST_EVERY == 0 or generation == GENERATIONS - 1:
            score = report_card(population, chips)
            print(f"    report card: our best 3 win {score:+.0f} mbb per hand against the fixed bots")
        if generation < GENERATIONS - 1:              # don't breed after the last round
            population = next_generation(population, chips, rng)

    # save the final bots, best first, so we can study them afterwards
    population.sort(key=lambda bot: chips[bot.name], reverse=True)
    with open("final_population.pkl", "wb") as f:
        pickle.dump(population, f)

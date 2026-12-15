# PokerBOT

Evolving poker bots for 8-player no-limit Texas hold'em. Each evolved bot is a small decision tree: the splits ask questions about the situation (street, position, win chance, pot odds, ...), and each leaf holds a betting policy that decides how often to bet, how much, and how big a bet it will call. Bots play each other, the winners breed, and we measure how the population changes over the generations and how it does against simple fixed strategies.

By Jack and Allan. The research questions are in `Jack and Allan Project Proposal.pdf`.

## Setup

You need Python 3.13 or newer, [uv](https://docs.astral.sh/uv/), and a C compiler. On macOS, if `cc` is missing, run `xcode-select --install` once.

```bash
uv sync
```

That creates `.venv/` and installs PokerKit and matplotlib. You don't need to activate it if you start every command with `uv run`.

The first time anything imports `equity.py`, it compiles `equity.c` into `libequity.dylib` (or `libequity.so` on Linux) and recompiles whenever `equity.c` changes. The compiled library is in `.gitignore`: each machine builds its own.

## Running it

| Command | What it does | Time |
|---|---|---|
| `uv run games.py` | The fixed bots play 200 hands against each other and print each bot's net chips | ~1 s |
| `uv run equity.py` | Prints the win chance for a few example hands, then checks the engine: hand rankings, 2,000 random hands against PokerKit's evaluator, and known equity facts | ~1 s |
| `uv run genome.py` | Plays 8 random evolved bots against each other and checks that breeding always makes valid trees | seconds |
| `uv run evolve.py` | The evolution alone, printed to the terminal; saves `final_population.pkl` | long |
| `uv run experiment.py --quick` | A tiny evolution (16 bots, 4 generations) to check that everything works | ~1 min |
| `uv run experiment.py` | The full experiment, with charts and CSVs | long |
| `uv run experiment.py --hall` | The full experiment with a hall of fame: past champions keep playing during evolution | long |
| `uv run experiment.py --replot experiments/run_...` | Redraws the charts for an earlier run without replaying it | quick |
| `uv run experiment.py --compare experiments/run_*` | Compares the runs with and without `--hall` | minutes |

`experiment.py` also takes `--population` (a multiple of 8), `--generations`, `--seatings` and `--seed`. The defaults are in `evolve.py`: 80 bots, 25 generations, 5 seatings, seed 1. Ctrl+C stops a run early and still draws the charts for the generations it finished.

## How a game works

Every hand is 8 players, 200-chip stacks, blinds of 1 and 2. Everyone starts each hand back at 200 chips, so nothing carries over between hands. PokerKit runs the rules (`games.py`); we deal the cards from a shuffled deck so a given seed always gives the same cards.

Results use **duplicate dealing**: each deck is played 8 times, with the bots moved one seat over each time. Every bot gets every seat and every set of hole cards, so a bot can't come out ahead just by being dealt better cards or sitting in a better position. Bots that use randomness are reseeded from the deck and seat at the start of each hand, so their own coin flips don't add luck either.

On its turn, a bot gets an `Observation` (`observation.py`) and returns one of:

- `("fold",)`, which becomes a check when there's nothing to call
- `("call",)`, which checks or calls
- `("raise", amount)`, which raises *to* `amount`. Amounts outside the legal range are moved to the nearest legal amount, and a raise when raising isn't allowed becomes a call.

The observation holds the bot's cards, the board, the pot, the amount to call, pot odds, position (1 = acts first, 8 = acts last), the number of players still in, and the bot's **equity**: its chance of winning at showdown against random hands. `rel_equity` is equity times the number of players, so 1.0 is an average hand.

## Files

| File | What's in it |
|---|---|
| `games.py` | The game: the PokerKit setup, `play_hand`, and turning a bot's action into a legal move |
| `observation.py` | What a bot sees on its turn |
| `equity.c` | Fast hand evaluator and Monte Carlo equity simulation, in C |
| `equity.py` | Python wrapper around `equity.c`, with caching and a preflop lookup table |
| `preflop.py` | Builds `preflop_equity.json`: preflop equity for all 169 starting-hand types at 2 to 8 players, from 100,000 simulations each. Rebuild with `uv run preflop.py` |
| `baseline_bots.py` | The fixed bots: always call, always raise, always fold, random, equity-based, and tight-aggressive |
| `genome.py` | The evolved bot: decision-tree splits, leaf betting curves, mutation and crossover |
| `evolve.py` | The evolution loop and its settings |
| `experiment.py` | Runs `evolve.py`, measures the population, and draws the charts |
| `experiments/` | Saved results, one folder per run |

## Results

Each run of `experiment.py` saves to `experiments/run_<date>_<time>_seed<N>/` (with `_hall` added for hall-of-fame runs):

- `history.csv`: one row per generation: best and median chips, the report card against the fixed bots, diversity, how often bots bet weak and strong hands, tree size
- `baselines.csv`: our best bots against each fixed bot, in milli-big-blinds per hand, with 95% margins
- `champions.csv`: each generation's champion against earlier champions
- `bluffs.csv`: how often bluffs worked and what they earned, by street
- `1_chips.png` to `12_style_over_time.png`: the charts
- `trees/gen_XX.png`: the winning tree in each generation
- `data.pkl`: everything above, used by `--replot`

`experiments/hall_of_fame_comparison/` holds the output of `--compare`.

Results are in **milli-big-blinds per hand** (mbb/hand): thousandths of a big blind won per hand played. +1000 mbb/hand means winning one big blind (2 chips) per hand on average.

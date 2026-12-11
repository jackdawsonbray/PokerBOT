"""

Precomputed preflop equity: 169 hand classes x 2..8 players.

Could've used an API but this is more defensive, and make sure it aligns with our rules
Build once with:  python preflop.py
That writes preflop_equity.json, which equity.py then reads instead of simulating.
"""
RANKS = "23456789TJQKA"

import json
from pathlib import Path



TABLE_FILE = Path(__file__).resolve().parent / "preflop_equity.json"
SAMPLES = 100_000          # far more than the 1,000 used after the flop: computed once, reused forever
PLAYER_COUNTS = range(2, 9)  # 2..8 players = 1..7 opponents


def hand_class(c1: int, c2: int) -> str:
    """Two card ints -> 'AA', 'AKs' or 'AKo'."""
    r1, r2 = sorted((c1 // 4, c2 // 4), reverse=True)
    if r1 == r2:
        return RANKS[r1] * 2
    suited = "s" if c1 % 4 == c2 % 4 else "o"
    return RANKS[r1] + RANKS[r2] + suited


def all_classes():
    """One example hand per class: yields ('AKs', (card1, card2)) 169 times."""
    for r1 in range(12, -1, -1):
        for r2 in range(r1, -1, -1):
            if r1 == r2:
                yield RANKS[r1] * 2, (r1 * 4 + 0, r2 * 4 + 1)       # pair: two suits
            else:
                yield RANKS[r1] + RANKS[r2] + "s", (r1 * 4, r2 * 4)  # same suit
                yield RANKS[r1] + RANKS[r2] + "o", (r1 * 4, r2 * 4 + 1)

# AI help here
def build():
    from equity import _lib, _IntArray2, _IntArray5, _stable_seed
    table = {}
    for name, hole in all_classes():
        table[name] = [
            _lib.equity(_IntArray2(*hole), _IntArray5(0, 0, 0, 0, 0), 0, n,
                        SAMPLES, _stable_seed(hole, (), n))
            for n in PLAYER_COUNTS
        ]
    TABLE_FILE.write_text(json.dumps(table, indent=1))
    print(f"wrote {len(table)} hand classes to {TABLE_FILE.name}")


def load():
    return json.loads(TABLE_FILE.read_text()) if TABLE_FILE.exists() else None


if __name__ == "__main__":
    build()
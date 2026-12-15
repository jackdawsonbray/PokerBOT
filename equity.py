"""Python wrapper around equity.c.

Usage:
    from equity import equity
    e = equity(obs.cards, obs.board, obs.n_active)   # PokerKit Cards or strings like 'Ac'

The first import compiles equity.c into a shared library next to this file
(needs a C compiler: on macOS run `xcode-select --install` once if `cc` is missing).
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "equity.c"
LIBRARY = HERE / ("libequity.dylib" if sys.platform == "darwin" else "libequity.so")

DEFAULT_SAMPLES = 1000


# ---------------------------------------------------------------------------
# Build and load the C library
# ---------------------------------------------------------------------------

def _build() -> None:
    cmd = ["cc", "-O3", "-shared", "-fPIC", "-o", str(LIBRARY), str(SOURCE)]
    subprocess.run(cmd, check=True)


if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
    _build()

_lib = ctypes.CDLL(str(LIBRARY))

_IntArray2 = ctypes.c_int * 2
_IntArray5 = ctypes.c_int * 5
_IntArray7 = ctypes.c_int * 7

_lib.equity.argtypes = [
    ctypes.POINTER(ctypes.c_int),  # hole
    ctypes.POINTER(ctypes.c_int),  # board
    ctypes.c_int,                  # n_board
    ctypes.c_int,                  # n_players
    ctypes.c_int,                  # samples
    ctypes.c_uint64,               # seed
]
_lib.equity.restype = ctypes.c_double

_lib.evaluate_hand.argtypes = [ctypes.POINTER(ctypes.c_int)]
_lib.evaluate_hand.restype = ctypes.c_uint32


# ---------------------------------------------------------------------------
# Card conversion: 'Ac' or a PokerKit Card -> int 0..51 (rank * 4 + suit)
# ---------------------------------------------------------------------------

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def card_to_int(card) -> int:
    text = card if isinstance(card, str) else repr(card)
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def int_to_card(c: int) -> str:
    return RANKS[c // 4] + SUITS[c % 4]


# ---------------------------------------------------------------------------
# Equity
# ---------------------------------------------------------------------------

def _stable_seed(hole: tuple[int, ...], board: tuple[int, ...], n_players: int) -> int:
    """Same situation -> same seed -> same equity. Python's hash() changes per run, so roll our own."""
    s = 1469598103934665603  # FNV-1a 64-bit
    for x in (*hole, 99, *board, 99, n_players):
        s ^= x + 1
        s = (s * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return s or 1


@lru_cache(maxsize=1_000_000)
def _equity_ints(hole: tuple[int, int], board: tuple[int, ...], n_players: int, samples: int) -> float:
    h = _IntArray2(*hole)
    b = _IntArray5(*board, *([0] * (5 - len(board))))
    return _lib.equity(h, b, len(board), n_players, samples, _stable_seed(hole, board, n_players))


def _preflop_canonical(hole: tuple[int, int]) -> tuple[int, int]:
    """Map any preflop hand to one representative of its 169-class (e.g. any AKs -> AcKc).

    Suits don't matter preflop, so all 4 AKs hands share one cached result.
    """
    r1, r2 = sorted((hole[0] // 4, hole[1] // 4), reverse=True)
    suited = hole[0] % 4 == hole[1] % 4
    if r1 == r2:
        return (r1 * 4 + 0, r2 * 4 + 1)   # pair: clubs + diamonds
    if suited:
        return (r1 * 4 + 0, r2 * 4 + 0)   # suited: both clubs
    return (r1 * 4 + 0, r2 * 4 + 1)       # offsuit: clubs + diamonds

_PREFLOP = None   # filled in by load_preflop_table() at the bottom of this file


def load_preflop_table():
    """Load the preflop table for lookups"""
    global _PREFLOP
    from preflop import load
    _PREFLOP = load()


load_preflop_table()

def equity(hole_cards, board_cards, n_players: int, samples: int = DEFAULT_SAMPLES) -> float:
    """Probability of winning at showdown vs (n_players - 1) random hands. Ties are split.

    hole_cards:  2 cards (PokerKit Cards or strings like 'Ac')
    board_cards: 0, 3, 4 or 5 cards
    n_players:   players still in the hand, including you
    """
    if n_players <= 1:
        return 1.0
    hole = tuple(sorted(card_to_int(c) for c in hole_cards))
    board = tuple(sorted(card_to_int(c) for c in board_cards))
    if len(hole) != 2 or len(board) not in (0, 3, 4, 5):
        raise ValueError(f"need 2 hole cards and 0/3/4/5 board cards, got {len(hole)} and {len(board)}")
    if not board:
        if _PREFLOP is not None:
            from preflop import hand_class
            return _PREFLOP[hand_class(*hole)][n_players - 2]
        hole = _preflop_canonical(hole)   # no table yet: simulate as before
    return _equity_ints(hole, board, n_players, samples)


def evaluate(cards7) -> int:
    """Score of a 7-card hand; higher is better, equal means tie. Mostly for testing."""
    ints = [card_to_int(c) for c in cards7]
    return _lib.evaluate_hand(_IntArray7(*ints))


def cache_info():
    return _equity_ints.cache_info()


def self_check(hands: int = 2000) -> list[str]:
    """Check the engine against PokerKit and a few known facts. Returns what failed (empty = all good)."""
    import random
    from pokerkit import StandardHighHand

    failures = []

    # every hand category should beat the one below it
    ladder = [
        "Ac Kc Qc Jc Tc 2d 3h",   # royal flush
        "9s 8s 7s 6s 5s 2d 3h",   # straight flush
        "Qd Qh Qs Qc 7d 2s 3h",   # four of a kind
        "Jd Jh Js 4c 4d 2s 8h",   # full house
        "Ah 9h 7h 4h 2h Kd Qs",   # flush
        "9d 8h 7s 6c 5d 2s Kh",   # straight
        "Ad 2h 3s 4c 5d Ks 9h",   # ace-low straight
        "7d 7h 7s Ac Kd 2s 4h",   # three of a kind
        "Kd Kh 8s 8c Ad 2s 4h",   # two pair
        "Ad Ah Ks 7c 5d 3s 2h",   # one pair, king kicker
        "Ad Ah Qs 7c 5d 3s 2h",   # one pair, queen kicker
        "Ad Kh 9s 7c 5d 3s 2h",   # high card
    ]
    for better, worse in zip(ladder, ladder[1:]):
        if evaluate(better.split()) <= evaluate(worse.split()):
            failures.append(f"{better} should beat {worse}")

    # our evaluator should pick the same winner as PokerKit's
    rng = random.Random(1)
    disagree = 0
    for _ in range(hands):
        deal = [int_to_card(c) for c in rng.sample(range(52), 9)]
        a, b = deal[:7], deal[2:]                     # two hands sharing 5 cards
        ours = (evaluate(a) > evaluate(b)) - (evaluate(a) < evaluate(b))
        ha, hb = StandardHighHand.from_game("".join(a)), StandardHighHand.from_game("".join(b))
        if ours != (ha > hb) - (ha < hb):
            disagree += 1
    if disagree:
        failures.append(f"disagrees with PokerKit on {disagree} of {hands} hands")

    # known equity facts
    if abs(equity(["Ac", "Ad"], [], 2) - 0.85) > 0.02:
        failures.append("pocket aces heads-up should win about 85%")
    aces = [equity(["Ac", "Ad"], [], n) for n in range(2, 9)]
    if aces != sorted(aces, reverse=True):
        failures.append("equity should drop as players are added")
    if equity(["Ac", "Kc"], ["Qc", "Jc", "Tc", "2d", "3h"], 8) != 1.0:
        failures.append("a royal flush should always win")
    royal_board = ["As", "Ks", "Qs", "Js", "Ts"]       # everyone plays the board: a tie
    if abs(equity(["2c", "3d"], royal_board, 4) - 0.25) > 1e-9:
        failures.append("a 4-way tie should count as 1/4 of a win")

    return failures


if __name__ == "__main__":
    import time

    examples = [
        (["Ac", "Ad"], [], 2),
        (["Ac", "Ad"], [], 8),
        (["7c", "2d"], [], 8),
        (["Ac", "Kd"], ["Qh", "Js", "2c"], 8),
        (["9h", "8h"], ["Kc", "7d", "2s"], 2),
    ]
    for hole, board, n in examples:
        t = time.perf_counter()
        e = equity(hole, board, n)
        ms = (time.perf_counter() - t) * 1000
        print(f"{' '.join(hole):6s} | {' '.join(board) or '(preflop)':10s} | {n} players -> "
              f"{e:.3f}   ({ms:.2f} ms)")

    print("\nchecking the engine...")
    failures = self_check()
    for failure in failures:
        print("  FAILED:", failure)
    if failures:
        sys.exit(1)
    print("  all checks passed: hand rankings, 2000 random hands vs PokerKit, equity facts")

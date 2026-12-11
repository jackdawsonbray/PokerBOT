/*
 * equity.c — fast Monte Carlo hand equity for Texas Hold'em.
 *
 * Cards are ints 0..51:  card = rank * 4 + suit
 *   rank: 0 = 2, 1 = 3, ..., 8 = T, 9 = J, 10 = Q, 11 = K, 12 = A
 *   suit: 0 = c, 1 = d, 2 = h, 3 = s
 *
 * Build (macOS / Linux):
 *   cc -O3 -shared -fPIC -o libequity.so equity.c
 * (equity.py does this for you automatically the first time.)
 * pokerkit included a Monte Carlo calculator for equity odds, but it was slow. This file was written by AI to help speed up this process.
 */

#include <stdint.h>

/* ---------------------------------------------------------------------- */
/* Random numbers: xorshift64*, small and fast, seeded per call            */
/* ---------------------------------------------------------------------- */

static inline uint64_t next_rand(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* uniform integer in [0, n) */
static inline int rand_below(uint64_t *s, int n) {
    return (int)((next_rand(s) >> 32) * (uint64_t)n >> 32);
}

/* ---------------------------------------------------------------------- */
/* 7-card hand evaluator                                                   */
/*                                                                         */
/* Returns a score where HIGHER IS BETTER. Equal scores mean a tie.        */
/* score = category << 20 | five 4-bit tiebreak ranks                       */
/* categories: 8 straight flush, 7 quads, 6 full house, 5 flush,           */
/*             4 straight, 3 trips, 2 two pair, 1 pair, 0 high card        */
/* ---------------------------------------------------------------------- */

/* Highest rank of a 5-card straight in a 13-bit rank mask, or -1.
 * Ace can play low (A-2-3-4-5), which counts as a 5-high straight (rank 3). */
static inline int straight_high(uint32_t m) {
    /* bit 0 = ace-low, bits 1..13 = ranks 2..A */
    uint32_t e = (m << 1) | ((m >> 12) & 1);
    uint32_t r = e & (e >> 1) & (e >> 2) & (e >> 3) & (e >> 4);
    if (!r) return -1;
    int hi = 31 - __builtin_clz(r);   /* lowest bit of the top run */
    return hi + 3;                    /* shift back: top card of that run */
}

/* Pack up to 5 ranks (highest first) from a mask, taking `k` of them. */
static inline uint32_t top_ranks(uint32_t m, int k, uint32_t acc) {
    for (int r = 12; r >= 0 && k > 0; r--) {
        if (m & (1u << r)) {
            acc = (acc << 4) | (uint32_t)r;
            k--;
        }
    }
    return acc;
}

static uint32_t evaluate7(const int *c) {
    uint32_t suit_mask[4] = {0, 0, 0, 0};
    int count[13] = {0};
    uint32_t all = 0;

    for (int i = 0; i < 7; i++) {
        int r = c[i] >> 2, s = c[i] & 3;
        suit_mask[s] |= 1u << r;
        count[r]++;
        all |= 1u << r;
    }

    /* Flush / straight flush. With 7 cards, a flush can't coexist with quads
     * or a full house, so checking it first is safe. */
    for (int s = 0; s < 4; s++) {
        if (__builtin_popcount(suit_mask[s]) >= 5) {
            int sh = straight_high(suit_mask[s]);
            if (sh >= 0) return (8u << 20) | (uint32_t)sh;
            return (5u << 20) | top_ranks(suit_mask[s], 5, 0);
        }
    }

    int quad = -1, trip1 = -1, trip2 = -1, pair1 = -1, pair2 = -1, pair3 = -1;
    for (int r = 12; r >= 0; r--) {
        if (count[r] == 4) quad = r;
        else if (count[r] == 3) { if (trip1 < 0) trip1 = r; else if (trip2 < 0) trip2 = r; }
        else if (count[r] == 2) {
            if (pair1 < 0) pair1 = r; else if (pair2 < 0) pair2 = r; else if (pair3 < 0) pair3 = r;
        }
    }

    if (quad >= 0) {
        return (7u << 20) | ((uint32_t)quad << 4) | top_ranks(all & ~(1u << quad), 1, 0);
    }
    if (trip1 >= 0 && (trip2 >= 0 || pair1 >= 0)) {
        int p = trip2 > pair1 ? trip2 : pair1;   /* best pair for the boat */
        return (6u << 20) | ((uint32_t)trip1 << 4) | (uint32_t)p;
    }
    int sh = straight_high(all);
    if (sh >= 0) return (4u << 20) | (uint32_t)sh;

    if (trip1 >= 0) {
        uint32_t rest = all & ~(1u << trip1);
        return (3u << 20) | top_ranks(rest, 2, (uint32_t)trip1);
    }
    if (pair1 >= 0 && pair2 >= 0) {
        uint32_t rest = all & ~(1u << pair1) & ~(1u << pair2);
        return (2u << 20) | top_ranks(rest, 1, ((uint32_t)pair1 << 4) | (uint32_t)pair2);
    }
    (void)pair3;
    if (pair1 >= 0) {
        uint32_t rest = all & ~(1u << pair1);
        return (1u << 20) | top_ranks(rest, 3, (uint32_t)pair1);
    }
    return top_ranks(all, 5, 0);
}

/* Exposed for testing: evaluate one 7-card hand. */
uint32_t evaluate_hand(const int *cards7) {
    return evaluate7(cards7);
}

/* ---------------------------------------------------------------------- */
/* Monte Carlo equity                                                      */
/* ---------------------------------------------------------------------- */

/*
 * Probability that hole[0..1] wins at showdown against (n_players - 1)
 * opponents holding uniformly random hands, given the board so far.
 * Ties are split: a 3-way tie for best hand counts as 1/3 of a win.
 *
 * hole:      2 cards
 * board:     n_board cards (0, 3, 4 or 5)
 * n_players: players in the hand including us (2..10)
 * samples:   number of random runouts
 * seed:      RNG seed (same inputs + same seed -> same answer)
 */
double equity(const int *hole, const int *board, int n_board,
              int n_players, int samples, uint64_t seed) {
    if (n_players < 2) return 1.0;

    int used[52] = {0};
    used[hole[0]] = used[hole[1]] = 1;
    for (int i = 0; i < n_board; i++) used[board[i]] = 1;

    int rest[52], n_rest = 0;
    for (int c = 0; c < 52; c++) if (!used[c]) rest[n_rest++] = c;

    int need_board = 5 - n_board;
    int n_opp = n_players - 1;
    int draw = need_board + 2 * n_opp;

    uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ULL;
    double wins = 0.0;

    int mine[7], theirs[7];
    mine[0] = hole[0];
    mine[1] = hole[1];
    for (int i = 0; i < n_board; i++) mine[2 + i] = theirs[2 + i] = board[i];

    for (int t = 0; t < samples; t++) {
        /* partial Fisher-Yates: the first `draw` slots become a random sample */
        for (int i = 0; i < draw; i++) {
            int j = i + rand_below(&s, n_rest - i);
            int tmp = rest[i]; rest[i] = rest[j]; rest[j] = tmp;
        }

        for (int i = 0; i < need_board; i++) mine[2 + n_board + i] = theirs[2 + n_board + i] = rest[i];

        uint32_t my_score = evaluate7(mine);
        int beaten = 0, ties = 0;
        for (int o = 0; o < n_opp; o++) {
            theirs[0] = rest[need_board + 2 * o];
            theirs[1] = rest[need_board + 2 * o + 1];
            uint32_t sc = evaluate7(theirs);
            if (sc > my_score) { beaten = 1; break; }
            if (sc == my_score) ties++;
        }
        if (!beaten) wins += 1.0 / (ties + 1);
    }
    return wins / samples;
}

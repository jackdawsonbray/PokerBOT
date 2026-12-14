from pokerkit import *
import random
from observation import Observation
from baseline_bots import CallBot, RaiseBot, RandomBot, FoldBot, EquityBot, TightAggressiveBot

PLAYER_COUNT = 8
game = NoLimitTexasHoldem(
    (
        Automation.ANTE_POSTING,
        Automation.BET_COLLECTION,
        Automation.BLIND_OR_STRADDLE_POSTING,
        Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
        Automation.HAND_KILLING,
        Automation.CHIPS_PUSHING,
        Automation.CHIPS_PULLING,
    ),
    True,     # ante trimming (doesn't matter here)
    0,        # ante
    (1, 2),   # small blind, big blind
    2,        # minimum bet
)

def apply_action(state, action):
    kind = action[0]
    if kind == "raise" and state.can_complete_bet_or_raise_to():
        lo = state.min_completion_betting_or_raising_to_amount
        hi = state.max_completion_betting_or_raising_to_amount
        if lo <= action[1] <= hi:
            amount = int(action[1])
        elif action[1] < lo:
            amount = lo
        else:   
            amount = hi
        state.complete_bet_or_raise_to(amount)
        
    elif kind == "fold" and state.checking_or_calling_amount > 0:
        state.fold()
    else:
        state.check_or_call()

def play_hand(bots,seed=67):
    # reseed every bot from (deck, seat): any bot in this seat with this deck
    # draws the same random numbers, so its own coin flips don't add luck
    for seat, bot in enumerate(bots):
        bot.new_hand(seed * PLAYER_COUNT + seat)

    state = game((200,) * PLAYER_COUNT, PLAYER_COUNT)
    deck =list(Deck.STANDARD)
    random.Random(seed).shuffle(deck)
    cards = iter(deck)
    for i in range(PLAYER_COUNT):
        card_1 = next(cards)
        card_2 = next(cards)
        state.deal_hole([card_1, card_2])

    while state.status:
        if state.can_burn_card():
            state.burn_card(next(cards))
            continue
        if state.can_deal_board():
            if len(state.board_cards) == 0:
                flop = [next(cards), next(cards), next(cards)]
                state.deal_board(flop)
            else:
                state.deal_board(next(cards))
                
        

        else:
            seat = state.actor_index
            obs = Observation(state, seat)
            action = bots[seat].act(obs)
            apply_action(state, action)
    return state.payoffs

if __name__ == "__main__":
    bots = [CallBot(), RaiseBot(), RandomBot(), FoldBot(),
            EquityBot(), TightAggressiveBot(), EquityBot(), TightAggressiveBot()]

    # duplicate dealing: every deck played from all 8 seats (25 x 8 = 200 hands)
    totals = {}
    for deck in range(25):
        for rotation in range(PLAYER_COUNT):
            seated = bots[rotation:] + bots[:rotation]
            payoffs = play_hand(seated, deck)
            for bot, chips in zip(seated, payoffs):
                totals[bot.name] = totals.get(bot.name, 0) + chips

    for name, total in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"{name:18s} {total:+6d}")
    print("sum:", sum(totals.values()))
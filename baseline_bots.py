import random
class Bot:
    """What every bot has. Subclasses set `name` and write `act`."""
    name = "bot"

    def new_hand(self, seed):
        """Called by play_hand at the start of every hand. Bots that use
        randomness reseed here so the same spot draws the same numbers;
        the rest ignore it."""
        pass

    def act(self, obs):
        raise NotImplementedError


class CallBot(Bot):
    name = "Callways"
    def act(self, obs):
        return ("call",)

class FoldBot(Bot):
    name = "always_fold"
    def act(self, obs):
        return("fold",)

class RandomBot(Bot):
    name = "random_bot"
    def __init__(self):
        self.rng = random.Random(0)
    def new_hand(self, seed):
        self.rng.seed(seed)
    def act(self, obs):
        r = self.rng.random()
        if r < .33:
            return("raise", 50)
        elif .33 <= r < .66:
            return ("call",)
        else:
            return ("fold",)

class RaiseBot(Bot):
    name = "raise_bot"
    def act(self, obs):
        return("raise", obs.min_raise_to)

class EquityBot(Bot):
    """Pure equity bot: plays only off its win chance.

    Better than its fair share (1 / players)?  Bet, sized in proportion to equity.
    Otherwise call when the price is right (equity > pot odds), else fold.
    """
    name = "equity_bot"

    def act(self, obs):
        fair_share = 1 / obs.n_active
        if obs.equity > fair_share and obs.can_raise:
            return ("raise", obs.current_bet + obs.equity * obs.pot)
        if obs.equity > obs.pot_odds:
            return ("call",)
        return ("fold",)


class TightAggressiveBot(Bot):
    """Tight-aggressive (TAG): plays few hands, but plays them hard.

    Strong (2x fair share): raise the size of the pot.
    Decent (above fair share AND priced in): call.
    Anything else: fold (or check if it's free).
    """
    name = "tight_aggressive"

    def act(self, obs):
        fair_share = 1 / obs.n_active
        if obs.equity > 2 * fair_share and obs.can_raise:
            return ("raise", obs.current_bet + obs.to_call + obs.pot)
        if obs.equity > fair_share and obs.equity > obs.pot_odds:
            return ("call",)
        return ("fold",)
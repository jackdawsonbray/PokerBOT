from equity import equity


class Observation:
    def __init__(self, state, seat):
        if state.actor_index != seat:
            raise ValueError(f"Seat {seat} is not the one to act")

        # --- this player's private info ---
        self.seat = seat
        self.stack = state.stacks[seat]
        self.cards = list(state.hole_cards[seat])

        # --- shared table info ---
        self.board = [slot[0] for slot in state.board_cards]
        self.street = state.street_index
        self.pot = state.total_pot_amount
        self.n_active = sum(state.statuses)

        # --- betting situation ---
        self.to_call = state.checking_or_calling_amount
        self.current_bet = max(state.bets)
        self.facing_raise = state.completion_betting_or_raising_count > 0
        self.pot_odds = self.to_call / (self.pot + self.to_call) if self.to_call > 0 else 0.0

        # --- legal moves (fold and check/call are always available on your turn) ---
        self.can_raise = state.can_complete_bet_or_raise_to()
        self.min_raise_to = state.min_completion_betting_or_raising_to_amount if self.can_raise else None
        self.max_raise_to = state.max_completion_betting_or_raising_to_amount if self.can_raise else None

        # --- derived features ---
        self.in_position = self._in_position(state, seat)
        self.equity = equity(self.cards, self.board, self.n_active)

    def _in_position(self, state, seat):
        if state.street_index == 0:
            order = [2, 3, 4, 5, 6, 7, 0, 1]    # preflop
        else:
            order = [0, 1, 2, 3, 4, 5, 6, 7]    # postflop

        still_in = [s for s in order if state.statuses[s] and state.stacks[s] > 0]
        return still_in[-1] == seat

    def __repr__(self):
        return (f"Observation(seat={self.seat}, street={self.street}, cards={self.cards}, "
                f"board={self.board}, pot={self.pot}, to_call={self.to_call}, "
                f"stack={self.stack}, n_active={self.n_active}, facing_raise={self.facing_raise}, "
                f"in_position={self.in_position}, equity={self.equity:.3f}, "
                f"pot_odds={self.pot_odds:.2f}, raise_range={self.min_raise_to}-{self.max_raise_to})")
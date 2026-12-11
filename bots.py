import random
class Bot:
    def __init__(self, name, obs):
        
        self.name = name

    def act(self, obs):
        raise NotImplementedError   


class CallBot:
    name = "Callways"
    def act(self, obs):
        return ("call",)

class FoldBot:
    name = "always_fold"
    def act(self, obs):
        return("fold",)

class RandomBot:
    name = "random_bot"
    def act(self, obs):
        r = random.random()
        if r < .33:
            return("raise", 50)
        elif .33 <= r < .66:
            return ("call",)
        else:
            return ("fold",)
class RaiseBot:
    name = "raise_bot"
    def act(self, obs):
        return("raise", obs.min_raise_to)
"""Copy outside the package before editing. Interface demo only."""
import random
class Bot:
    def reset(self, *, side, deck, seed):
        self.rng=random.Random(int(seed))
    def act(self, words, effects, tick, names, legal, tiles):
        options=[i for i in range(6) if legal[i]]
        if not options or self.rng.random()<0.5:return None
        i=self.rng.choice(options)
        return i, self.rng.choice(tiles[i].nonzero()[0].tolist()) if i<4 else 0

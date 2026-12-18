"""External Wave-3 BT512 bot. Keep the search modules, weights and config fixed for a run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.kata_search import SearchEngine, SearchConfig, SearchSeat

CONFIG = SearchConfig(evals=16, replies=4, ticks=35, time_ms=205, card_prior=.038,
                      tile_prior=.018, margin=2.4, diversity=1.05, self_followup=False,
                      reply_ticks=35, reply_weight=.55, reply_gate=-2.4, wait=-1.)
ENGINE = SearchEngine(CONFIG, device="cuda", batch=16)


class Bot(SearchSeat):
    def __init__(self):
        super().__init__(ENGINE)

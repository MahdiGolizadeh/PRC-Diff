"""Reproducible domain-only prompt composition (vocabulary from the SIM10K notebook)."""
from __future__ import annotations
import random

PROMPT_VOCABULARY = {
    "weather": ["a foggy photo", "a dense fog photo", "a hazy photo", "a rainy photo",
                "a heavy rain photo", "a snowy photo", "an overcast photo", "a sunny photo"],
    "time_of_day": ["a daytime photo", "a golden hour photo", "a dusk photo", "a dawn photo", "a nighttime photo"],
}

class PromptSampler:
    def __init__(self, k=2, seed=0, vocabulary=None, neutral_prompt=""):
        self.k, self.rng = int(k), random.Random(seed)
        self.vocabulary = vocabulary or PROMPT_VOCABULARY
        self.neutral_prompt = neutral_prompt
        self.prompts = [p for values in self.vocabulary.values() for p in values]
        if self.k < 0 or not self.prompts and self.k:
            raise ValueError("k must be nonnegative and prompt vocabulary nonempty")
    def sample(self):
        return self.rng.sample(self.prompts, self.k) if self.k <= len(self.prompts) else [self.rng.choice(self.prompts) for _ in range(self.k)]
    def state_dict(self): return {"rng_state": self.rng.getstate()}
    def load_state_dict(self,state): self.rng.setstate(state["rng_state"])

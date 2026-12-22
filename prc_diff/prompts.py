"""Reproducible domain-only prompt composition (vocabulary from the SIM10K notebook)."""
from __future__ import annotations
import random
from itertools import combinations, product

PROMPT_VOCABULARY = {
    "weather": ["a foggy photo", "a dense fog photo", "a hazy photo", "a rainy photo",
                "a heavy rain photo", "a snowy photo", "an overcast photo", "a sunny photo"],
    "time_of_day": ["a daytime photo", "a golden hour photo", "a dusk photo", "a dawn photo", "a nighttime photo"],
}

ATTRIBUTE_GROUPS = {
    "time": ["daytime", "golden hour", "dusk", "dawn", "night"],
    "weather": ["foggy", "dense fog", "hazy", "rainy", "heavy rain", "snowy", "overcast", "sunny"],
    "sensor": ["dashcam", "low resolution", "motion blur", "film grain", "overexposed",
               "underexposed", "JPEG compression", "smartphone photo", "real photograph"],
    "scene": ["urban street", "highway", "suburban road", "parking lot"],
}

SENSOR_DESCRIPTORS = {
    "low resolution": "low-resolution", "motion blur": "motion-blurred",
    "film grain": "film-grain", "JPEG compression": "JPEG-compressed",
    "smartphone photo": "smartphone", "real photograph": "real",
}


def _article(text):
    return "an" if text.lower().startswith(("a", "e", "i", "o", "u")) else "a"


def compose_attributes(attributes):
    """Compose optional domain attributes without specifying object counts or identities."""
    parts = []
    for group in ("time", "weather", "sensor"):
        value = attributes.get(group)
        if not value:
            continue
        if group == "sensor":
            value = SENSOR_DESCRIPTORS.get(value, value)
        if group == "weather":
            value = {"dense fog": "densely foggy", "heavy rain": "heavily rainy"}.get(value, value)
        parts.append(value)
    description = " ".join([*parts, "photo"])
    scene = attributes.get("scene")
    suffix = f" of {_article(scene)} {scene}" if scene else ""
    return f"{_article(description)} {description}{suffix}"


def sample_attributes(rng, groups, probabilities):
    """Independently activate groups and uniformly choose one value per active group."""
    selected = {}
    for group, values in groups.items():
        q = float(probabilities.get(group, 0.0))
        if not 0 <= q <= 1:
            raise ValueError(f"Probability for {group} must be between 0 and 1")
        if q and not values:
            raise ValueError(f"Attribute group {group} is empty")
        if rng.random() < q:
            selected[group] = rng.choice(values)
    return selected

class PromptSampler:
    def __init__(self, k=2, seed=0, vocabulary=None, neutral_prompt="", combinations_config=None,
                 attribute_config=None):
        self.k, self.rng = int(k), random.Random(seed)
        self.vocabulary = vocabulary or PROMPT_VOCABULARY
        self.neutral_prompt = neutral_prompt
        self.prompts = [p for values in self.vocabulary.values() for p in values]
        options = combinations_config or {}
        self.attribute_config = attribute_config or {}
        self.attribute_mode = bool(self.attribute_config.get("enabled", False))
        if self.attribute_mode:
            if options.get("enabled", False):
                raise ValueError("Enable either prompt_combinations or prompt_attributes")
            self.groups = self.attribute_config.get("groups", ATTRIBUTE_GROUPS)
            self.probabilities = self.attribute_config.get("probabilities", {})
            if not any(self.probabilities.get(g, 0) > 0 and values for g, values in self.groups.items()):
                raise ValueError("At least one attribute group must have a positive probability and values")
            for group, values in self.groups.items():
                q = float(self.probabilities.get(group, 0))
                if group not in ATTRIBUTE_GROUPS or not 0 <= q <= 1 or (q and not values):
                    raise ValueError(f"Invalid attribute group or probability: {group}")
        if options.get("enabled", False) and not self.attribute_mode:
            template = options.get("template", "a photo with {first} and {second} conditions")
            def descriptor(phrase):
                words = phrase.strip().split()
                if words and words[0].lower() in ("a", "an"):
                    words = words[1:]
                if words and words[-1].lower() == "photo":
                    words = words[:-1]
                return " ".join(words)
            self.prompts = [
                template.format(first=descriptor(a), second=descriptor(b))
                for (_, left), (_, right) in combinations(self.vocabulary.items(), 2)
                for a, b in product(left, right)
            ]
        if self.k < 0 or (not self.attribute_mode and not self.prompts and self.k):
            raise ValueError("k must be nonnegative and prompt vocabulary nonempty")
    def sample(self):
        if self.attribute_mode:
            prompts = []
            while len(prompts) < self.k:
                attributes = sample_attributes(self.rng, self.groups, self.probabilities)
                if attributes:
                    prompts.append(compose_attributes(attributes))
            return prompts
        return self.rng.sample(self.prompts, self.k) if self.k <= len(self.prompts) else [self.rng.choice(self.prompts) for _ in range(self.k)]
    def state_dict(self): return {"rng_state": self.rng.getstate()}
    def load_state_dict(self,state): self.rng.setstate(state["rng_state"])

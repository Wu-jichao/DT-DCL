"""Experiment options as a JSON-backed, validated configuration."""

import json
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ExperimentConfig:
    task: str = "example"
    seeds: tuple = (0,)
    epochs: int = 200
    batch_size: int = 128
    learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    contrastive_weight: float = 0.2
    entropy_weight: float = 0.2
    temperature: float = 0.05
    confidence_threshold: float = 0.90
    min_target_count: int = 10
    use_contrastive: bool = True
    use_entropy: bool = True

    def __post_init__(self):
        if not isinstance(self.task, str) or not self.task.strip():
            raise ValueError("task must be a nonempty label")
        for name, minimum in (("epochs", 1), ("batch_size", 2), ("min_target_count", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (not self.seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in self.seeds)
                or len(set(self.seeds)) != len(self.seeds)):
            raise ValueError("seeds must be a nonempty list of unique integers in [0, 2**32)")
        for name in ("learning_rate", "temperature", "weight_decay", "contrastive_weight", "entropy_weight",
                     "confidence_threshold"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.temperature == 0 or self.confidence_threshold > 1:
            raise ValueError("Learning rate and temperature must be positive; confidence uses [0, 1]")
        if type(self.use_contrastive) is not bool or type(self.use_entropy) is not bool:
            raise ValueError("Loss switches must be JSON booleans")

    @classmethod
    def from_json(cls, path):
        with path.open(encoding="utf-8") as stream:
            values = json.load(stream)
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object")
        if "seeds" in values:
            if not isinstance(values["seeds"], list):
                raise ValueError("seeds must be a JSON list")
            values["seeds"] = tuple(values["seeds"])
        return cls(**values)

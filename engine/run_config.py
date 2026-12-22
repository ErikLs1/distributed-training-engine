from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from engine.model import ModelConfig
from engine.training import TrainingConfig


@dataclass
class RunConfig:
    """
    Everything one training run needs, read from a YAML file in configs/.

    Any setting left out of the model or training section keeps its default value.
    """

    data_path: str
    model_settings: dict          # ModelConfig settings, except vocab_size
    training: TrainingConfig

    @classmethod
    def from_yaml(cls, path):
        settings = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

        unknown = set(settings) - {"data", "model", "training"}
        if unknown:
            raise ValueError(f"{path}: unknown sections {sorted(unknown)}")
        if "path" not in settings.get("data", {}):
            raise ValueError(f"{path}: missing data: path: <text file>")

        model_settings = settings.get("model", {})
        ModelConfig(vocab_size=1, **model_settings)   # check the names now, not later

        return cls(
            data_path=settings["data"]["path"],
            model_settings=model_settings,
            # A misspelled setting, like "bach_size", raises an error here
            training=TrainingConfig(**settings.get("training", {})),
        )

    def model_config(self, vocab_size):
        """
        Build the ModelConfig. vocab_size isn't in the file because it
        depends on the text: it's the number of distinct characters.
        """
        return ModelConfig(vocab_size=vocab_size, **self.model_settings)

    def describe(self):
        """A readable summary, printed at the start of every run."""
        return (f"data: {self.data_path}\n"
                f"model: {self.model_settings}\n"
                f"training: {asdict(self.training)}")
"""Training configuration loaded from a YAML file in configs/."""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines one policy training run."""

    run_name: str
    use_emotion: bool
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_length: int = 256
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: str | list[str] = "all-linear"
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.06
    epochs: int = 3
    batch_size: int = 16
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    fp16: bool = True
    seed: int = 42
    # Loss weight per action in ACTIONS order (Proceed, Clarify, Escalate); None = equal.
    class_weights: list[float] | None = None
    # Share of training families kept (learning curves); validation and test stay whole.
    train_fraction: float = 1.0
    # Share of training examples per epoch whose emotion reading is hidden (emotion-aware
    # policy only); see research/policy/dropout.py.
    emotion_dropout: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.emotion_dropout < 1:
            raise ValueError("emotion_dropout must be in [0, 1)")
        if self.emotion_dropout and not self.use_emotion:
            raise ValueError("emotion_dropout only applies when use_emotion is true")
        if not 0 < self.train_fraction <= 1:
            raise ValueError("train_fraction must be in (0, 1]")
        if self.class_weights is not None and (
            len(self.class_weights) != 3 or any(w <= 0 for w in self.class_weights)
        ):
            raise ValueError(
                "class_weights needs three positive numbers: Proceed, Clarify, Escalate"
            )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        """Load a config, rejecting unknown keys so typos fail loudly."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

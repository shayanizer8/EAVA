"""Paralinguistic path: a pretrained speech-emotion model plus a versioned label map.

The SER model is reused as-is (never trained here). Its native labels are folded into the
project's four tones by summing probabilities, so the mapped scores always sum to 1.
"""

import time
from dataclasses import dataclass

import numpy as np
import torch

from services.perception.audio import SAMPLE_RATE
from shared.contracts import EmotionScores, Tone


class LabelMap:
    """Native SER label -> project Tone."""

    def __init__(self, mapping: dict[str, str], version: str) -> None:
        self.mapping = {native.lower(): Tone(tone) for native, tone in mapping.items()}
        self.version = version

    def check_covers(self, native_labels: list[str]) -> None:
        missing = sorted({label.lower() for label in native_labels} - set(self.mapping))
        if missing:
            raise ValueError(f"label map {self.version} has no entry for: {', '.join(missing)}")

    def apply(self, native: dict[str, float]) -> EmotionScores:
        totals = dict.fromkeys(Tone, 0.0)
        for label, probability in native.items():
            totals[self.mapping[label.lower()]] += probability
        total = sum(totals.values()) or 1.0
        return EmotionScores(**{tone.value.lower(): totals[tone] / total for tone in Tone})


@dataclass(frozen=True)
class EmotionReading:
    native: dict[str, float]
    scores: EmotionScores
    top_label: Tone
    confidence: float
    latency_ms: int
    model: str


def top_tone(scores: EmotionScores) -> tuple[Tone, float]:
    values = {tone: getattr(scores, tone.value.lower()) for tone in Tone}
    tone = max(values, key=values.get)
    return tone, values[tone]


class MeanPoolHead(torch.nn.Module):
    """Head used by many community wav2vec 2.0 SER checkpoints (e.g. ehcalabres/...):
    mean-pool the encoder frames, then dense -> tanh -> output. Its weights are stored as
    classifier.dense.* and classifier.output.*, which transformers' standard
    Wav2Vec2ForSequenceClassification (projector + classifier) does not load."""

    def __init__(self, hidden_size: int, num_labels: int) -> None:
        super().__init__()
        self.dense = torch.nn.Linear(hidden_size, hidden_size)
        self.output = torch.nn.Linear(hidden_size, num_labels)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.output(torch.tanh(self.dense(frames.mean(dim=1))))


def _checkpoint_keys(model: str) -> dict[str, torch.Tensor] | None:
    """Return the classifier tensors when the checkpoint uses the mean-pool head."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    try:
        path = hf_hub_download(model, "model.safetensors")
    except Exception:  # noqa: BLE001 - no safetensors file: fall back to the standard loader
        return None
    with safe_open(path, "pt") as handle:  # read only the head, not the whole encoder
        head = {
            key.removeprefix("classifier."): handle.get_tensor(key)
            for key in handle.keys()
            if key.startswith("classifier.")
        }
    return head if "dense.weight" in head and "output.weight" in head else None


class HFEmotionRecognizer:
    """A Hugging Face wav2vec 2.0-style SER checkpoint, reused as-is.

    Supports the standard transformers classification head and the community mean-pool
    head. Loading fails loudly if any classifier weight is missing, because a randomly
    initialised head would silently produce meaningless emotions.
    """

    def __init__(self, model: str, label_map: LabelMap, device: str = "auto") -> None:
        from transformers import (
            AutoConfig,
            AutoFeatureExtractor,
            AutoModel,
            AutoModelForAudioClassification,
        )

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_name = model
        self.label_map = label_map
        self._extractor = AutoFeatureExtractor.from_pretrained(model)
        config = AutoConfig.from_pretrained(model)
        self._labels = [config.id2label[i] for i in range(config.num_labels)]
        label_map.check_covers(self._labels)

        head_state = _checkpoint_keys(model)
        if head_state is not None:
            self._encoder = AutoModel.from_pretrained(model).to(self.device).eval()
            self._head = MeanPoolHead(config.hidden_size, config.num_labels)
            self._head.load_state_dict(head_state, strict=True)
            self._head.to(self.device).eval()
            self._model = None
        else:
            self._model, info = AutoModelForAudioClassification.from_pretrained(
                model, output_loading_info=True
            )
            missing = [k for k in info["missing_keys"] if "projector" in k or "classifier" in k]
            if missing:
                raise RuntimeError(f"{model}: classifier weights not loaded: {missing}")
            self._model = self._model.to(self.device).eval()

    @torch.no_grad()
    def _logits(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self._model is not None:
            return self._model(**inputs).logits[0]
        frames = self._encoder(inputs["input_values"]).last_hidden_state
        return self._head(frames)[0]

    @torch.no_grad()
    def predict(self, audio: np.ndarray) -> EmotionReading:
        start = time.perf_counter()
        inputs = self._extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        probabilities = torch.softmax(self._logits(inputs).float(), dim=-1).cpu()
        native = {label: float(p) for label, p in zip(self._labels, probabilities, strict=True)}
        scores = self.label_map.apply(native)
        tone, confidence = top_tone(scores)
        latency = int(round((time.perf_counter() - start) * 1000))
        return EmotionReading(native, scores, tone, confidence, latency, self.model_name)

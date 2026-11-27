"""LoRA fine-tuning of a compact language model with a three-way classification head.

Model selection uses the validation split only. After training, predictions are written
for validation and test so evaluation never needs to retrain; the test split plays no
part in choosing the checkpoint.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import peft.tuners.lora.torchao as _peft_torchao
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from research.policy.config import TrainConfig
from research.policy.metrics import Prediction, decision_metrics
from research.policy.dropout import fallback_actions, hide_emotion
from research.policy.prompt import ACTIONS, LABEL_IDS, format_context
from research.policy.subsample import subsample_families
from shared.contracts import PolicyExample, Split

# Some hosted images (e.g. Kaggle) ship an old torchao that makes peft raise an ImportError
# while wrapping ordinary linear layers. We never use torchao quantization, so tell peft's
# LoRA dispatcher that torchao is absent.
_peft_torchao.is_torchao_available = lambda: False

ADAPTER_DIR = "adapter"
CONFIG_FILE = "train_config.json"


def load_examples(path: str | Path) -> list[PolicyExample]:
    """Read the JSONL dataset produced by scripts/build_dataset.py."""
    with Path(path).open(encoding="utf-8") as handle:
        return [PolicyExample.model_validate_json(line) for line in handle if line.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def frozen_dtype(config: TrainConfig) -> torch.dtype:
    """Half precision for the frozen base weights on a GPU, full precision on CPU."""
    return torch.float16 if config.fp16 and torch.cuda.is_available() else torch.float32


def _base_model(base_model: str, tokenizer, dtype: torch.dtype) -> torch.nn.Module:
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(ACTIONS),
        id2label={i: action.value for i, action in enumerate(ACTIONS)},
        label2id={action.value: i for i, action in enumerate(ACTIONS)},
        dtype=dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


def _tokenizer(base_model: str):
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_model(config: TrainConfig):
    """Return (peft_model, tokenizer) with LoRA adapters and a trainable score head."""
    tokenizer = _tokenizer(config.base_model)
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
    )
    model = get_peft_model(_base_model(config.base_model, tokenizer, frozen_dtype(config)), lora)
    # Frozen weights may be fp16 to save memory; the trained LoRA and score weights stay
    # in fp32 so mixed-precision training is stable.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return model, tokenizer


def load_config(run_dir: str | Path) -> TrainConfig:
    path = Path(run_dir) / CONFIG_FILE
    return TrainConfig(**json.loads(path.read_text(encoding="utf-8")))


def load_trained(run_dir: str | Path, adapter_name: str = "default"):
    """Load a saved run as (model, tokenizer, config) ready for inference."""
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    tokenizer = _tokenizer(config.base_model)
    model = PeftModel.from_pretrained(
        _base_model(config.base_model, tokenizer, frozen_dtype(config)),
        run_dir / ADAPTER_DIR,
        adapter_name=adapter_name,
    )
    return model, tokenizer, config


def _encode(tokenizer, texts: list[str], max_length: int, device: torch.device):
    batch = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def predict_proba(
    model, tokenizer, texts: list[str], config: TrainConfig, device: torch.device
) -> np.ndarray:
    """Return an (n, 3) array of action probabilities in ACTIONS order."""
    model.eval()
    use_amp = config.fp16 and device.type == "cuda"
    outputs = []
    for start in range(0, len(texts), config.eval_batch_size):
        batch = _encode(
            tokenizer, texts[start : start + config.eval_batch_size], config.max_length, device
        )
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**batch).logits
        outputs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.zeros((0, len(ACTIONS)))


def to_predictions(examples: list[PolicyExample], probabilities: np.ndarray) -> list[Prediction]:
    return [
        Prediction(
            example_id=example.example_id,
            gold=example.action,
            predicted=ACTIONS[int(np.argmax(row))],
            probabilities={action: float(row[i]) for i, action in enumerate(ACTIONS)},
        )
        for example, row in zip(examples, probabilities, strict=True)
    ]


def write_predictions(path: Path, predictions: list[Prediction]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in predictions:
            record = {
                "example_id": item.example_id,
                "gold": item.gold.value,
                "predicted": item.predicted.value,
                "probabilities": {action.value: p for action, p in item.probabilities.items()},
            }
            handle.write(json.dumps(record) + "\n")


def measure_latency(
    model, tokenizer, texts: list[str], config: TrainConfig, device: torch.device
) -> dict[str, float]:
    """Single-utterance policy latency (batch of one), as in the live agent."""
    single = TrainConfig(**(config.to_dict() | {"eval_batch_size": 1}))
    if not texts:
        return {}
    predict_proba(model, tokenizer, texts[:3], single, device)  # warm-up
    timings = []
    for text in texts:
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        predict_proba(model, tokenizer, [text], single, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    return {
        "samples": len(timings),
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "max_ms": float(np.max(timings)),
    }


def train(
    config: TrainConfig,
    data_path: str | Path,
    out_dir: str | Path,
    limit: int | None = None,
    log=print,
) -> dict[str, object]:
    """Train, keep the best epoch by validation macro-F1, then predict validation and test.

    `limit` caps each split's size, for quick smoke tests only.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)
    device = pick_device()
    examples = load_examples(data_path)
    by_split = {split: [e for e in examples if e.split == split] for split in Split}
    if limit is not None:
        by_split = {split: rows[:limit] for split, rows in by_split.items()}
    by_split[Split.TRAIN] = subsample_families(
        by_split[Split.TRAIN], config.train_fraction, config.seed
    )
    train_rows, val_rows = by_split[Split.TRAIN], by_split[Split.VALIDATION]
    log(
        f"train: {len(train_rows)} examples, "
        f"{len({row.scenario_family_id for row in train_rows})} families "
        f"(fraction {config.train_fraction})"
    )
    if not train_rows or not val_rows:
        raise ValueError("dataset needs both train and validation examples")

    def texts(rows: list[PolicyExample]) -> list[str]:
        return [format_context(row.context, config.use_emotion) for row in rows]

    train_texts = texts(train_rows)
    train_labels = torch.tensor([LABEL_IDS[row.action] for row in train_rows])
    # Emotion dropout: the text and label each example takes when its reading is hidden.
    fallback = fallback_actions(train_rows)
    hidden_texts = [
        format_context(hide_emotion(row.context), config.use_emotion) for row in train_rows
    ]
    hidden_labels = torch.tensor([LABEL_IDS[fallback[row.pair_id]] for row in train_rows])

    model, tokenizer = build_model(config)
    model.to(device)
    trainable, total = model.get_nb_trainable_parameters()
    log(f"device={device} trainable={trainable:,} of {total:,} parameters")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = -(
        -len(train_rows) // (config.batch_size * config.gradient_accumulation_steps)
    )
    total_steps = steps_per_epoch * config.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * config.warmup_ratio), total_steps
    )
    use_amp = config.fp16 and device.type == "cuda"
    class_weights = (
        torch.tensor(config.class_weights, dtype=torch.float32, device=device)
        if config.class_weights
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(config.seed)

    history: list[dict[str, float]] = []
    best_f1 = -1.0
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(train_rows), generator=generator).tolist()
        # Drawn only when enabled, so runs without dropout keep their exact shuffles.
        hide = (
            (torch.rand(len(train_rows), generator=generator) < config.emotion_dropout).tolist()
            if config.emotion_dropout
            else [False] * len(train_rows)
        )
        if config.emotion_dropout:
            log(f"epoch {epoch}: emotion hidden on {sum(hide)} of {len(hide)} examples")
        running, batches = 0.0, 0
        optimizer.zero_grad()
        for step, start in enumerate(range(0, len(order), config.batch_size), start=1):
            index = order[start : start + config.batch_size]
            batch_texts = [hidden_texts[i] if hide[i] else train_texts[i] for i in index]
            batch = _encode(tokenizer, batch_texts, config.max_length, device)
            labels = torch.stack(
                [hidden_labels[i] if hide[i] else train_labels[i] for i in index]
            ).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=class_weights)
            scaler.scale(loss / config.gradient_accumulation_steps).backward()
            if step % config.gradient_accumulation_steps == 0 or start + config.batch_size >= len(
                order
            ):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            running += loss.item()
            batches += 1
            if step % 20 == 0:
                log(f"epoch {epoch} step {step} loss {running / batches:.4f}")

        val_predictions = to_predictions(
            val_rows, predict_proba(model, tokenizer, texts(val_rows), config, device)
        )
        metrics = decision_metrics(val_predictions)
        record = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
        }
        history.append(record)
        log(f"epoch {epoch} done: {record}")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            model.save_pretrained(out_dir / ADAPTER_DIR)
            log(f"saved best adapter (val macro-F1 {best_f1:.4f})")

    (out_dir / CONFIG_FILE).write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    tokenizer.save_pretrained(out_dir / ADAPTER_DIR)

    # Reload the best epoch, then predict the frozen validation and test splits.
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model, tokenizer, _ = load_trained(out_dir)
    model.to(device)
    summary: dict[str, object] = {
        "history": history,
        "best_val_macro_f1": best_f1,
        "train_examples": len(train_rows),
        "train_families": len({row.scenario_family_id for row in train_rows}),
    }
    for split in (Split.VALIDATION, Split.TEST):
        rows = by_split[split]
        if not rows:
            continue
        predictions = to_predictions(
            rows, predict_proba(model, tokenizer, texts(rows), config, device)
        )
        write_predictions(out_dir / f"predictions_{split.value}.jsonl", predictions)
        summary[split.value] = decision_metrics(predictions)
    sample = texts(by_split[Split.TEST] or val_rows)[:100]
    summary["latency"] = measure_latency(model, tokenizer, sample, config, device)
    summary["device"] = str(device) if device.type == "cpu" else torch.cuda.get_device_name(0)
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

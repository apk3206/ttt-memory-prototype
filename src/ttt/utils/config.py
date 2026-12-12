"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_layers: int = 8
    num_heads: int = 8
    max_seq_len: int = 512
    pos_encoding: str = "rope"  # rope | sincos
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.1
    mixer: str = "attn"  # attn | ttt_linear | ngram_ttt_hybrid
    ttt_mini_batch: int = 16
    ttt_base_lr: float = 1.0
    ttt_selective: bool = False  # False = Vanilla TTT-Linear; True = Gensim selective-write ablation
    keep_prior_path: str | None = None
    ngram_order: int = 2
    ngram_smoothing: float = 0.1
    ngram_backoff: str = "none"
    ngram_table_path: str | None = None
    tokenizer_hash: str | None = None
    allow_uniform_ngram_fallback: bool = False


@dataclass
class TrainConfig:
    seq_len: int = 256
    batch_size: int = 2
    grad_accum: int = 2
    epochs: int = 10
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_ratio: float = 0.03
    grad_clip: float = 1.0
    optimizer: str = "adamw"  # adamw | adam
    eval_batches: int = 64
    seed: int = 42
    amp: str = "auto"  # auto | fp16 | bf16 | off
    num_workers: int = 0


@dataclass
class DataConfig:
    train_path: str = "prototype/data/tinystories-v2/train.npy"
    val_path: str = "prototype/data/tinystories-v2/validation.npy"
    tokenizer_path: str = "prototype/data/tokenizer/tokenizer.json"


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    out_dir: str = "checkpoints/baseline_attn_30m"


def _merge_dataclass(dc_cls, base_obj, raw: dict[str, Any]):
    valid = {f.name for f in fields(dc_cls)}
    kwargs = {f.name: getattr(base_obj, f.name) for f in fields(dc_cls)}
    for k, v in raw.items():
        if k not in valid:
            raise ValueError(f"Unknown config key {k!r} for {dc_cls.__name__}")
        if k == "betas" and isinstance(v, list):
            v = (float(v[0]), float(v[1]))
        kwargs[k] = v
    return dc_cls(**kwargs)


def load_config(path: str | Path, override_path: str | Path | None = None) -> ExperimentConfig:
    """Load an ExperimentConfig YAML file, optionally merging a hardware override YAML."""
    cfg = ExperimentConfig()
    for p in (path, override_path):
        if p is None:
            continue
        raw = yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {}
        if "model" in raw:
            cfg.model = _merge_dataclass(ModelConfig, cfg.model, raw["model"])
        if "train" in raw:
            cfg.train = _merge_dataclass(TrainConfig, cfg.train, raw["train"])
        if "data" in raw:
            cfg.data = _merge_dataclass(DataConfig, cfg.data, raw["data"])
        if "out_dir" in raw:
            cfg.out_dir = str(raw["out_dir"])
    return cfg

"""Общий конфиг по умолчанию (объединяется с GAN-специфичным)."""

from __future__ import annotations

from typing import Any


def get_default_config() -> dict[str, Any]:
    """Базовые гиперпараметры для всех GAN."""
    return {
        "seed": 42,
        "batch_size": 128,
        "lr": 0.0002,
        "beta1": 0.5,
        "beta2": 0.999,
        "num_epochs": 50,
        "patience": 15,
        "scheduler_patience": 5,
        "results_dir": "results",
        "data_root": "data",
        "dataset": "mnist",
        "num_workers": 2,
        "grad_clip": 1.0,
    }

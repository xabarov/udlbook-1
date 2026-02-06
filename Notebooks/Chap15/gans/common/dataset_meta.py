"""Метаданные датасетов: image_size, channels, n_classes для архитектур G/D."""

from __future__ import annotations

from typing import Any

# dataset_name -> (image_size, channels, n_classes)
DATASET_META: dict[str, tuple[int, int, int]] = {
    "mnist": (28, 1, 10),
    "fashion_mnist": (28, 1, 10),
    "cifar10": (32, 3, 10),
    "celeba": (64, 3, 10),
}


def apply_dataset_meta(config: dict[str, Any]) -> None:
    """Заполняет config['image_size'], config['channels'], config['n_classes'] по config['dataset']."""
    name = config.get("dataset", "mnist")
    if name not in DATASET_META:
        raise ValueError(
            f"Unknown dataset: {name}. Available: {list(DATASET_META.keys())}"
        )
    size, ch, n_cls = DATASET_META[name]
    config["image_size"] = size
    config["channels"] = ch
    config["n_classes"] = n_cls

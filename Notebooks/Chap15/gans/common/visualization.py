"""Общие хелперы визуализации: сетка изображений, графики потерь."""

from __future__ import annotations

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid, save_image


def save_grid(
    images: torch.Tensor,
    path: str,
    nrow: int = 10,
    normalize: bool = True,
    value_range: tuple[float, float] = (-1, 1),
) -> None:
    """Сохранить тензор изображений в виде сетки."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    grid = make_grid(
        images.cpu(), nrow=nrow, normalize=normalize, value_range=value_range
    )
    save_image(grid, path)


def plot_history(
    history: dict[str, list[float]],
    save_path: str,
    metric_keys: list[str] | None = None,
) -> None:
    """Построить графики потерь/метрик и сохранить."""
    if not history:
        return
    keys = metric_keys or list(history.keys())
    n = len(keys)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, key in zip(axes, keys):
        if key not in history or not history[key]:
            continue
        ax.plot(history[key])
        ax.set_xlabel("Эпоха")
        ax.set_ylabel(key)
        ax.set_title(key)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close()

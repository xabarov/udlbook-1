"""Универсальное сохранение/загрузка чекпоинтов (формат с gan_name)."""

from __future__ import annotations

from typing import Any, Callable

import torch


def save_checkpoint(
    gan_name: str,
    G: torch.nn.Module,
    D: torch.nn.Module,
    opt_G: torch.optim.Optimizer,
    opt_D: torch.optim.Optimizer,
    config: dict[str, Any],
    history: dict[str, list[float]],
    epoch: int,
    path: str,
) -> None:
    """Сохранить чекпоинт в универсальном формате."""
    torch.save(
        {
            "gan_name": gan_name,
            "epoch": epoch,
            "G_state_dict": G.state_dict(),
            "D_state_dict": D.state_dict(),
            "opt_G_state_dict": opt_G.state_dict(),
            "opt_D_state_dict": opt_D.state_dict(),
            "config": config,
            "history": history,
        },
        path,
    )


def load_checkpoint(
    path: str,
    device: torch.device,
    build_models_fn: Callable[..., tuple[Any, Any, Any, Any]],
) -> dict[str, Any]:
    """
    Загрузить чекпоинт. build_models_fn(config, device) -> (G, D, opt_G, opt_D).
    Возвращает словарь: G, D, opt_G, opt_D, config, history, epoch.
    """
    try:
        data = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        data = torch.load(path, map_location=device)
    config = data["config"]
    G, D, opt_G, opt_D = build_models_fn(config, device)
    G.load_state_dict(data["G_state_dict"])
    D.load_state_dict(data["D_state_dict"])
    if "opt_G_state_dict" in data:
        opt_G.load_state_dict(data["opt_G_state_dict"])
    if "opt_D_state_dict" in data:
        opt_D.load_state_dict(data["opt_D_state_dict"])
    default_history: dict[str, list] = {"D_loss": [], "G_loss": []}
    for k in data.get("history", default_history):
        default_history.setdefault(k, [])
    history = data.get("history", default_history)
    return {
        "G": G,
        "D": D,
        "opt_G": opt_G,
        "opt_D": opt_D,
        "config": config,
        "history": history,
        "epoch": data.get("epoch", 0),
    }

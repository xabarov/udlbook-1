"""Общий цикл обучения: эпохи, чекпоинты, ранняя остановка, LR scheduler."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.optim as optim
from gans.common.checkpoint import load_checkpoint, save_checkpoint
from gans.common.config import get_default_config
from gans.common.data import get_data_loader
from gans.common.dataset_meta import apply_dataset_meta
from gans.common.logging_utils import set_seed, setup_logging
from gans.common.visualization import plot_history


class EarlyStopping:
    """Ранняя остановка по метрике (чем выше — тем лучше)."""

    def __init__(self, patience: int = 15, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_value: float | None = None

    def __call__(self, value: float) -> bool:
        """Возвращает True, если нужно остановиться."""
        if self.best_value is None:
            self.best_value = value
            return False
        if value > self.best_value + self.min_delta:
            self.best_value = value
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def run_training(gan_name: str, args: Any, device: torch.device) -> None:
    """
    Общий цикл обучения. Модуль GAN берётся из GAN_REGISTRY[gan_name].
    Должен предоставлять: get_config, build_models, train_epoch, visualize (опц.).
    """
    from gans.models import GAN_REGISTRY

    if gan_name not in GAN_REGISTRY:
        raise ValueError(
            f"Unknown GAN: {gan_name}. Available: {list(GAN_REGISTRY.keys())}"
        )
    module = GAN_REGISTRY[gan_name]
    get_config = module.get_config
    build_models = module.build_models
    train_epoch_fn = module.train_epoch
    visualize_fn = getattr(module, "visualize", None)

    base_config = get_default_config()
    gan_config = get_config()
    config = {**base_config, **gan_config}

    if args.epochs is not None:
        config["num_epochs"] = args.epochs
    if getattr(args, "batch_size", None) is not None:
        config["batch_size"] = args.batch_size
    if getattr(args, "lr", None) is not None:
        config["lr"] = args.lr
    if getattr(args, "seed", None) is not None:
        config["seed"] = args.seed
    if getattr(args, "results_dir", None):
        config["results_dir"] = args.results_dir
    if getattr(args, "dataset", None) is not None:
        config["dataset"] = args.dataset
    if getattr(args, "data_root", None) is not None:
        config["data_root"] = args.data_root
    if getattr(args, "num_workers", None) is not None:
        config["num_workers"] = args.num_workers

    apply_dataset_meta(config)

    # Подпапка по имени GAN, чтобы запуски разных моделей не перетирали друг друга
    _base_rd = config["results_dir"].rstrip(os.sep)
    if not _base_rd.endswith(gan_name):
        config["results_dir"] = os.path.join(config["results_dir"], gan_name)
    results_dir = config["results_dir"]
    os.makedirs(os.path.join(results_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "gifs"), exist_ok=True)
    setup_logging(results_dir)
    log = logging.getLogger()

    log.info("Устройство: %s", device)
    log.info("PyTorch: %s", torch.__version__)
    set_seed(config["seed"])

    train_loader = get_data_loader(config)
    log.info("Датасет: %s", config.get("dataset", "mnist"))
    log.info(
        "Загружено %d примеров, батчей на эпоху: %d",
        len(train_loader.dataset),
        len(train_loader),
    )

    if getattr(args, "resume", None):
        ckpt = load_checkpoint(args.resume, device, build_models)
        G, D = ckpt["G"], ckpt["D"]
        opt_G, opt_D = ckpt["opt_G"], ckpt["opt_D"]
        config = ckpt["config"]
        if args.epochs is not None:
            config["num_epochs"] = args.epochs
        if getattr(args, "batch_size", None) is not None:
            config["batch_size"] = args.batch_size
        if getattr(args, "lr", None) is not None:
            config["lr"] = args.lr
        if getattr(args, "results_dir", None):
            config["results_dir"] = args.results_dir
        if getattr(args, "dataset", None) is not None:
            config["dataset"] = args.dataset
        if getattr(args, "data_root", None) is not None:
            config["data_root"] = args.data_root
        if getattr(args, "num_workers", None) is not None:
            config["num_workers"] = args.num_workers
        apply_dataset_meta(config)
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        log.info("Возобновление с эпохи %d", start_epoch)
    else:
        G, D, opt_G, opt_D = build_models(config, device)
        history = {k: [] for k in ["D_loss", "G_loss"]}
        start_epoch = 1
        log.info(
            "Генератор параметров: %s", f"{sum(p.numel() for p in G.parameters()):,}"
        )
        log.info(
            "Дискриминатор параметров: %s",
            f"{sum(p.numel() for p in D.parameters()):,}",
        )

    # При resume config["results_dir"] мог перезаписаться из args — снова добавить gan_name при необходимости
    _base_rd = config["results_dir"].rstrip(os.sep)
    if not _base_rd.endswith(gan_name):
        config["results_dir"] = os.path.join(config["results_dir"], gan_name)
    results_dir = config["results_dir"]
    scheduler_G = optim.lr_scheduler.ReduceLROnPlateau(
        opt_G,
        mode="min",
        factor=0.5,
        patience=config.get("scheduler_patience", 5),
    )
    scheduler_D = optim.lr_scheduler.ReduceLROnPlateau(
        opt_D,
        mode="min",
        factor=0.5,
        patience=config.get("scheduler_patience", 5),
    )
    early_stop_metric = config.get("early_stop_metric")
    early_stopping = None
    if not getattr(args, "no_early_stop", False) and early_stop_metric:
        early_stopping = EarlyStopping(patience=config.get("patience", 15))

    if visualize_fn is not None:
        visualize_fn(G, D, config, device, results_dir, 0)
        log.info("Начальные сэмплы сохранены в %s/images/", results_dir)

    for epoch in range(start_epoch, config["num_epochs"] + 1):
        log.info("Эпоха %d/%d", epoch, config["num_epochs"])
        metrics = train_epoch_fn(
            G, D, train_loader, opt_G, opt_D, config, device, epoch
        )
        for k, v in metrics.items():
            history.setdefault(k, []).append(v)

        scheduler_G.step(metrics["G_loss"])
        scheduler_D.step(metrics["D_loss"])

        log.info("  D_loss: %.4f  G_loss: %.4f", metrics["D_loss"], metrics["G_loss"])
        for k, v in metrics.items():
            if k not in ("D_loss", "G_loss"):
                log.info("  %s: %s", k, v)

        if visualize_fn is not None and (epoch % 5 == 0 or epoch == 1):
            visualize_fn(G, D, config, device, results_dir, epoch)
            log.info("  Сэмплы: %s/images/epoch_%03d.png", results_dir, epoch)

        if epoch % 10 == 0:
            path = os.path.join(results_dir, "models", f"{gan_name}_epoch_{epoch}.pth")
            save_checkpoint(gan_name, G, D, opt_G, opt_D, config, history, epoch, path)
            log.info("  Чекпоинт: %s", path)

        if (
            early_stopping is not None
            and early_stop_metric
            and early_stop_metric in metrics
        ):
            if early_stopping(metrics[early_stop_metric]):
                log.info(
                    "Ранняя остановка на эпохе %d (нет улучшения %s)",
                    epoch,
                    early_stop_metric,
                )
                break

    log.info("Визуализация результатов")
    plot_keys = [k for k in history if history[k]]
    if plot_keys:
        plot_history(
            history,
            os.path.join(results_dir, "training_history.png"),
            metric_keys=plot_keys[:5],
        )
    if visualize_fn is not None:
        last_epoch = len(history.get("G_loss", []))
        visualize_fn(G, D, config, device, results_dir, last_epoch)
    visualize_final = getattr(module, "visualize_final", None)
    if visualize_final is not None:
        visualize_final(G, D, config, device, results_dir)

    path_final = os.path.join(results_dir, "models", f"{gan_name}_final.pth")
    save_checkpoint(
        gan_name,
        G,
        D,
        opt_G,
        opt_D,
        config,
        history,
        len(history.get("G_loss", [])),
        path_final,
    )
    log.info("Обучение завершено. Финальная модель: %s", path_final)
    if history.get("G_loss"):
        log.info(
            "  G_loss: %.4f  D_loss: %.4f", history["G_loss"][-1], history["D_loss"][-1]
        )
    log.info("Результаты: %s (images/, models/, train.log)", results_dir)

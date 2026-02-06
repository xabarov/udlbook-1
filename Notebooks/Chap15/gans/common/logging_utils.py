"""Воспроизводимость и логирование."""

from __future__ import annotations

import logging
import os

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Воспроизводимость результатов."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def setup_logging(results_dir: str, log_file: str = "train.log") -> None:
    """Логи в консоль и в файл."""
    log_path = os.path.join(results_dir, log_file)
    os.makedirs(results_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )

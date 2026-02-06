"""
CLI для обучения GAN: --gan dcgan|wgan|acgan|cgan|infogan|stylegan|cyclegan.
Запуск из Notebooks/Chap15: python -m gans.train --gan infogan [опции]
"""

from __future__ import annotations

import argparse
import sys
import warnings

import torch

warnings.filterwarnings("ignore")

# Устройство
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args() -> argparse.Namespace:
    """Парсинг аргументов CLI."""
    from gans.models import GAN_REGISTRY

    parser = argparse.ArgumentParser(description="Обучение GAN на MNIST (и др.)")
    parser.add_argument(
        "--gan",
        type=str,
        required=True,
        choices=list(GAN_REGISTRY.keys()),
        help="Тип GAN для обучения",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Число эпох",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Размер батча",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="PATH",
        help="Путь к чекпоинту для возобновления",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Папка для результатов и логов",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        help="Отключить раннюю остановку",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["mnist", "fashion_mnist", "cifar10", "celeba"],
        help="Датасет для обучения (по умолчанию mnist)",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Корень каталога данных (переопределяет config)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Число воркеров DataLoader (0 для отладки)",
    )
    return parser.parse_args()


def main() -> int:
    """Точка входа: выбор GAN и запуск общего цикла."""
    args = parse_args()
    from gans.common.training_loop import run_training

    run_training(args.gan, args, DEVICE)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Загрузка датасетов (MNIST, Fashion-MNIST, CIFAR-10, CelebA и др.) и общий DataLoader."""

from __future__ import annotations

import os
from typing import Any

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def _default_transform_28x28():
    """Общий transform для 28x28 градаций серого: ToTensor + Normalize [-1, 1]."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )


def _transform_rgb(size: int):
    """Transform для RGB: Resize (если size != исходному), ToTensor, Normalize [-1, 1]."""
    comp = [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    if size != 32 and size != 64:
        comp.insert(0, transforms.Resize((size, size)))
    return transforms.Compose(comp)


def _transform_celeba(size: int = 64):
    """Transform для CelebA: Resize, CenterCrop до size x size, ToTensor, Normalize."""
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )


def get_data_loader(config: dict[str, Any], data_root: str | None = None) -> DataLoader:
    """DataLoader по config['dataset']. data_root переопределяет config['data_root'].
    Ожидает, что apply_dataset_meta(config) уже вызван (image_size, channels, n_classes заданы).
    """
    root = data_root or config.get("data_root", "data")
    if not os.path.isabs(root):
        _here = os.path.dirname(os.path.abspath(__file__))
        _repo_root = os.path.abspath(os.path.join(_here, "..", "..", "..", ".."))
        root = os.path.join(_repo_root, root)

    dataset_name = config.get("dataset", "mnist")

    if dataset_name == "mnist":
        transform = _default_transform_28x28()
        train_dataset = torchvision.datasets.MNIST(
            root, train=True, download=True, transform=transform
        )
    elif dataset_name == "fashion_mnist":
        transform = _default_transform_28x28()
        train_dataset = torchvision.datasets.FashionMNIST(
            root, train=True, download=True, transform=transform
        )
    elif dataset_name == "cifar10":
        transform = _transform_rgb(config.get("image_size", 32))
        train_dataset = torchvision.datasets.CIFAR10(
            root, train=True, download=True, transform=transform
        )
    elif dataset_name == "celeba":
        size = config.get("image_size", 64)
        transform = _transform_celeba(size)
        train_dataset = torchvision.datasets.CelebA(
            root, split="train", target_type="attr", download=True, transform=transform
        )
    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Use 'mnist', 'fashion_mnist', 'cifar10', or 'celeba'."
        )

    num_workers = config.get("num_workers", 2)
    return DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

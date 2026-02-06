"""
CycleGAN: два домена A и B. G_AB (A->B), G_BA (B->A); D_A, D_B.
Один train_loader: два батча за шаг (real_A, real_B) из одного датасета для учебного демо.
Loss: GAN + cycle consistency L1.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from gans.common.visualization import save_grid
from gans.common.weights import init_weights


def get_config() -> dict[str, Any]:
    """Специфичные для CycleGAN гиперпараметры."""
    return {
        "lambda_cycle": 10.0,
        "lambda_id": 0.0,
    }


class _ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _Generator(nn.Module):
    """Encoder-decoder с residual блоками: image_size x image_size x channels -> то же."""

    def __init__(self, image_size: int = 28, channels: int = 1) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(channels, 64, 4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(True),
        )
        self.res = nn.Sequential(_ResBlock(128), _ResBlock(128))
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc(x)
        x = self.res(x)
        return self.dec(x)


class _Discriminator(nn.Module):
    """PatchGAN-style: image_size x image_size x channels -> скаляр (реальность)."""

    def __init__(self, image_size: int = 28, channels: int = 1) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class Generator(nn.Module):
    """Контейнер G_AB и G_BA для совместимости с контрактом (G, D, opt_G, opt_D)."""

    def __init__(self, image_size: int = 28, channels: int = 1) -> None:
        super().__init__()
        self.G_AB = _Generator(image_size=image_size, channels=channels)
        self.G_BA = _Generator(image_size=image_size, channels=channels)

    def forward(self, x: torch.Tensor, ab: bool = True) -> torch.Tensor:
        return self.G_AB(x) if ab else self.G_BA(x)


class Discriminator(nn.Module):
    """Контейнер D_A и D_B."""

    def __init__(self, image_size: int = 28, channels: int = 1) -> None:
        super().__init__()
        self.D_A = _Discriminator(image_size=image_size, channels=channels)
        self.D_B = _Discriminator(image_size=image_size, channels=channels)

    def forward(self, x: torch.Tensor, for_a: bool = True) -> torch.Tensor:
        return self.D_A(x) if for_a else self.D_B(x)


def build_models(
    config: dict[str, Any], device: torch.device
) -> tuple[Generator, Discriminator, optim.Adam, optim.Adam]:
    """Создание G (G_AB, G_BA), D (D_A, D_B), opt_G (общий для обоих G), opt_D (общий для обоих D)."""
    image_size = config.get("image_size", 28)
    channels = config.get("channels", 1)
    G = Generator(image_size=image_size, channels=channels).to(device)
    D = Discriminator(image_size=image_size, channels=channels).to(device)
    G.apply(init_weights)
    D.apply(init_weights)
    opt_G = optim.Adam(
        list(G.G_AB.parameters()) + list(G.G_BA.parameters()),
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
    )
    opt_D = optim.Adam(
        list(D.D_A.parameters()) + list(D.D_B.parameters()),
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
    )
    return G, D, opt_G, opt_D


def train_epoch(
    G: Generator,
    D: Discriminator,
    train_loader: DataLoader,
    opt_G: optim.Adam,
    opt_D: optim.Adam,
    config: dict[str, Any],
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    """Одна эпоха: пары батчей (real_A, real_B), GAN loss + cycle consistency."""
    G.train()
    D.train()
    lambda_cycle = config.get("lambda_cycle", 10.0)
    losses_D: list[float] = []
    losses_G: list[float] = []

    it = iter(train_loader)
    pbar = tqdm(desc=f"Epoch {epoch}", leave=False)
    first_batch = True

    while True:
        try:
            real_A, _ = next(it)
        except StopIteration:
            break
        try:
            real_B, _ = next(it)
        except StopIteration:
            it = iter(train_loader)
            real_B, _ = next(it)
        real_A = real_A.to(device)
        real_B = real_B.to(device)
        if first_batch:
            visualize._sample = real_A[:16].detach()
            first_batch = False
        batch_size = real_A.size(0)

        # D step
        opt_D.zero_grad()
        fake_B = G.G_AB(real_A).detach()
        fake_A = G.G_BA(real_B).detach()
        loss_D_B = (
            (D.D_B(real_B) - 1).pow(2).mean() + (D.D_B(fake_B) + 1).pow(2).mean()
        ) * 0.5
        loss_D_A = (
            (D.D_A(real_A) - 1).pow(2).mean() + (D.D_A(fake_A) + 1).pow(2).mean()
        ) * 0.5
        d_loss = loss_D_A + loss_D_B
        d_loss.backward()
        opt_D.step()
        losses_D.append(d_loss.item())

        # G step
        opt_G.zero_grad()
        fake_B = G.G_AB(real_A)
        fake_A = G.G_BA(real_B)
        cycle_A = G.G_BA(fake_B)
        cycle_B = G.G_AB(fake_A)
        g_gan_B = (D.D_B(fake_B) - 1).pow(2).mean()
        g_gan_A = (D.D_A(fake_A) - 1).pow(2).mean()
        cycle_loss = (
            (cycle_A - real_A).abs().mean() + (cycle_B - real_B).abs().mean()
        )
        g_loss = g_gan_A + g_gan_B + lambda_cycle * cycle_loss
        g_loss.backward()
        opt_G.step()
        losses_G.append(g_loss.item())

        pbar.update(1)
        pbar.set_postfix(
            D_loss=f"{np.mean(losses_D[-10:]):.4f}",
            G_loss=f"{np.mean(losses_G[-10:]):.4f}",
        )

    pbar.close()
    return {
        "D_loss": float(np.mean(losses_D)) if losses_D else 0.0,
        "G_loss": float(np.mean(losses_G)) if losses_G else 0.0,
    }


def _generate_samples(
    G: Generator,
    epoch: int,
    device: torch.device,
    results_dir: str,
    real_sample: torch.Tensor,
    nrow: int = 8,
) -> None:
    """Сэмплы A->B и B->A (и цикл A->B->A)."""
    G.eval()
    img_dir = os.path.join(results_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    with torch.no_grad():
        real_sample = real_sample.to(device)
        if real_sample.size(0) > 16:
            real_sample = real_sample[:16]
        fake_B = G.G_AB(real_sample).cpu()
        fake_A = G.G_BA(fake_B).cpu()
        grid = torch.cat([real_sample.cpu(), fake_B, fake_A], dim=0)
        path = os.path.join(img_dir, f"epoch_{epoch:03d}.png")
        save_grid(grid, path, nrow=nrow)
    G.train()


def visualize(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
    epoch: int,
) -> None:
    """Визуализация: нужен сэмпл real; берём из train_loader при первом вызове."""
    sample = getattr(visualize, "_sample", None)
    if sample is None:
        return
    _generate_samples(G, epoch, device, results_dir, sample)


def visualize_final(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
) -> None:
    sample = getattr(visualize, "_sample", None)
    if sample is not None:
        _generate_samples(G, 999, device, results_dir, sample)


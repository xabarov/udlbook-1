"""
Conditional GAN (cGAN): G(z, c) -> x; D(x, c) -> P(real pair).
Условие c — метка класса (one-hot); конкатенация c к изображению на входе D.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from gans.common.visualization import save_grid
from gans.common.weights import init_weights


def get_config() -> dict[str, Any]:
    """Специфичные для cGAN гиперпараметры."""
    return {
        "latent_dim": 100,
        "n_classes": 10,
        "label_smooth": 0.1,
    }


def _base_size(image_size: int) -> int:
    return image_size // 4


def _d_flat_size(image_size: int) -> int:
    h = image_size // 8
    return 256 * h * h


class Generator(nn.Module):
    """Генератор: [z, c] -> изображение image_size x image_size x channels."""

    def __init__(
        self,
        latent_dim: int = 100,
        n_classes: int = 10,
        image_size: int = 28,
        channels: int = 1,
    ) -> None:
        super().__init__()
        input_dim = latent_dim + n_classes
        base = _base_size(image_size)
        self.main = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(True),
            nn.Linear(1024, base * base * 128),
            nn.BatchNorm1d(base * base * 128),
            nn.ReLU(True),
            nn.Unflatten(1, (128, base, base)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, c], dim=1)
        return self.main(x)


class Discriminator(nn.Module):
    """Дискриминатор: [x, c] -> P(real pair). c расширяется до пространственных размеров и concat по каналам."""

    def __init__(
        self,
        n_classes: int = 10,
        image_size: int = 28,
        channels: int = 1,
    ) -> None:
        super().__init__()
        self.n_classes = n_classes
        flat = _d_flat_size(image_size)
        self.main = nn.Sequential(
            nn.Conv2d(channels + n_classes, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(flat, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        c_spatial = c.unsqueeze(-1).unsqueeze(-1).expand(
            -1, -1, x.size(2), x.size(3)
        )
        x_in = torch.cat([x, c_spatial], dim=1)
        return self.main(x_in)


def build_models(
    config: dict[str, Any], device: torch.device
) -> tuple[Generator, Discriminator, optim.Adam, optim.Adam]:
    """Создание G, D и оптимизаторов."""
    n_classes = config["n_classes"]
    image_size = config.get("image_size", 28)
    channels = config.get("channels", 1)
    G = Generator(
        config["latent_dim"],
        n_classes,
        image_size=image_size,
        channels=channels,
    ).to(device)
    D = Discriminator(
        n_classes, image_size=image_size, channels=channels
    ).to(device)
    G.apply(init_weights)
    D.apply(init_weights)
    opt_G = optim.Adam(
        G.parameters(),
        lr=config["lr"],
        betas=(config["beta1"], config["beta2"]),
    )
    opt_D = optim.Adam(
        D.parameters(),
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
    """Одна эпоха: D и G с парами (x, c); BCE."""
    G.train()
    D.train()
    n_classes = config["n_classes"]
    label_smooth = config.get("label_smooth", 0.0)
    losses_D: list[float] = []
    losses_G: list[float] = []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

    for batch_idx, (real_imgs, real_labels) in enumerate(pbar):
        batch_size = real_imgs.size(0)
        real_imgs = real_imgs.to(device)
        # CelebA returns (B, 40) attr; use first attr % n_classes as pseudo class
        if real_labels.dim() > 1:
            real_labels = (real_labels[:, 0].long() % n_classes).to(device)
        else:
            real_labels = real_labels.to(device)
        real_c = F.one_hot(real_labels, num_classes=n_classes).float()
        real_target = torch.ones(batch_size, 1, device=device) * (1 - label_smooth)
        fake_target = torch.zeros(batch_size, 1, device=device)

        # D step
        opt_D.zero_grad()
        d_real = D(real_imgs, real_c)
        d_real_loss = F.binary_cross_entropy(d_real, real_target)
        z = torch.randn(batch_size, config["latent_dim"], device=device)
        fake_labels = torch.randint(0, n_classes, (batch_size,), device=device)
        fake_c = F.one_hot(fake_labels, num_classes=n_classes).float()
        fake_imgs = G(z, fake_c).detach()
        d_fake = D(fake_imgs, fake_c)
        d_fake_loss = F.binary_cross_entropy(d_fake, fake_target)
        d_loss = d_real_loss + d_fake_loss
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(D.parameters(), config.get("grad_clip", 1.0))
        opt_D.step()
        losses_D.append(d_loss.item())

        # G step
        opt_G.zero_grad()
        z = torch.randn(batch_size, config["latent_dim"], device=device)
        fake_labels = torch.randint(0, n_classes, (batch_size,), device=device)
        fake_c = F.one_hot(fake_labels, num_classes=n_classes).float()
        fake_imgs = G(z, fake_c)
        g_out = D(fake_imgs, fake_c)
        g_loss = F.binary_cross_entropy(g_out, real_target)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), config.get("grad_clip", 1.0))
        opt_G.step()
        losses_G.append(g_loss.item())

        if batch_idx % 10 == 0:
            pbar.set_postfix(
                D_loss=f"{np.mean(losses_D[-10:]):.4f}",
                G_loss=f"{np.mean(losses_G[-10:]):.4f}",
            )

    return {
        "D_loss": float(np.mean(losses_D)),
        "G_loss": float(np.mean(losses_G)),
    }


def _generate_samples(
    G: Generator,
    epoch: int,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
    n_classes: int = 10,
    n_variations: int = 10,
) -> None:
    """Сэмплы по классам: одна строка на класс."""
    G.eval()
    img_dir = os.path.join(results_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    with torch.no_grad():
        all_imgs = []
        for digit in range(n_classes):
            z = torch.randn(n_variations, config["latent_dim"], device=device)
            c = torch.zeros(n_variations, n_classes, device=device)
            c[:, digit] = 1.0
            imgs = G(z, c).cpu()
            all_imgs.append(imgs)
        grid = torch.cat(all_imgs, dim=0)
        path = os.path.join(img_dir, f"epoch_{epoch:03d}.png")
        save_grid(grid, path, nrow=n_variations)
    G.train()


def visualize(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
    epoch: int,
) -> None:
    _generate_samples(
        G, epoch, config, device, results_dir,
        n_classes=config.get("n_classes", 10),
    )


def visualize_final(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
) -> None:
    _generate_samples(
        G, 999, config, device, results_dir,
        n_classes=config.get("n_classes", 10),
    )

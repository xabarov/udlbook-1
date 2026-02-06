"""
Wasserstein GAN with Gradient Penalty (WGAN-GP).
Критик без сигмоиды; loss D: -E[D(real)] + E[D(fake)] + gp_weight * GP; loss G: -E[D(fake)].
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

from gans.common.losses import gradient_penalty
from gans.common.visualization import save_grid
from gans.common.weights import init_weights


def get_config() -> dict[str, Any]:
    """Специфичные для WGAN-GP гиперпараметры."""
    return {
        "latent_dim": 100,
        "n_critic": 5,
        "gp_weight": 10.0,
    }


def _base_size(image_size: int) -> int:
    return image_size // 4


def _d_flat_size(image_size: int) -> int:
    h = image_size // 8
    return 256 * h * h


class Generator(nn.Module):
    """Генератор: z -> изображение image_size x image_size x channels (как в DCGAN)."""

    def __init__(
        self,
        latent_dim: int = 100,
        image_size: int = 28,
        channels: int = 1,
    ) -> None:
        super().__init__()
        base = _base_size(image_size)
        self.main = nn.Sequential(
            nn.Linear(latent_dim, base * base * 128),
            nn.BatchNorm1d(base * base * 128),
            nn.ReLU(True),
            nn.Unflatten(1, (128, base, base)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.main(z)


class Discriminator(nn.Module):
    """Критик: изображение -> один скаляр (без Sigmoid)."""

    def __init__(self, image_size: int = 28, channels: int = 1) -> None:
        super().__init__()
        flat = _d_flat_size(image_size)
        self.main = nn.Sequential(
            nn.Conv2d(channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(flat, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


def build_models(
    config: dict[str, Any], device: torch.device
) -> tuple[Generator, Discriminator, optim.Adam, optim.Adam]:
    """Создание G, D (критик) и оптимизаторов."""
    image_size = config.get("image_size", 28)
    channels = config.get("channels", 1)
    G = Generator(
        config["latent_dim"], image_size=image_size, channels=channels
    ).to(device)
    D = Discriminator(image_size=image_size, channels=channels).to(device)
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
    """Одна эпоха: n_critic шагов D, один шаг G; WGAN-GP loss."""
    G.train()
    D.train()
    n_critic = config.get("n_critic", 5)
    gp_weight = config.get("gp_weight", 10.0)
    losses_D: list[float] = []
    losses_G: list[float] = []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

    for batch_idx, (real_imgs, _) in enumerate(pbar):
        batch_size = real_imgs.size(0)
        real_imgs = real_imgs.to(device)

        for _ in range(n_critic):
            opt_D.zero_grad()
            d_real = D(real_imgs).mean()
            z = torch.randn(batch_size, config["latent_dim"], device=device)
            fake_imgs = G(z).detach()
            d_fake = D(fake_imgs).mean()
            gp = gradient_penalty(D, real_imgs, fake_imgs, device)
            d_loss = -d_real + d_fake + gp_weight * gp
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                D.parameters(), config.get("grad_clip", 1.0)
            )
            opt_D.step()
            losses_D.append(d_loss.item())

        opt_G.zero_grad()
        z = torch.randn(batch_size, config["latent_dim"], device=device)
        fake_imgs = G(z)
        g_loss = -D(fake_imgs).mean()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            G.parameters(), config.get("grad_clip", 1.0)
        )
        opt_G.step()
        losses_G.append(g_loss.item())

        if batch_idx % 10 == 0:
            pbar.set_postfix(
                D_loss=f"{np.mean(losses_D[-n_critic:]):.4f}",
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
    nrow: int = 10,
    n_samples: int = 64,
) -> None:
    G.eval()
    img_dir = os.path.join(results_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    with torch.no_grad():
        z = torch.randn(n_samples, config["latent_dim"], device=device)
        generated = G(z).cpu()
        path = os.path.join(img_dir, f"epoch_{epoch:03d}.png")
        save_grid(generated, path, nrow=nrow)
    G.train()


def visualize(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
    epoch: int,
) -> None:
    _generate_samples(G, epoch, config, device, results_dir)


def visualize_final(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
) -> None:
    _generate_samples(G, 999, config, device, results_dir, n_samples=64)

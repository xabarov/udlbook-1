"""
StyleGAN (упрощённая учебная версия): mapping network z -> w, один блок синтеза с шумом и стилем.
Выход image_size x image_size x channels (по конфигу датасета).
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
    """Специфичные для StyleGAN гиперпараметры."""
    return {
        "latent_dim": 512,
        "style_dim": 128,
        "n_mlp_layers": 4,
        "label_smooth": 0.0,
    }


def _base_size(image_size: int) -> int:
    return image_size // 4


def _d_flat_size(image_size: int) -> int:
    h = image_size // 8
    return 256 * h * h


class MappingNetwork(nn.Module):
    """z -> w (style vector)."""

    def __init__(
        self,
        latent_dim: int = 512,
        style_dim: int = 128,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        layers = []
        in_dim = latent_dim
        for _ in range(n_layers - 1):
            layers += [
                nn.Linear(in_dim, style_dim),
                nn.LeakyReLU(0.2),
            ]
            in_dim = style_dim
        layers.append(nn.Linear(in_dim, style_dim))
        self.mapping = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mapping(z)


class SynthesisBlock(nn.Module):
    """Упрощённый синтез: learnable base x base + style -> base*2 -> image_size с шумом."""

    def __init__(
        self,
        style_dim: int = 128,
        image_size: int = 28,
        channels: int = 1,
    ) -> None:
        super().__init__()
        base = _base_size(image_size)
        self.const = nn.Parameter(torch.randn(1, 64, base, base) * 0.02)
        self.style_scale = nn.Linear(style_dim, 64)
        self.style_bias = nn.Linear(style_dim, 64)
        self.conv1 = nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1)
        self.noise_scale1 = nn.Parameter(torch.zeros(1))
        self.conv2 = nn.ConvTranspose2d(64, channels, 4, stride=2, padding=1)
        self.noise_scale2 = nn.Parameter(torch.zeros(1))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        B = w.size(0)
        x = self.const.expand(B, -1, -1, -1)
        scale = self.style_scale(w).view(B, 64, 1, 1)
        bias = self.style_bias(w).view(B, 64, 1, 1)
        x = x * (1 + scale) + bias
        noise = torch.randn_like(x, device=x.device) * self.noise_scale1
        x = x + noise
        x = nn.functional.leaky_relu(x, 0.2)
        x = self.conv1(x)
        noise = torch.randn_like(x, device=x.device) * self.noise_scale2
        x = x + noise
        x = nn.functional.leaky_relu(x, 0.2)
        x = self.conv2(x)
        return torch.tanh(x)


class Generator(nn.Module):
    """StyleGAN G: z -> mapping -> w -> synthesis -> image."""

    def __init__(
        self,
        latent_dim: int = 512,
        style_dim: int = 128,
        n_mlp_layers: int = 4,
        image_size: int = 28,
        channels: int = 1,
    ) -> None:
        super().__init__()
        self.mapping = MappingNetwork(latent_dim, style_dim, n_mlp_layers)
        self.synthesis = SynthesisBlock(
            style_dim, image_size=image_size, channels=channels
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        w = self.mapping(z)
        return self.synthesis(w)


class Discriminator(nn.Module):
    """Дискриминатор как в DCGAN (image_size x image_size x channels -> 1)."""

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
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


def build_models(
    config: dict[str, Any], device: torch.device
) -> tuple[Generator, Discriminator, optim.Adam, optim.Adam]:
    """Создание G, D и оптимизаторов."""
    image_size = config.get("image_size", 28)
    channels = config.get("channels", 1)
    G = Generator(
        config["latent_dim"],
        config["style_dim"],
        config.get("n_mlp_layers", 4),
        image_size=image_size,
        channels=channels,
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
    """Одна эпоха: стандартный BCE GAN."""
    G.train()
    D.train()
    latent_dim = config["latent_dim"]
    label_smooth = config.get("label_smooth", 0.0)
    losses_D: list[float] = []
    losses_G: list[float] = []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

    for batch_idx, (real_imgs, _) in enumerate(pbar):
        batch_size = real_imgs.size(0)
        real_imgs = real_imgs.to(device)
        real_target = torch.ones(batch_size, 1, device=device) * (1 - label_smooth)
        fake_target = torch.zeros(batch_size, 1, device=device)

        opt_D.zero_grad()
        d_real = D(real_imgs)
        d_real_loss = nn.functional.binary_cross_entropy(d_real, real_target)
        z = torch.randn(batch_size, latent_dim, device=device)
        fake_imgs = G(z).detach()
        d_fake = D(fake_imgs)
        d_fake_loss = nn.functional.binary_cross_entropy(d_fake, fake_target)
        d_loss = d_real_loss + d_fake_loss
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(D.parameters(), config.get("grad_clip", 1.0))
        opt_D.step()
        losses_D.append(d_loss.item())

        opt_G.zero_grad()
        z = torch.randn(batch_size, latent_dim, device=device)
        fake_imgs = G(z)
        g_out = D(fake_imgs)
        g_loss = nn.functional.binary_cross_entropy(g_out, real_target)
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
    n_samples: int = 64,
    nrow: int = 10,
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
    _generate_samples(G, 999, config, device, results_dir)

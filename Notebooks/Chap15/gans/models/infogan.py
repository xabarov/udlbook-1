"""
InfoGAN: Interpretable Representation Learning by Information Maximizing GAN.
Генератор G(z, c), дискриминатор D(x) с головой real/fake и Q-сетью для оценки c.
"""

from __future__ import annotations

from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_config() -> dict[str, Any]:
    """Специфичные для InfoGAN гиперпараметры."""
    return {
        "latent_dim": 62,
        "n_discrete": 10,
        "n_continuous": 2,
        "lambda_dis": 1.0,
        "lambda_con": 0.1,
        "n_critic": 5,
        "label_smooth": 0.1,
        "early_stop_metric": "Accuracy",
    }


def _base_size(image_size: int) -> int:
    return image_size // 4


def _d_flat_size(image_size: int) -> int:
    h = image_size // 8
    return 256 * h * h


class Generator(nn.Module):
    """Генератор с латентным кодом c."""

    def __init__(
        self,
        latent_dim: int = 62,
        code_dim: int = 12,
        image_size: int = 28,
        channels: int = 1,
    ) -> None:
        super().__init__()
        input_dim = latent_dim + code_dim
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
    """Дискриминатор с Q-сетью для предсказания кода."""

    def __init__(
        self,
        code_dim: int = 12,
        n_discrete: int = 10,
        n_continuous: int = 2,
        image_size: int = 28,
        channels: int = 1,
    ) -> None:
        super().__init__()
        flat = _d_flat_size(image_size)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(0.25),
            nn.Flatten(),
        )
        self.discriminator_head = nn.Sequential(
            nn.Linear(flat, 1), nn.Sigmoid()
        )
        self.q_network = nn.Sequential(
            nn.Linear(flat, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.25),
        )
        self.q_disc_head = nn.Linear(128, n_discrete)
        self.q_cont_mu_head = nn.Linear(128, n_continuous)
        self.q_cont_var_head = nn.Linear(128, n_continuous)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.feature_extractor(x)
        validity = self.discriminator_head(features)
        q_features = self.q_network(features)
        disc_logits = self.q_disc_head(q_features)
        cont_mu = self.q_cont_mu_head(q_features)
        cont_logvar = self.q_cont_var_head(q_features)
        return validity, disc_logits, cont_mu, cont_logvar


def _init_weights(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if "Conv" in classname or "Linear" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def _categorical_info_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, targets)


def _continuous_info_loss(
    mu: torch.Tensor, logvar: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    logvar = torch.clamp(logvar, -20.0, 2.0)
    var = torch.exp(logvar)
    return 0.5 * torch.mean(logvar + (targets - mu) ** 2 / (var + 1e-8))


def _gradient_penalty(
    D: Discriminator,
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    dev: torch.device,
) -> torch.Tensor:
    batch_size = real_images.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1).to(dev)
    interpolated = alpha * real_images + (1 - alpha) * fake_images
    interpolated.requires_grad_(True)
    d_interpolated, _, _, _ = D(interpolated)
    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    return ((gradient_norm - 1) ** 2).mean()


def build_models(
    config: dict[str, Any], device: torch.device
) -> tuple[Generator, Discriminator, optim.Adam, optim.Adam]:
    """Создание G, D и оптимизаторов."""
    code_dim = config["n_discrete"] + config["n_continuous"]
    image_size = config.get("image_size", 28)
    channels = config.get("channels", 1)
    G = Generator(
        config["latent_dim"],
        code_dim,
        image_size=image_size,
        channels=channels,
    ).to(device)
    D = Discriminator(
        code_dim,
        n_discrete=config["n_discrete"],
        n_continuous=config["n_continuous"],
        image_size=image_size,
        channels=channels,
    ).to(device)
    G.apply(_init_weights)
    D.apply(_init_weights)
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
    """Одна эпоха обучения InfoGAN."""
    G.train()
    D.train()
    losses_D: list[float] = []
    losses_G: list[float] = []
    losses_info: list[float] = []
    accuracies: list[float] = []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

    for batch_idx, (real_imgs, real_labels) in enumerate(pbar):
        batch_size = real_imgs.size(0)
        real_imgs = real_imgs.to(device)
        # CelebA returns (B, 40) attr; use first attr % n_discrete as pseudo class
        if real_labels.dim() > 1:
            real_labels = (
                real_labels[:, 0].long().to(device) % config["n_discrete"]
            )
        else:
            real_labels = real_labels.long().to(device)
        real_target = torch.ones(batch_size, 1, device=device) * (
            1 - config["label_smooth"]
        )
        fake_target = torch.zeros(batch_size, 1, device=device)

        for _ in range(config["n_critic"]):
            opt_D.zero_grad()
            real_validity, real_disc_logits, _, _ = D(real_imgs)
            d_real_loss = F.binary_cross_entropy(real_validity, real_target)

            z = torch.randn(batch_size, config["latent_dim"], device=device)
            disc_targets = torch.randint(
                0, config["n_discrete"], (batch_size,), device=device
            )
            disc_codes = F.one_hot(
                disc_targets, num_classes=config["n_discrete"]
            ).float()
            cont_codes = (
                torch.randn(batch_size, config["n_continuous"], device=device) * 0.5
            )
            c = torch.cat([disc_codes, cont_codes], dim=1)
            fake_imgs = G(z, c)
            fake_validity, _, _, _ = D(fake_imgs.detach())
            d_fake_loss = F.binary_cross_entropy(fake_validity, fake_target)

            gp = _gradient_penalty(D, real_imgs, fake_imgs, device)
            info_loss_disc = _categorical_info_loss(
                real_disc_logits, real_labels
            )
            info_loss_real = config["lambda_dis"] * info_loss_disc
            d_loss = d_real_loss + d_fake_loss + 10.0 * gp + 0.1 * info_loss_real
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), config["grad_clip"])
            opt_D.step()
            losses_D.append(d_loss.item())

        opt_G.zero_grad()
        z = torch.randn(batch_size, config["latent_dim"], device=device)
        disc_targets = torch.randint(
            0, config["n_discrete"], (batch_size,), device=device
        )
        disc_codes = F.one_hot(disc_targets, num_classes=config["n_discrete"]).float()
        cont_codes = (
            torch.randn(batch_size, config["n_continuous"], device=device) * 0.5
        )
        c = torch.cat([disc_codes, cont_codes], dim=1)
        fake_imgs = G(z, c)
        fake_validity, fake_disc_logits, fake_cont_mu, fake_cont_logvar = D(fake_imgs)
        g_adv_loss = F.binary_cross_entropy(fake_validity, real_target)
        g_info_disc = _categorical_info_loss(fake_disc_logits, disc_targets)
        g_info_cont = _continuous_info_loss(fake_cont_mu, fake_cont_logvar, cont_codes)
        g_info_loss = (
            config["lambda_dis"] * g_info_disc + config["lambda_con"] * g_info_cont
        )
        g_loss = g_adv_loss + g_info_loss
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), config["grad_clip"])
        opt_G.step()

        losses_G.append(g_loss.item())
        losses_info.append(g_info_loss.item())
        preds = torch.argmax(fake_disc_logits, dim=1)
        accuracies.append((preds == disc_targets).float().mean().item())

        if batch_idx % 10 == 0:
            pbar.set_postfix(
                D_loss=f"{np.mean(losses_D[-10:]):.4f}",
                G_loss=f"{np.mean(losses_G[-10:]):.4f}",
                Info=f"{np.mean(losses_info[-10:]):.4f}",
                Acc=f"{np.mean(accuracies[-10:]) * 100:.1f}%",
            )

    return {
        "D_loss": float(np.mean(losses_D)),
        "G_loss": float(np.mean(losses_G)),
        "Info_loss": float(np.mean(losses_info)),
        "Accuracy": float(np.mean(accuracies)) * 100,
    }


def _generate_fixed_samples(
    G: Generator,
    epoch: int,
    config: dict[str, Any],
    dev: torch.device,
    results_dir: str,
) -> None:
    """Генерация фиксированных сэмплов для визуализации."""
    import os

    G.eval()
    n_samples = 10
    n_variations = 10
    img_dir = os.path.join(results_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    with torch.no_grad():
        fixed_z = torch.randn(n_samples, config["latent_dim"], device=dev)
        fixed_z = fixed_z.repeat(n_variations, 1)
        all_codes = []
        for digit in range(n_samples):
            disc_code = torch.zeros(n_variations, config["n_discrete"], device=dev)
            disc_code[:, digit] = 1
            cont_code = torch.zeros(n_variations, config["n_continuous"], device=dev)
            cont_code[:, 0] = torch.linspace(-2, 2, n_variations, device=dev)
            cont_code[:, 1] = torch.sin(
                torch.linspace(0, 4 * 3.14159265, n_variations, device=dev)
            )
            code = torch.cat([disc_code, cont_code], dim=1)
            all_codes.append(code)
        all_codes = torch.cat(all_codes, dim=0)
        generated = G(fixed_z, all_codes)
        grid = make_grid(
            generated.cpu(),
            nrow=n_variations,
            normalize=True,
            value_range=(-1, 1),
        )
        save_image(grid, os.path.join(img_dir, f"epoch_{epoch:03d}.png"))
    G.train()


def _interpolate_codes(
    G: Generator,
    config: dict[str, Any],
    dev: torch.device,
    results_dir: str,
) -> None:
    import os

    G.eval()
    n_steps = 10
    n_digits = 5
    with torch.no_grad():
        digits = torch.randint(0, 10, (n_digits,), device=dev)
        fig, axes = plt.subplots(n_digits - 1, n_steps, figsize=(15, 8))
        axes = np.atleast_2d(axes)
        for i in range(n_digits - 1):
            z = torch.randn(1, config["latent_dim"], device=dev).repeat(n_steps, 1)
            start_digit = digits[i].item()
            end_digit = digits[i + 1].item()
            alphas = torch.linspace(0, 1, n_steps, device=dev).view(-1, 1)
            start_code = torch.zeros(1, config["n_discrete"], device=dev)
            start_code[0, start_digit] = 1
            end_code = torch.zeros(1, config["n_discrete"], device=dev)
            end_code[0, end_digit] = 1
            disc_codes = (1 - alphas) * start_code + alphas * end_code
            cont_codes = torch.randn(n_steps, config["n_continuous"], device=dev) * 0.5
            codes = torch.cat([disc_codes, cont_codes], dim=1)
            images = G(z, codes).cpu()
            for j in range(n_steps):
                ax = axes[i, j]
                ax.imshow(images[j].squeeze().numpy(), cmap="gray")
                ax.axis("off")
                if i == 0:
                    ax.set_title(f"Step {j+1}")
            axes[i, 0].set_ylabel(f"{start_digit} → {end_digit}", fontsize=12)
    plt.suptitle("Интерполяция между цифрами", fontsize=16)
    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "interpolation.png"),
        dpi=100,
        bbox_inches="tight",
    )
    plt.close()
    G.train()


def _test_generation(
    G: Generator,
    config: dict[str, Any],
    dev: torch.device,
    results_dir: str,
    n_samples: int = 5,
) -> None:
    import os

    G.eval()
    with torch.no_grad():
        fig, axes = plt.subplots(config["n_discrete"], n_samples, figsize=(12, 8))
        for digit in range(config["n_discrete"]):
            for sample in range(n_samples):
                z = torch.randn(1, config["latent_dim"], device=dev)
                disc_code = torch.zeros(1, config["n_discrete"], device=dev)
                disc_code[0, digit] = 1
                cont_code = torch.randn(1, config["n_continuous"], device=dev)
                code = torch.cat([disc_code, cont_code], dim=1)
                img = G(z, code).cpu().squeeze()
                ax = axes[digit, sample]
                ax.imshow(img.numpy(), cmap="gray")
                ax.axis("off")
                if sample == 0:
                    ax.set_ylabel(f"Цифра {digit}", fontsize=10)
        plt.suptitle("Генерация разных цифр с вариациями", fontsize=14)
        plt.tight_layout()
        plt.savefig(
            os.path.join(results_dir, "test_generation.png"),
            dpi=100,
            bbox_inches="tight",
        )
        plt.close()
    G.train()


def visualize(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
    epoch: int,
) -> None:
    """Визуализация: сэмплы по эпохам."""
    _generate_fixed_samples(G, epoch, config, device, results_dir)


def visualize_final(
    G: Generator,
    D: Discriminator,
    config: dict[str, Any],
    device: torch.device,
    results_dir: str,
) -> None:
    """Финальная визуализация: интерполяция и тестовая генерация."""
    _interpolate_codes(G, config, device, results_dir)
    _test_generation(G, config, device, results_dir)

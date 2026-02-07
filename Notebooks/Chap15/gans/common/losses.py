"""Общие функции потерь для GAN (градиентный штраф WGAN-GP и др.)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def gradient_penalty(
    D: nn.Module,
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Градиентный штраф по интерполированным точкам (WGAN-GP).

    Ограничивает критика 1-липшицевостью: штраф (||∇_x D(x)|| - 1)² по точкам
    x = α*real + (1-α)*fake, α ~ U(0,1). Усреднение по батчу.

    D(x) может возвращать один тензор или кортеж (берётся out[0]) — для совместимости
    с моделями, где D имеет несколько голов (AC-GAN, InfoGAN). Подробнее: gans/TUTORIAL.md.
    """
    batch_size = real_images.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1).to(device)
    interpolated = alpha * real_images + (1 - alpha) * fake_images
    interpolated.requires_grad_(True)
    out = D(interpolated)
    d_interpolated = out[0] if isinstance(out, tuple) else out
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

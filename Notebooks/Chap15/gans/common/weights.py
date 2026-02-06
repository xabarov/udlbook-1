"""Инициализация весов для GAN (Conv/Linear/BatchNorm по рекомендациям DCGAN/InfoGAN)."""

from __future__ import annotations

import torch.nn as nn


def init_weights(m: nn.Module) -> None:
    """Инициализация весов: Conv/Linear normal(0, 0.02), BatchNorm normal(1, 0.02)."""
    classname = m.__class__.__name__
    if "Conv" in classname or "Linear" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

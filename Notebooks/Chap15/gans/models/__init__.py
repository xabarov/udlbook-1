"""Регистрация GAN-модулей: контракт get_config, build_models, train_epoch, visualize."""

from gans.models import acgan
from gans.models import cgan
from gans.models import cyclegan
from gans.models import dcgan
from gans.models import infogan
from gans.models import stylegan
from gans.models import wgan

GAN_REGISTRY: dict[str, object] = {
    "acgan": acgan,
    "cgan": cgan,
    "cyclegan": cyclegan,
    "dcgan": dcgan,
    "infogan": infogan,
    "stylegan": stylegan,
    "wgan": wgan,
}

__all__ = ["GAN_REGISTRY"]

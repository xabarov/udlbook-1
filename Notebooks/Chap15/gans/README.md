# GANs: учебные реализации

Пакет с общей инфраструктурой и реализациями GAN для MNIST (и др.).

**Туториал:** [TUTORIAL.md](TUTORIAL.md) — как устроен пакет, с фокусом на нюансы: как работает `common/losses.py` (градиентный штраф WGAN-GP), разница потерь DCGAN vs WGAN, контракт модулей и конфиг.

## Структура

- **common/** — общий конфиг, данные, логирование, цикл обучения, визуализация, чекпоинты.
- **models/** — модули по типам GAN; каждый реализует единый контракт (см. ниже).
- **train.py** — CLI: выбор GAN и общие аргументы.

## Контракт GAN-модуля

Чтобы вариант подключался к общему циклу и CLI, модуль в `models/` должен предоставлять:

| Элемент | Описание |
|--------|----------|
| `get_config()` | Словарь с дефолтами (GAN-специфичные; мержатся с общим конфигом). |
| `build_models(config, device)` | Создаёт G, D, opt_G, opt_D. Возвращает кортеж `(G, D, opt_G, opt_D)`. |
| `train_epoch(G, D, train_loader, opt_G, opt_D, config, device, epoch)` | Одна эпоха; возвращает словарь метрик (минимум `D_loss`, `G_loss`). |
| `visualize(G, D, config, device, results_dir, epoch)` | (Опционально) Сэмплы по эпохам. |
| `visualize_final(G, D, config, device, results_dir)` | (Опционально) Финальная визуализация (интерполяция, тесты). |

Регистрация: в `models/__init__.py` добавить запись в `GAN_REGISTRY`.

## Порядок реализации вариантов

1. **DCGAN** — базовая линия: G(z), D(x), одна голова real/fake.
2. **WGAN-GP** — критика без сигмоиды, градиентный штраф, n_critic шагов D.
3. **cGAN** — условие c в G и в D: D(x, c) → P(real pair).
4. **AC-GAN** — условие только в G; D(x) → real/fake + softmax(class).
5. **InfoGAN** — реализован: G(z, c), D(x) → real/fake + estimate(c).
6. **StyleGAN** — упрощённая учебная версия (mapping + синтез).
7. **CycleGAN** — два домена, два G и два D, cycle consistency.

## Запуск

Из каталога `Notebooks/Chap15` (чтобы пакет `gans` был в пути):

```bash
# через общий CLI (артефакты по умолчанию в results/<gan_name>/: images/, models/, train.log)
python -m gans.train --gan infogan --epochs 50

# другой датасет (28x28, 1 канал)
python -m gans.train --gan dcgan --dataset fashion_mnist --epochs 5

# CIFAR-10 (32×32, 3 канала) или CelebA (64×64, 3 канала)
python -m gans.train --gan dcgan --dataset cifar10 --epochs 10
python -m gans.train --gan stylegan --dataset celeba --epochs 5

# через обёртку InfoGAN
python infogan.py --epochs 50 --no-early-stop
```

Доступные датасеты: `mnist`, `fashion_mnist` (28×28, 1 канал, 10 классов), `cifar10` (32×32, 3 канала, 10 классов), `celeba` (64×64, 3 канала; лица). Конфиг автоматически заполняет `image_size`, `channels`, `n_classes` по имени датасета; все модели G/D параметризованы под любой из этих форматов.

Использовать venv проекта: `../venv/bin/python` или активировать `source ../venv/bin/activate`.

## Линтеры

Из корня репозитория (с активированным venv):

```bash
isort Notebooks/Chap15/gans
black Notebooks/Chap15/gans
pylint Notebooks/Chap15/gans
```

Зависимости: см. `requirements-gan.txt` в этом каталоге.

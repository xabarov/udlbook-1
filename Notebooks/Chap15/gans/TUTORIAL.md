# Туториал: GAN — теория и пакет gans

Большой вложенный туториал по ключевым концепциям GAN и их реализации в пакете `Notebooks/Chap15/gans/`: теория, архитектура пакета, модели и потери, инфраструктура. В каждом разделе — формулы, нюансы и ссылки на код.

Структура разделов:

```mermaid
flowchart TB
  subgraph part1 [1. Основы GAN]
    A1[1.1 Идея и min-max игра]
    A2[1.2 G и D]
    A3[1.3 Loss BCE и градиенты]
  end
  subgraph part2 [2. Архитектура пакета]
    B1[2.1 Цепочка запуска]
    B2[2.2 Контракт и конфиг]
    B3[2.3 common config data]
  end
  subgraph part3 [3. Модели и потери]
    C1[3.1 DCGAN]
    C2[3.2 WGAN-GP]
    C3[3.3 losses gradient penalty]
    C4[3.4 cGAN]
    C5[3.5 AC-GAN]
    C6[3.6 InfoGAN]
    C7[3.7 StyleGAN]
    C8[3.8 CycleGAN]
  end
  subgraph part4 [4. Инфраструктура]
    D1[4.1 Цикл и чекпоинты]
    D2[4.2 Визуализация и логи]
  end
  part1 --> part2
  part2 --> part3
  part3 --> part4
```

---

## 1. Основы GAN

### 1.1 Идея и min-max игра

**Цель:** научить генератор порождать выборку из распределения, неотличимую от реальных данных. Генератор \(G\) и дискриминатор \(D\) играют антагонистическую игру.

- **Генератор** \(G\): по шуму \(z \sim p_z\) выдаёт «поддельное» изображение \(G(z)\). Хотим, чтобы распределение \(p_G\) совпадало с распределением данных \(p_{\text{data}}\).
- **Дискриминатор** \(D\): по изображению \(x\) выдаёт оценку «насколько это похоже на реальное» (часто — вероятность). Цель \(D\) — отличать реальные \(x \sim p_{\text{data}}\) от сгенерированных \(G(z)\).

Классическая формулировка (Goodfellow et al.) — задача в виде **min-max**:

\[
\min_G \max_D \; V(D,G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]
\]

- **max по \(D\):** \(D\) максимизирует \(V\) — хочет давать \(D(x)=1\) на реальных и \(D(G(z))=0\) на фейковых.
- **min по \(G\):** \(G\) минимизирует \(V\) — хочет, чтобы \(D(G(z))\) было близко к 1, т.е. обманывать \(D\).

В равновесии \(D\) не может отличить реальное от сгенерированного, и \(p_G\) приближается к \(p_{\text{data}}\).

### 1.2 G и D

- **\(G(z)\)** — обычно нейросеть: на входе вектор шума \(z\) (например, из \(\mathcal{N}(0,I)\)), на выходе изображение (тензор фиксированного размера). В пакете все генераторы выдают значения в \([-1, 1]\) (Tanh на выходе).
- **\(D(x)\)** — нейросеть: на входе изображение, на выходе один скаляр (в vanilla GAN — вероятность «реальное» после Sigmoid) или несколько выходов (в условных и расширенных моделях).

**Баланс:** если \(D\) слишком сильный, градиенты для \(G\) затухают и генератор почти не учится. Если \(G\) обгоняет, \(D\) перестаёт давать полезный сигнал. Поэтому в продвинутых вариантах (WGAN-GP) дискриминатор обновляют чаще (\(n_{\text{critic}}\) шагов на один шаг генератора) и ограничивают (липшицевость), чтобы градиенты были информативными.

### 1.3 Loss: BCE и градиенты

В **vanilla GAN** на выходе \(D\) стоит Sigmoid; целевые метки: реальные = 1, сгенерированные = 0. Функция потерь — **бинарная кросс-энтропия (BCE)**.

- **Loss для \(D\):** различать реальные и фейковые:
  \[
  \mathcal{L}_D = -\mathbb{E}_{x}[\log D(x)] - \mathbb{E}_{z}[\log(1 - D(G(z)))]
  \]
  На практике: один батч реальных и один батч фейковых; считаем BCE для каждого и суммируем.

- **Loss для \(G\):** заставить \(D\) считать сгенерированные реальными. Минимизируем \(-\mathbb{E}_{z}[\log D(G(z))]\) или, что эквивалентно, \(\mathbb{E}_{z}[\log(1 - D(G(z)))]\). Часто используют первый вариант (лучше градиенты в начале обучения):
  \[
  \mathcal{L}_G = -\mathbb{E}_{z}[\log D(G(z))]
  \]
  То есть цель для \(G\) — «подогнать» \(D(G(z))\) к 1 (в терминах BCE).

**Градиенты:** при обновлении \(D\) подставляем реальные и сгенерированные изображения; сгенерированные считаем через \(G(z)\) **без** обновления весов \(G\) (в коде — `G(z).detach()`). При обновлении \(G\) снова считаем \(G(z)\) **с** графом и делаем backward по \(\mathcal{L}_G\) только по параметрам \(G\).

---

## 2. Архитектура пакета

### 2.1 Цепочка запуска

Запуск из каталога `Notebooks/Chap15`:

```bash
python -m gans.train --gan wgan --dataset mnist --epochs 10
```

Цепочка вызовов:

1. **train.py** — парсит аргументы (`--gan`, `--dataset`, `--epochs`, …), определяет устройство и вызывает `run_training(args.gan, args, device)`.
2. **run_training()** (в `common/training_loop.py`) — по имени GAN достаёт модуль из `GAN_REGISTRY[gan_name]`, мержит конфиг, подставляет метаданные датасета, создаёт DataLoader, строит модели через `build_models(config, device)` и в цикле по эпохам вызывает `train_epoch(...)` и при необходимости `visualize(...)`.
3. Все формулы потерь и порядок шагов D/G **инкапсулированы внутри** `train_epoch` выбранного модуля (например, `wgan.train_epoch`). Общий цикл только собирает метрики и сохраняет чекпоинты.

**Где в коде:** точка входа — [train.py](train.py) `main()`, вызов `run_training` — строки 99–101; выбор модуля из реестра — [training_loop.py](common/training_loop.py) строки 45–55; реестр — [models/__init__.py](models/__init__.py) `GAN_REGISTRY`. Запуск из каталога `Notebooks/Chap15`.

### 2.2 Контракт модуля и конфиг

Каждый GAN в `models/` — отдельный модуль с единым контрактом:

| Элемент | Описание |
|--------|----------|
| `get_config()` | Словарь GAN-специфичных дефолтов (мержится с общим конфигом). |
| `build_models(config, device)` | Создаёт G, D, opt_G, opt_D и возвращает кортеж `(G, D, opt_G, opt_D)`. |
| `train_epoch(G, D, train_loader, opt_G, opt_D, config, device, epoch)` | Одна эпоха обучения; возвращает словарь метрик (минимум `D_loss`, `G_loss`). |
| `visualize(G, D, config, device, results_dir, epoch)` | (Опционально) Сохранение сэмплов по эпохам. |
| `visualize_final(G, D, config, device, results_dir)` | (Опционально) Финальная визуализация. |

**Конфиг:** сначала берётся базовый конфиг из `get_default_config()` ([config.py](common/config.py)), поверх него накладывается `get_config()` выбранного GAN, затем значения из CLI (epochs, dataset, results_dir, …). После этого вызывается `apply_dataset_meta(config)` — в конфиг подставляются `image_size`, `channels`, `n_classes` по имени датасета.

**Где в коде:** слияние конфига — [training_loop.py](common/training_loop.py) строки 57–78; таблица метаданных и применение — [dataset_meta.py](common/dataset_meta.py) `DATASET_META`, `apply_dataset_meta`.

### 2.3 common: config, data, dataset_meta

- **config.py** — `get_default_config()` возвращает общие гиперпараметры: `seed`, `batch_size`, `lr`, `beta1`, `beta2`, `num_epochs`, `results_dir`, `data_root`, `dataset`, `num_workers`, `grad_clip`, `patience`, `scheduler_patience`.
- **dataset_meta.py** — словарь `DATASET_META`: для `mnist`, `fashion_mnist` — (28, 1, 10); для `cifar10` — (32, 3, 10); для `celeba` — (64, 3, 10). `apply_dataset_meta(config)` записывает в `config` ключи `image_size`, `channels`, `n_classes`.
- **data.py** — `get_data_loader(config)` по `config["dataset"]` создаёт нужный torchvision-датасет и DataLoader. Все изображения приводятся к диапазону **[-1, 1]** через `Normalize([0.5], [0.5])` (или три канала для RGB). Путь к данным: относительно корня репозитория, если `data_root` не абсолютный.

**Где в коде:** [config.py](common/config.py) целиком; [dataset_meta.py](common/dataset_meta.py) целиком; [data.py](common/data.py) `get_data_loader` (строки 44–91), трансформы и нормализация (строки 14–41).

---

## 3. Модели и потери

### 3.1 DCGAN

**Идея:** базовая линия — свёрточные G и D с проверенными практиками: BatchNorm в G, LeakyReLU в D, никаких полносвязных слоёв кроме входа G и выхода D. Выход D — один скаляр через Sigmoid (вероятность «реальное»).

**Потери:**

- \( \mathcal{L}_D = \text{BCE}(D(x_{\text{real}}), 1) + \text{BCE}(D(G(z)), 0) \)
- \( \mathcal{L}_G = \text{BCE}(D(G(z)), 1) \) — генератор «обманывает» D.

**Нюанс: label smoothing** — целевая метка для реальных не 1, а \(1 - \text{label\_smooth}\) (например, 0.9 при `label_smooth=0.1`), чтобы D не получал переуверенные цели и градиенты не вырождались.

**Где в коде:** [models/dcgan.py](models/dcgan.py) — классы `Generator`, `Discriminator` (Sigmoid на выходе D); `train_epoch`: D step с `F.binary_cross_entropy` для real/fake, G step с BCE к 1; конфиг `label_smooth` в `get_config()`.

### 3.2 WGAN и WGAN-GP

**Идея:** вместо BCE используется приближение к **расстоянию Вассерштейна**. Критик (дискриминатор) выдаёт скаляр без Sigmoid; его ограничивают 1-липшицевостью. WGAN-GP добивается липшицевости **градиентным штрафом (GP)** по интерполированным точкам, а не обрезкой весов.

**Потери:**

- \( \mathcal{L}_D = -\mathbb{E}[D(x_{\text{real}})] + \mathbb{E}[D(G(z))] + \lambda_{\text{GP}} \cdot \text{GP} \)
- \( \mathcal{L}_G = -\mathbb{E}[D(G(z))] \)

D максимизирует разницу «оценка на реальных минус оценка на фейковых»; в коде минимизируют \(-\mathcal{L}_D\). GP добавляет штраф за отклонение нормы градиента от 1 (см. 3.3).

**Нюансы:**

- В шаге D сгенерированные изображения считают как `G(z).detach()`, чтобы градиенты не шли в G. В шаге G вызывают `G(z)` без detach.
- **n_critic:** на каждый батч делают несколько шагов обновления D (например, 5), затем один шаг G — чтобы критик успевал оставаться приближённо оптимальным.

**Где в коде:** [models/wgan.py](models/wgan.py) — `Discriminator` без Sigmoid; `train_epoch`: цикл по `n_critic` с `gradient_penalty`, `d_loss = -d_real + d_fake + gp_weight * gp`, затем один шаг G с `g_loss = -D(fake_imgs).mean()`.

### 3.3 losses.py: gradient penalty

В [common/losses.py](common/losses.py) одна экспортируемая функция — **градиентный штраф для WGAN-GP**.

**Зачем:** расстояние Вассерштейна требует, чтобы критик был 1-липшицев. WGAN-GP навязывает это штрафом: в случайных точках на отрезке между реальным и сгенерированным изображением норма градиента \(\nabla_x D(x)\) должна быть близка к 1.

**Шаги в коде:**

1. **Интерполяция:** \( \hat{x} = \alpha \cdot x_{\text{real}} + (1-\alpha) \cdot x_{\text{fake}} \), где \(\alpha \sim U(0,1)\) по батчу (размерности `(batch_size, 1, 1, 1)` для broadcast). `interpolated.requires_grad_(True)` — нужны градиенты по входам.
2. **Проход через D:** `out = D(interpolated)`. Если D возвращает **кортеж** (как в AC-GAN, InfoGAN — real/fake + доп. головы), для штрафа берётся только первый элемент: `d_interpolated = out[0] if isinstance(out, tuple) else out`.
3. **Градиент D по входам:** `torch.autograd.grad(outputs=d_interpolated, inputs=interpolated, grad_outputs=torch.ones_like(d_interpolated), create_graph=True, retain_graph=True, only_inputs=True)`. `create_graph=True` нужен, чтобы потом от штрафа можно было вызвать `.backward()` и обновить веса D.
4. **Штраф:** градиенты разворачивают в `(batch_size, -1)`, считают L2-норму по пространству пикселей для каждого примера, затем \( \text{GP} = \mathbb{E}[(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1)^2] \).

**Где в коде:** [common/losses.py](common/losses.py) — функция `gradient_penalty`, строки 11–42; использование в WGAN — [models/wgan.py](models/wgan.py) в цикле D (вызов `gradient_penalty`, добавление к `d_loss`).

### 3.4 cGAN

**Идея:** условная генерация — и G, и D получают дополнительный вход **c** (метка класса, one-hot). G генерирует изображение класса c; D оценивает, насколько пара (изображение, класс) «реальная».

**Архитектура:** G: конкатенация `[z, c]` по каналу, далее свёртки. D: изображение и условие c (c расширяется до пространственных размеров и конкатенируется по каналам к x), один выход — P(real pair), Sigmoid. Потери — как в DCGAN, но для пар (x, c).

**Где в коде:** [models/cgan.py](models/cgan.py) — `Generator(z, c)` с `torch.cat([z, c], dim=1)`; `Discriminator` с расширением c и конкатенацией; `train_epoch` с передачей меток в G и D и BCE по парам.

### 3.5 AC-GAN

**Идея:** генератор с условием по классу \(G(z, c)\); дискриминатор **не** получает c на входе, но имеет **две головы**: (1) real/fake (Sigmoid), (2) класс (logits → cross-entropy). Так D одновременно учится отличать реальное от фейка и предсказывать класс; G поощряется генерировать изображения правильного класса.

**Потери:** D минимизирует \( \mathcal{L}_{\text{real/fake}} + \mathcal{L}_{\text{class}} \) (BCE для реальных/фейковых + CE по классу для реальных и сгенерированных). G минимизирует \( \mathcal{L}_{\text{fake}} + \mathcal{L}_{\text{class}} \) — обманывать D и давать правильный класс.

**Нюанс:** `D(x)` возвращает кортеж `(validity, class_logits)`. В общем коде потерь (и в `gradient_penalty`, если бы AC-GAN использовал GP) берётся первый элемент для real/fake.

**Где в коде:** [models/acgan.py](models/acgan.py) — `Discriminator.forward` возвращает `(self.head_real(feat), self.head_class(feat))`; две головы и слагаемые потерь в `train_epoch`.

### 3.6 InfoGAN

**Идея:** латентный код **c** (discrete + continuous) интерпретируем: G(z, c) генерирует изображение; цель — максимизировать взаимную информацию \(I(c; G(z,c))\), чтобы c имел смысл (например, цифра, толщина). Достигается введением **Q-сети**: D даёт real/fake и по тем же фичам Q предсказывает c. Нижняя оценка на взаимную информацию даёт слагаемые в loss.

**Структура:** G(z, c); D — общий экстрактор фич, голова real/fake (Sigmoid) и Q: предсказание дискретного c (CE) и непрерывного (например, гауссовские mu/var, loss — отрицательный log-likelihood или MSE). Loss D/G как в обычном GAN плюс \( \lambda_{\text{dis}} \cdot \text{CE}(q_{\text{disc}}, c_{\text{disc}}) + \lambda_{\text{con}} \cdot \text{MSE}(q_{\text{cont}}, c_{\text{cont}}) \).

**Где в коде:** [models/infogan.py](models/infogan.py) — `Generator` с `code_dim = n_discrete + n_continuous`; `Discriminator` с `discriminator_head` и `q_network` + головы для дискретного и непрерывного c; `train_epoch` с расчётом кода, фейковых изображений и доп. слагаемых в loss.

### 3.7 StyleGAN (упрощённая версия)

**Идея:** разделение латентного пространства: **mapping** \(z \mapsto w\) (style vector), затем **синтез** из learnable константы, модифицированной стилем w и шумом. В учебной реализации — один блок синтеза: константа, масштаб/сдвиг от w, свёртки, шум, выход до image_size.

**Где в коде:** [models/stylegan.py](models/stylegan.py) — `MappingNetwork` (z → w), `SynthesisBlock` (learnable `const`, `style_scale`/`style_bias`, свёртки, шум), конфиг `style_dim`, `n_mlp_layers`. Loss при обучении — как в DCGAN (Sigmoid в D).

### 3.8 CycleGAN

**Идея:** два домена A и B без парных данных. Два генератора: \(G_{AB}: A \to B\), \(G_{BA}: B \to A\). Два дискриминатора: \(D_A\), \(D_B\). Loss: (1) GAN loss для каждой пары (D_A против G_BA, D_B против G_AB), (2) **cycle consistency** \( \|G_{BA}(G_{AB}(x_A)) - x_A\|_1 \) и симметрично для B, (3) опционально identity loss.

**Нюанс:** в учебной реализации один DataLoader за один шаг отдаёт два батча (real_A, real_B) из одного датасета для демо; в реальных сценариях A и B — разные датасеты.

**Где в коде:** [models/cyclegan.py](models/cyclegan.py) — классы `_Generator`, `_Discriminator` (PatchGAN-style); контейнер `Generator` с `G_AB`, `G_BA` и `Discriminator` с `D_A`, `D_B`; `train_epoch` с cycle loss, `lambda_cycle`, два батча за итерацию.

### 3.9 Сводная таблица моделей

| Модель   | Вход G     | Вход D      | Выход D              | Потери D / G                    | Файл           |
|----------|------------|-------------|----------------------|----------------------------------|----------------|
| DCGAN    | z          | x           | 1 (Sigmoid)          | BCE(real)+BCE(fake) / BCE(G(z),1) | dcgan.py       |
| WGAN-GP  | z          | x           | 1 (критик)           | −D(real)+D(fake)+λ·GP / −D(G(z)) | wgan.py        |
| cGAN     | z, c       | x, c        | 1 (Sigmoid)          | BCE по парам (x,c)              | cgan.py        |
| AC-GAN   | z, c       | x           | (validity, class)    | BCE+CE / BCE+CE                  | acgan.py       |
| InfoGAN  | z, c       | x           | (validity, Q(c))     | BCE+Q_loss / BCE+Q_loss          | infogan.py     |
| StyleGAN | z→w, const | x           | 1 (Sigmoid)          | как DCGAN                        | stylegan.py    |
| CycleGAN | x_A / x_B  | x_A, x_B    | скаляр по патчу      | GAN + cycle L1 (+ id)           | cyclegan.py    |

---

## 4. Инфраструктура

### 4.1 Цикл обучения и чекпоинты

**Цикл:** `run_training` в цикле по эпохам вызывает `train_epoch_fn(...)`, получает словарь метрик, дописывает значения в `history`, вызывает `scheduler_G.step(metrics["G_loss"])` и `scheduler_D.step(metrics["D_loss"])` (ReduceLROnPlateau по умолчанию). Если задан `early_stop_metric` и не отключён флагом `--no-early-stop`, проверяется ранняя остановка по этой метрике (чем выше — тем лучше). Каждые 10 эпох сохраняется чекпоинт в `results_dir/models/<gan_name>_epoch_<N>.pth`; в конце — `_final.pth`.

**Чекпоинты:** `save_checkpoint` сохраняет в один файл: `gan_name`, `epoch`, state_dict для G, D, opt_G, opt_D, `config`, `history`. `load_checkpoint` загружает чекпоинт и через `build_models` восстанавливает модели и оптимизаторы; возвращает G, D, opt_G, opt_D, config, history, epoch — для возобновления обучения с `--resume`.

**Где в коде:** [training_loop.py](common/training_loop.py) — цикл эпох (строки 164–203), вызов scheduler (173–174), early stopping (191–203), вызов save_checkpoint (185–187); [checkpoint.py](common/checkpoint.py) — `save_checkpoint` (строки 10–33), `load_checkpoint` (36–70).

### 4.2 Визуализация и логи

**Визуализация:** если у модуля есть функция `visualize`, она вызывается в начале (эпоха 0), затем каждые 5 эпох и на эпохе 1; после обучения — последний раз и при наличии `visualize_final`. Обычно сохраняются сетки сгенерированных изображений в `results_dir/images/epoch_XXX.png`. Общая функция `plot_history(history, ...)` строит графики метрик по эпохам и сохраняет в `training_history.png`.

**Логи:** `setup_logging(results_dir)` настраивает запись в `train.log` в папке результатов; уровень INFO. В лог пишутся устройство, датасет, число параметров G/D, потери по эпохам, пути к чекпоинтам и сэмплам.

**Где в коде:** [training_loop.py](common/training_loop.py) — вызовы `visualize_fn` (162–163, 181–183, 204–215), `plot_history` (206–211); [visualization.py](common/visualization.py) — `save_grid` (14–26), `plot_history` (29–52); [logging_utils.py](common/logging_utils.py) — `setup_logging`, `set_seed`.

---

Если нужно расширить пакет новым типом GAN: добавьте модуль в `models/`, реализуйте контракт (get_config, build_models, train_epoch, при необходимости visualize/visualize_final) и зарегистрируйте его в [models/__init__.py](models/__init__.py) в `GAN_REGISTRY`.

"""
Протокол GAN-модуля для единого цикла обучения.
Каждый модуль в models/ должен предоставлять:
- get_config() -> dict (GAN-специфичные дефолты)
- build_models(config, device) -> (G, D, opt_G, opt_D)
- train_epoch(G, D, train_loader, opt_G, opt_D, config, device, epoch) -> dict[str, float]
- visualize(G, D, config, device, results_dir, epoch) [опционально]
"""

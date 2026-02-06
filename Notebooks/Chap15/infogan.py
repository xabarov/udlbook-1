"""
Тонкая обёртка для запуска InfoGAN из пакета gans.
Использование: python infogan.py [--epochs 50 --results-dir results ...]
или: python -m gans.train --gan infogan [опции]
"""
import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.argv = [sys.argv[0], "--gan", "infogan"] + sys.argv[1:]
    from gans.train import main
    sys.exit(main())

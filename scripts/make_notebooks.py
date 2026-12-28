"""Génère les 5 notebooks demandés par le guide."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def nb(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


SETUP = """from pathlib import Path
import sys
ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
print(ROOT)
"""

NOTEBOOKS = {
    "01_data.ipynb": [
        md("# 01 — Données\n\nPneumoniaMNIST 64 × 64, découpage officiel, classe rare = normal."),
        code(SETUP),
        code(
            "from src.data import download_splits, class_counts\n"
            "from src.visualize import save_grid\n"
            "import matplotlib.pyplot as plt\n\n"
            "splits = download_splits(size=64)\n"
            "for name, (images, labels) in splits.items():\n"
            "    print(name, images.shape, class_counts(labels))\n"
        ),
        code(
            "train_x, train_y = splits['train']\n"
            "fig, axes = plt.subplots(2, 8, figsize=(10, 3))\n"
            "for i, ax in enumerate(axes.ravel()):\n"
            "    ax.imshow(train_x[i], cmap='gray')\n"
            "    ax.set_title('N' if train_y[i]==0 else 'P')\n"
            "    ax.axis('off')\n"
            "plt.tight_layout()\n"
        ),
    ],
    "02_baseline_cvae.ipynb": [
        md("# 02 — Baseline CVAE\n\nLe CVAE génère des variantes autour d’une classe donnée."),
        code(SETUP),
        code(
            "from src.utils import load_config, set_seed, get_device\n"
            "from src.data import download_splits, make_loader\n"
            "from src.models import CVAE\n"
            "from src.engine import train_cvae, generate_by_class\n"
            "import numpy as np, torch\n\n"
            "cfg = load_config(); set_seed(cfg['seed']); device = get_device(cfg['device'])\n"
            "train_x, train_y = download_splits(cfg['size'])['train']\n"
            "loader = make_loader(train_x, train_y, cfg['batch_size'], True)\n"
            "model = CVAE(cfg['n_classes'], cfg['latent_dim'])\n"
            "train_cvae(model, loader, device, cfg['cvae_epochs'], cfg['lr_cvae'], cfg['beta_kl'])\n"
            "torch.save(model.state_dict(), ROOT / 'checkpoints' / 'cvae.pt')\n"
        ),
        code(
            "labels = np.array([0]*8 + [1]*8)\n"
            "samples = generate_by_class(model, labels, device)\n"
            "from src.visualize import save_grid\n"
            "save_grid(samples, ROOT / 'results' / 'notebook_cvae.png', title='CVAE normal puis pneumonie')\n"
        ),
    ],
    "03_cgan.ipynb": [
        md("# 03 — GAN conditionnel\n\nLe générateur reçoit un bruit et une classe ; le discriminateur voit l’image et la même classe."),
        code(SETUP),
        code(
            "from src.utils import load_config, set_seed, get_device\n"
            "from src.data import download_splits, make_loader\n"
            "from src.models import Generator, Discriminator\n"
            "from src.engine import train_cgan, generate_by_class\n"
            "import numpy as np, torch\n\n"
            "cfg = load_config(); set_seed(cfg['seed']); device = get_device(cfg['device'])\n"
            "train_x, train_y = download_splits(cfg['size'])['train']\n"
            "loader = make_loader(train_x, train_y, cfg['batch_size'], True)\n"
            "G, D = Generator(cfg['n_classes'], cfg['latent_dim']), Discriminator(cfg['n_classes'])\n"
            "train_cgan(G, D, loader, device, cfg['cgan_epochs'], cfg['lr_g'], cfg['lr_d'])\n"
            "torch.save(G.state_dict(), ROOT / 'checkpoints' / 'cgan_generator.pt')\n"
        ),
        code(
            "labels = np.array([0]*8 + [1]*8)\n"
            "samples = generate_by_class(G, labels, device)\n"
            "from src.visualize import save_grid\n"
            "save_grid(samples, ROOT / 'results' / 'notebook_cgan.png', title='cGAN normal puis pneumonie')\n"
        ),
    ],
    "04_eval.ipynb": [
        md("# 04 — Évaluation\n\nRéalisme, respect de classe, utilité sur la classe rare, TSTR et mémorisation."),
        code(SETUP),
        code(
            "import json\n"
            "metrics = json.loads((ROOT / 'results' / 'metrics.json').read_text(encoding='utf-8'))\n"
            "print(json.dumps({k: metrics[k] for k in metrics if k != 'config'}, indent=2, ensure_ascii=False))\n"
        ),
        code(
            "from IPython.display import Image, display\n"
            "for name in ['grid_real.png', 'grid_cvae.png', 'grid_cgan.png', 'comparison.png']:\n"
            "    path = ROOT / 'results' / name\n"
            "    if path.exists():\n"
            "        display(Image(filename=str(path)))\n"
        ),
    ],
    "05_demo.ipynb": [
        md("# 05 — Démo\n\nChoisir une classe, générer une image, tampon synthétique."),
        code(SETUP),
        code("%cd {ROOT}\nfrom demo.app import build_demo\nbuild_demo().launch()\n"),
    ],
}


def main() -> None:
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        path = NB / name
        path.write_text(json.dumps(nb(cells), indent=2, ensure_ascii=False), encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()

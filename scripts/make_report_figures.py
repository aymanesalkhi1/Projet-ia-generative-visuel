"""Figures supplémentaires pour le rapport de soutenance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import download_splits, tensors_from_split
from src.engine import generate_by_class
from src.metrics import nearest_neighbor_scores
from src.models import CVAE, Classifier, Generator
from src.utils import get_device, load_config, set_seed
from src.visualize import save_grid


OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def _norm(images):
    images = np.asarray(images).astype(np.float32)
    if images.max() > 1:
        images = images / 255.0
    return images


def plot_class_distribution(splits):
    names = ["Train", "Validation", "Test"]
    keys = ["train", "val", "test"]
    normal = [int((splits[k][1] == 0).sum()) for k in keys]
    pneumonia = [int((splits[k][1] == 1).sum()) for k in keys]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - 0.18, normal, 0.36, label="Normal", color="#4C78A8")
    ax.bar(x + 0.18, pneumonia, 0.36, label="Pneumonie", color="#F58518")
    ax.set_xticks(x, names)
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Déséquilibre des classes dans PneumoniaMNIST")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_class_distribution.png", dpi=150)
    plt.close(fig)


def plot_mean_images(train_x, train_y):
    train_x = _norm(train_x)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, cls, title in zip(axes, (0, 1), ("Moyenne normale", "Moyenne pneumonie")):
        ax.imshow(train_x[train_y == cls].mean(0), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_mean_images.png", dpi=150)
    plt.close(fig)


def plot_intensity(train_x, train_y):
    train_x = _norm(train_x)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.hist(train_x[train_y == 0].ravel(), bins=40, alpha=0.65, label="Normal", density=True)
    ax.hist(train_x[train_y == 1].ravel(), bins=40, alpha=0.65, label="Pneumonie", density=True)
    ax.set_xlabel("Intensité normalisée")
    ax.set_ylabel("Densité")
    ax.set_title("Histogrammes d'intensité par classe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_intensity.png", dpi=150)
    plt.close(fig)


def save_class_grids(model, prefix, device):
    for cls, name in ((0, "normal"), (1, "pneumonie")):
        labels = np.full(32, cls, dtype=np.int64)
        samples = generate_by_class(model, labels, device)
        save_grid(samples, OUT / f"fig_{prefix}_{name}.png", title=f"{prefix.upper()} — {name}")


@torch.no_grad()
def save_cvae_reconstructions(cvae, test_x, test_y, device):
    images, labels = tensors_from_split(test_x[:8], test_y[:8])
    images = images.to(device)
    labels = labels.to(device)
    recon, _, _ = cvae(images, labels)
    real = images.cpu().numpy()
    rec = recon.cpu().numpy()
    fig, axes = plt.subplots(2, 8, figsize=(10, 2.8))
    for i in range(8):
        axes[0, i].imshow(real[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(rec[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Réel", rotation=0, labelpad=22, va="center")
    axes[1, 0].set_ylabel("Recon.", rotation=0, labelpad=22, va="center")
    fig.tight_layout()
    fig.savefig(OUT / "fig_cvae_recon.png", dpi=150)
    plt.close(fig)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ConfusionMatrixDisplay(np.array(cm), display_labels=["Normal", "Pneumonie"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metric_bars(metrics):
    labels = ["Réel", "Réel+CVAE", "Réel+cGAN"]
    recall = [
        metrics["classifier_real"]["recall_normal"],
        metrics["utility"]["real_plus_cvae"]["recall_normal"],
        metrics["utility"]["real_plus_cgan"]["recall_normal"],
    ]
    acc = [
        metrics["classifier_real"]["accuracy"],
        metrics["utility"]["real_plus_cvae"]["accuracy"],
        metrics["utility"]["real_plus_cgan"]["accuracy"],
    ]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - 0.18, acc, 0.36, label="Accuracy")
    ax.bar(x + 0.18, recall, 0.36, label="Rappel normal")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_title("Utilité des images synthétiques sur le test réel")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_utility_bars.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(["CVAE", "cGAN"], [metrics["fid"]["cvae"], metrics["fid"]["cgan"]], color=["#4C78A8", "#F58518"])
    ax.set_ylabel("FID (plus bas = mieux)")
    ax.set_title("Réalisme des générateurs")
    fig.tight_layout()
    fig.savefig(OUT / "fig_fid_bars.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(
        ["CVAE", "cGAN"],
        [metrics["class_respect"]["cvae"]["accuracy"], metrics["class_respect"]["cgan"]["accuracy"]],
        color=["#4C78A8", "#F58518"],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy de classe")
    ax.set_title("Respect de la classe demandée")
    fig.tight_layout()
    fig.savefig(OUT / "fig_class_respect.png", dpi=150)
    plt.close(fig)


def plot_nn_hist(train_x, test_x, cvae, cgan, test_y, device):
    train = _norm(train_x)
    test = _norm(test_x)
    cvae_img = generate_by_class(cvae, test_y, device)[:, 0]
    cgan_img = generate_by_class(cgan, test_y, device)[:, 0]
    scores = {
        "Test réel": nearest_neighbor_scores(test, train),
        "CVAE": nearest_neighbor_scores(cvae_img, train),
        "cGAN": nearest_neighbor_scores(cgan_img, train),
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, values in scores.items():
        ax.hist(values, bins=30, alpha=0.55, label=name, density=True)
    ax.set_xlabel("Corrélation au plus proche voisin du train")
    ax.set_ylabel("Densité")
    ax.set_title("Contrôle de mémorisation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_memorization.png", dpi=150)
    plt.close(fig)


def main():
    set_seed(42)
    cfg = load_config()
    device = get_device(cfg["device"])
    splits = download_splits(cfg["size"])
    train_x, train_y = splits["train"]
    test_x, test_y = splits["test"]
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))

    plot_class_distribution(splits)
    plot_mean_images(train_x, train_y)
    plot_intensity(train_x, train_y)
    save_grid(_norm(train_x[train_y == 0][:32]), OUT / "fig_real_normal.png", title="Radios réelles normales")
    save_grid(_norm(train_x[train_y == 1][:32]), OUT / "fig_real_pneumonie.png", title="Radios réelles pneumonie")

    cvae = CVAE(cfg["n_classes"], cfg["latent_dim"]).to(device)
    gan = Generator(cfg["n_classes"], cfg["latent_dim"]).to(device)
    clf = Classifier(cfg["n_classes"]).to(device)
    cvae.load_state_dict(torch.load(ROOT / "checkpoints" / "cvae.pt", map_location=device))
    gan.load_state_dict(torch.load(ROOT / "checkpoints" / "cgan_generator.pt", map_location=device))
    clf.load_state_dict(torch.load(ROOT / "checkpoints" / "classifier_real.pt", map_location=device))
    cvae.eval()
    gan.eval()
    clf.eval()

    save_class_grids(cvae, "cvae", device)
    save_class_grids(gan, "cgan", device)
    save_cvae_reconstructions(cvae, test_x, test_y, device)
    plot_confusion(metrics["classifier_real"]["confusion_matrix"], "Classifieur réel", OUT / "fig_cm_real.png")
    plot_confusion(metrics["class_respect"]["cvae"]["confusion_matrix"], "Respect de classe CVAE", OUT / "fig_cm_cvae.png")
    plot_confusion(metrics["class_respect"]["cgan"]["confusion_matrix"], "Respect de classe cGAN", OUT / "fig_cm_cgan.png")
    plot_metric_bars(metrics)
    plot_nn_hist(train_x, test_x, cvae, gan, test_y, device)
    print("report figures ok")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def _to_numpy_images(images) -> np.ndarray:
    if torch.is_tensor(images):
        images = images.detach().cpu().numpy()
    images = np.asarray(images).astype(np.float32)
    if images.max() > 1.0:
        images = images / 255.0
    if images.ndim == 4:
        images = images[:, 0]
    return np.clip(images, 0.0, 1.0)


def save_grid(images, path: str | Path, nrow: int = 8, title: str | None = None) -> None:
    images = _to_numpy_images(images)
    n = len(images)
    ncol = nrow
    nrows = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrows, ncol, figsize=(ncol * 1.2, nrows * 1.2))
    axes = np.atleast_2d(axes)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=1)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_comparison(real, cvae, cgan, path: str | Path, n: int = 8) -> None:
    real = _to_numpy_images(real)[:n]
    cvae = _to_numpy_images(cvae)[:n]
    cgan = _to_numpy_images(cgan)[:n]
    fig, axes = plt.subplots(3, n, figsize=(n * 1.3, 4.2))
    rows = [("Réel", real), ("CVAE", cvae), ("cGAN", cgan)]
    for r, (name, batch) in enumerate(rows):
        for c in range(n):
            axes[r, c].axis("off")
            if c < len(batch):
                axes[r, c].imshow(batch[c], cmap="gray", vmin=0, vmax=1)
            if c == 0:
                axes[r, c].set_ylabel(name, rotation=0, labelpad=28, va="center")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def stamp_synthetic(image: np.ndarray) -> Image.Image:
    image = np.clip(np.asarray(image).squeeze(), 0.0, 1.0)
    rgb = np.stack([image, image, image], axis=-1)
    pil = Image.fromarray((rgb * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle((0, 228, 256, 256), fill=(120, 16, 16))
    draw.text((8, 234), "SYNTHETIQUE — NON DIAGNOSTIQUE", fill=(255, 255, 255), font=font)
    return pil

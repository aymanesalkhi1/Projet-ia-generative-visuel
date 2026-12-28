"""Régénère les grilles à partir des checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import download_splits
from src.engine import generate_by_class
from src.models import CVAE, Generator
from src.utils import get_device, load_config
from src.visualize import save_comparison, save_grid


def main() -> None:
    cfg = load_config()
    device = get_device(cfg["device"])
    splits = download_splits(cfg["size"])
    train_x, _ = splits["train"]
    test_x, test_y = splits["test"]

    cvae = CVAE(cfg["n_classes"], cfg["latent_dim"]).to(device)
    gan = Generator(cfg["n_classes"], cfg["latent_dim"]).to(device)
    cvae.load_state_dict(torch.load(ROOT / "checkpoints" / "cvae.pt", map_location=device))
    gan.load_state_dict(torch.load(ROOT / "checkpoints" / "cgan_generator.pt", map_location=device))
    cvae.eval()
    gan.eval()

    save_grid(train_x[:32], ROOT / "results" / "grid_real.png", title="Radios réelles (train)")
    save_grid(generate_by_class(cvae, test_y, device)[:32], ROOT / "results" / "grid_cvae.png", title="CVAE")
    save_grid(generate_by_class(gan, test_y, device)[:32], ROOT / "results" / "grid_cgan.png", title="cGAN")
    save_comparison(
        test_x[:8],
        generate_by_class(cvae, test_y[:8], device),
        generate_by_class(gan, test_y[:8], device),
        ROOT / "results" / "comparison.png",
    )
    print("figures ok")


if __name__ == "__main__":
    main()

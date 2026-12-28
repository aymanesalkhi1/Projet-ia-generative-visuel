"""Démo interactive : choisir une classe, générer une radio synthétique tamponnée."""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import CVAE, Generator
from src.utils import get_device, load_config
from src.visualize import stamp_synthetic


CFG = load_config()
DEVICE = get_device(CFG["device"])
CLASS_TO_ID = {"Normal": 0, "Pneumonie": 1}


def _load_models():
    cvae = CVAE(CFG["n_classes"], CFG["latent_dim"]).to(DEVICE)
    gan = Generator(CFG["n_classes"], CFG["latent_dim"]).to(DEVICE)
    cvae_path = ROOT / "checkpoints" / "cvae.pt"
    gan_path = ROOT / "checkpoints" / "cgan_generator.pt"
    missing = [p.name for p in (cvae_path, gan_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Checkpoints manquants : " + ", ".join(missing) + ". Lancez d’abord python scripts/run_pipeline.py"
        )
    cvae.load_state_dict(torch.load(cvae_path, map_location=DEVICE))
    gan.load_state_dict(torch.load(gan_path, map_location=DEVICE))
    cvae.eval()
    gan.eval()
    return cvae, gan


try:
    CVAE_MODEL, GAN_MODEL = _load_models()
    LOAD_ERROR = None
except Exception as exc:  # noqa: BLE001
    CVAE_MODEL, GAN_MODEL = None, None
    LOAD_ERROR = str(exc)


@torch.no_grad()
def generate(model_name: str, class_name: str, seed: int):
    if LOAD_ERROR:
        raise gr.Error(LOAD_ERROR)
    torch.manual_seed(int(seed))
    y = torch.tensor([CLASS_TO_ID[class_name]], device=DEVICE)
    model = CVAE_MODEL if model_name == "CVAE" else GAN_MODEL
    image = model.generate(y)[0, 0].detach().cpu().numpy()
    stamped = stamp_synthetic(image)
    caption = (
        f"Modèle : {model_name} · classe demandée : {class_name} · graine : {seed}. "
        "Image synthétique, non utilisable pour un diagnostic."
    )
    return stamped, caption


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Radios synthétiques contrôlées") as demo:
        gr.Markdown(
            """
            # Génération d’images médicales synthétiques
            Projet 2 — choisir une **classe**, générer une radiographie, toujours marquée **synthétique**.
            Réalisé par Nada Helali (nadahelali2) et Aymane Salkhi (aymanesalkhi1).
            """
        )
        with gr.Row():
            model_name = gr.Radio(["CVAE", "cGAN"], value="cGAN", label="Modèle")
            class_name = gr.Radio(["Normal", "Pneumonie"], value="Pneumonie", label="Classe")
            seed = gr.Number(value=42, precision=0, label="Graine")
        btn = gr.Button("Générer", variant="primary")
        image = gr.Image(label="Image générée", type="pil")
        caption = gr.Markdown()
        btn.click(generate, inputs=[model_name, class_name, seed], outputs=[image, caption])
        gr.Markdown("Ces images ne doivent jamais servir au diagnostic d’un patient.")
    return demo


if __name__ == "__main__":
    build_demo().launch()

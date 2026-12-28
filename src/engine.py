from __future__ import annotations

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from src.metrics import classification_report_dict
from src.models import Discriminator, Generator, cvae_loss


def train_classifier(model, loader, device, epochs: int, lr: float, class_weights=None):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    weight = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(y)
            n += len(y)
        history.append(total / max(n, 1))
        print(f"[clf] epoch {epoch}/{epochs} loss={history[-1]:.4f}")
    return history


@torch.no_grad()
def evaluate_classifier(model, loader, device) -> dict:
    model.eval()
    ys, preds, scores = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[:, 1]
        pred = logits.argmax(1)
        ys.append(y.numpy())
        preds.append(pred.cpu().numpy())
        scores.append(prob.cpu().numpy())
    return classification_report_dict(np.concatenate(ys), np.concatenate(preds), np.concatenate(scores))


def train_cvae(model, loader, device, epochs: int, lr: float, beta: float):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in tqdm(loader, desc=f"CVAE {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            recon, mu, logvar = model(x, y)
            loss, _, _ = cvae_loss(recon, x, mu, logvar, beta)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(y)
            n += len(y)
        history.append(total / max(n, 1))
        print(f"[cvae] epoch {epoch}/{epochs} loss={history[-1]:.4f}")
    return history


def train_cgan(generator: Generator, discriminator: Discriminator, loader, device, epochs: int, lr_g: float, lr_d: float):
    generator.to(device)
    discriminator.to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        d_loss_sum, g_loss_sum, n = 0.0, 0.0, 0
        for x, y in tqdm(loader, desc=f"cGAN {epoch}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            real = x * 2.0 - 1.0
            b = len(y)
            valid = torch.ones(b, device=device)
            fake_lbl = torch.zeros(b, device=device)

            opt_d.zero_grad()
            z = torch.randn(b, generator.latent_dim, device=device)
            fake = generator(z, y).detach()
            d_loss = criterion(discriminator(real, y), valid) + criterion(discriminator(fake, y), fake_lbl)
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad()
            z = torch.randn(b, generator.latent_dim, device=device)
            fake = generator(z, y)
            g_loss = criterion(discriminator(fake, y), valid)
            g_loss.backward()
            opt_g.step()

            d_loss_sum += float(d_loss.item()) * b
            g_loss_sum += float(g_loss.item()) * b
            n += b
        history.append({"d": d_loss_sum / n, "g": g_loss_sum / n})
        print(f"[cgan] epoch {epoch}/{epochs} d={history[-1]['d']:.4f} g={history[-1]['g']:.4f}")
    return history


@torch.no_grad()
def generate_by_class(model, labels: np.ndarray, device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    outputs = []
    y_all = torch.as_tensor(labels, dtype=torch.int64)
    for start in range(0, len(y_all), batch_size):
        y = y_all[start : start + batch_size].to(device)
        fake = model.generate(y)
        outputs.append(fake.cpu().numpy())
    return np.concatenate(outputs, axis=0)

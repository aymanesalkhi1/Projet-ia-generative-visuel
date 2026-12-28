from __future__ import annotations

import numpy as np
import torch
from scipy import linalg
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@torch.no_grad()
def extract_features(model, images: torch.Tensor, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    feats = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size].to(device)
        _, feat = model(batch, return_features=True)
        feats.append(feat.cpu().numpy())
    return np.concatenate(feats, axis=0)


def fid_score(feat_real: np.ndarray, feat_fake: np.ndarray) -> float:
    mu1, mu2 = feat_real.mean(0), feat_fake.mean(0)
    sigma1 = np.cov(feat_real, rowvar=False)
    sigma2 = np.cov(feat_fake, rowvar=False)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def classification_report_dict(y_true, y_pred, y_score=None) -> dict:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    report = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_normal": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_pneumonie": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_normal": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_pneumonie": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_score is not None:
        try:
            report["auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            report["auc"] = None
    return report


def nearest_neighbor_scores(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    query = query.reshape(len(query), -1).astype(np.float32)
    gallery = gallery.reshape(len(gallery), -1).astype(np.float32)
    query = (query - query.mean(1, keepdims=True)) / (query.std(1, keepdims=True) + 1e-6)
    gallery = (gallery - gallery.mean(1, keepdims=True)) / (gallery.std(1, keepdims=True) + 1e-6)
    scores = []
    chunk = 64
    gallery_t = gallery.T
    for start in range(0, len(query), chunk):
        sims = query[start : start + chunk] @ gallery_t / query.shape[1]
        scores.append(sims.max(axis=1))
    return np.concatenate(scores, axis=0)


def memorization_summary(synth_scores: np.ndarray, real_scores: np.ndarray) -> dict:
    threshold = float(np.quantile(real_scores, 0.99))
    return {
        "synth_mean": float(synth_scores.mean()),
        "synth_max": float(synth_scores.max()),
        "real_mean": float(real_scores.mean()),
        "real_max": float(real_scores.max()),
        "threshold_p99_real": threshold,
        "synth_above_threshold_pct": float((synth_scores > threshold).mean() * 100.0),
        "real_above_threshold_pct": float((real_scores > threshold).mean() * 100.0),
    }

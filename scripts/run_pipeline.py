"""Entraîne CVAE + cGAN, évalue l’utilité et la mémorisation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import class_counts, concat_synthetic, download_splits, loader_from_dataset, make_loader, tensors_from_split
from src.engine import evaluate_classifier, generate_by_class, train_cgan, train_classifier, train_cvae
from src.metrics import extract_features, fid_score, memorization_summary, nearest_neighbor_scores
from src.models import CVAE, Classifier, Discriminator, Generator
from src.utils import count_parameters, ensure_dirs, get_device, load_config, save_json, set_seed
from src.visualize import save_comparison, save_grid


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--quick", action="store_true", help="Moins d’epochs pour un essai CPU")
    parser.add_argument("--eval-only", action="store_true", help="Réutilise les checkpoints déjà entraînés")
    return parser.parse_args()


def class_weights_from_labels(labels: np.ndarray) -> list[float]:
    counts = class_counts(labels)
    total = sum(counts.values())
    n_classes = len(counts)
    return [total / (n_classes * counts[c]) for c in range(n_classes)]


def balanced_labels(n_normal: int, n_pneumonia: int) -> np.ndarray:
    return np.array([0] * n_normal + [1] * n_pneumonia, dtype=np.int64)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.quick:
        cfg["clf_epochs"] = 2
        cfg["cvae_epochs"] = 2
        cfg["cgan_epochs"] = 2
        cfg["n_synth_balance"] = 256
        cfg["n_eval_per_model"] = 128

    ensure_dirs()
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    print("device:", device)

    splits = download_splits(size=cfg["size"])
    train_x, train_y = splits["train"]
    val_x, val_y = splits["val"]
    test_x, test_y = splits["test"]
    print("train", class_counts(train_y), "val", class_counts(val_y), "test", class_counts(test_y))

    train_loader = make_loader(train_x, train_y, cfg["batch_size"], shuffle=True)
    test_loader = make_loader(test_x, test_y, cfg["batch_size"], shuffle=False)
    weights = class_weights_from_labels(train_y)

    clf_real = Classifier(cfg["n_classes"])
    print("classifier params", count_parameters(clf_real))
    clf_path = ROOT / "checkpoints" / "classifier_real.pt"
    cvae_path = ROOT / "checkpoints" / "cvae.pt"
    gen_path = ROOT / "checkpoints" / "cgan_generator.pt"
    disc_path = ROOT / "checkpoints" / "cgan_discriminator.pt"

    cvae = CVAE(cfg["n_classes"], cfg["latent_dim"])
    generator = Generator(cfg["n_classes"], cfg["latent_dim"])
    discriminator = Discriminator(cfg["n_classes"])
    print("cvae params", count_parameters(cvae))
    print("generator params", count_parameters(generator), "discriminator params", count_parameters(discriminator))

    if args.eval_only:
        clf_real.load_state_dict(torch.load(clf_path, map_location=device))
        cvae.load_state_dict(torch.load(cvae_path, map_location=device))
        generator.load_state_dict(torch.load(gen_path, map_location=device))
        discriminator.load_state_dict(torch.load(disc_path, map_location=device))
        clf_real.to(device)
        cvae.to(device)
        generator.to(device)
        discriminator.to(device)
        real_metrics = evaluate_classifier(clf_real, test_loader, device)
        print("real-only test", real_metrics)
    else:
        train_classifier(clf_real, train_loader, device, cfg["clf_epochs"], cfg["lr_clf"], weights)
        real_metrics = evaluate_classifier(clf_real, test_loader, device)
        print("real-only test", real_metrics)
        torch.save(clf_real.state_dict(), clf_path)

        train_cvae(cvae, train_loader, device, cfg["cvae_epochs"], cfg["lr_cvae"], cfg["beta_kl"])
        torch.save(cvae.state_dict(), cvae_path)

        train_cgan(generator, discriminator, train_loader, device, cfg["cgan_epochs"], cfg["lr_g"], cfg["lr_d"])
        torch.save(generator.state_dict(), gen_path)
        torch.save(discriminator.state_dict(), disc_path)

    n_eval = min(cfg["n_eval_per_model"], len(test_y))
    eval_labels = test_y[:n_eval]
    real_eval = train_x[:n_eval]
    cvae_eval = generate_by_class(cvae, eval_labels, device)
    cgan_eval = generate_by_class(generator, eval_labels, device)
    save_grid(real_eval[:32], ROOT / "results" / "grid_real.png", title="Radios réelles (train)")
    save_grid(cvae_eval[:32], ROOT / "results" / "grid_cvae.png", title="CVAE")
    save_grid(cgan_eval[:32], ROOT / "results" / "grid_cgan.png", title="cGAN")
    save_comparison(test_x[:8], generate_by_class(cvae, test_y[:8], device), generate_by_class(generator, test_y[:8], device), ROOT / "results" / "comparison.png")

    test_images, _ = tensors_from_split(test_x, test_y)
    feat_real = extract_features(clf_real, test_images, device)
    feat_cvae = extract_features(clf_real, torch.from_numpy(cvae_eval).float(), device)
    feat_cgan = extract_features(clf_real, torch.from_numpy(cgan_eval).float(), device)
    fid_cvae = fid_score(feat_real, feat_cvae)
    fid_cgan = fid_score(feat_real, feat_cgan)
    print("FID CVAE", fid_cvae, "FID cGAN", fid_cgan)

    def class_respect(images: np.ndarray, labels: np.ndarray) -> dict:
        tensor = torch.from_numpy(images).float()
        loader = loader_from_dataset(
            torch.utils.data.TensorDataset(tensor, torch.from_numpy(labels.astype(np.int64))),
            cfg["batch_size"],
            shuffle=False,
        )
        return evaluate_classifier(clf_real, loader, device)

    respect_cvae = class_respect(cvae_eval, eval_labels)
    respect_cgan = class_respect(cgan_eval, eval_labels)
    print("class respect CVAE", respect_cvae)
    print("class respect cGAN", respect_cgan)

    n_synth = cfg["n_synth_balance"]
    synth_labels = np.zeros(n_synth, dtype=np.int64)
    cvae_synth = generate_by_class(cvae, synth_labels, device)
    cgan_synth = generate_by_class(generator, synth_labels, device)

    def utility_run(synth_images, tag: str) -> dict:
        dataset = concat_synthetic(train_x, train_y, synth_images, synth_labels)
        loader = loader_from_dataset(dataset, cfg["batch_size"], shuffle=True)
        model = Classifier(cfg["n_classes"])
        mixed_labels = np.concatenate([train_y, synth_labels])
        train_classifier(model, loader, device, cfg["clf_epochs"], cfg["lr_clf"], class_weights_from_labels(mixed_labels))
        metrics = evaluate_classifier(model, test_loader, device)
        torch.save(model.state_dict(), ROOT / "checkpoints" / f"classifier_{tag}.pt")
        print(tag, metrics)
        return metrics

    util_cvae = utility_run(cvae_synth, "real_plus_cvae")
    util_cgan = utility_run(cgan_synth, "real_plus_cgan")

    tstr_labels = balanced_labels(len(train_y) // 2, len(train_y) - len(train_y) // 2)
    tstr_cvae = generate_by_class(cvae, tstr_labels, device)
    tstr_cgan = generate_by_class(generator, tstr_labels, device)

    def tstr_run(synth_images, labels, tag: str) -> dict:
        images = torch.from_numpy(synth_images).float()
        dataset = torch.utils.data.TensorDataset(images, torch.from_numpy(labels))
        loader = loader_from_dataset(dataset, cfg["batch_size"], shuffle=True)
        model = Classifier(cfg["n_classes"])
        train_classifier(model, loader, device, cfg["clf_epochs"], cfg["lr_clf"], class_weights_from_labels(labels))
        metrics = evaluate_classifier(model, test_loader, device)
        print(tag, metrics)
        return metrics

    tstr_cvae_metrics = tstr_run(tstr_cvae, tstr_labels, "tstr_cvae")
    tstr_cgan_metrics = tstr_run(tstr_cgan, tstr_labels, "tstr_cgan")

    train_flat = train_x.astype(np.float32)
    if train_flat.max() > 1:
        train_flat = train_flat / 255.0
    test_flat = test_x.astype(np.float32)
    if test_flat.max() > 1:
        test_flat = test_flat / 255.0
    real_nn = nearest_neighbor_scores(test_flat, train_flat)
    cvae_nn = nearest_neighbor_scores(cvae_eval[:, 0], train_flat)
    cgan_nn = nearest_neighbor_scores(cgan_eval[:, 0], train_flat)
    memo_cvae = memorization_summary(cvae_nn, real_nn)
    memo_cgan = memorization_summary(cgan_nn, real_nn)
    print("memo CVAE", memo_cvae)
    print("memo cGAN", memo_cgan)

    results = {
        "config": cfg,
        "class_counts": {
            "train": class_counts(train_y),
            "val": class_counts(val_y),
            "test": class_counts(test_y),
        },
        "classifier_real": real_metrics,
        "fid": {"cvae": fid_cvae, "cgan": fid_cgan},
        "class_respect": {"cvae": respect_cvae, "cgan": respect_cgan},
        "utility": {"real_plus_cvae": util_cvae, "real_plus_cgan": util_cgan},
        "tstr": {"cvae": tstr_cvae_metrics, "cgan": tstr_cgan_metrics},
        "memorization": {"cvae": memo_cvae, "cgan": memo_cgan},
    }
    save_json(ROOT / "results" / "metrics.json", results)
    print("saved", ROOT / "results" / "metrics.json")


if __name__ == "__main__":
    main()

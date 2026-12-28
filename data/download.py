"""Télécharge PneumoniaMNIST 64 × 64 dans le cache MedMNIST."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import class_counts, download_splits


def main() -> None:
    splits = download_splits(size=64)
    print("PneumoniaMNIST 64 × 64")
    for name, (_, labels) in splits.items():
        print(f"  {name}: {len(labels)} images, classes={class_counts(labels)}")


if __name__ == "__main__":
    main()

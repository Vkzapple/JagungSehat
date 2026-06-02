"""
================================================
JAGUNG SEHAT — Hari 1-2: Dataset & Preprocessing
================================================
Dataset  : Corn or Maize Leaf Disease Dataset (Kaggle)
Link     : https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset
4 Kelas  : Blight         (Northern Leaf Blight)
           Common_Rust
           Gray_Leaf_Spot
           Healthy

Struktur folder dataset (sudah sesuai hasil download):
  ml/
    dataset/
      data/
        Blight/
        Common_Rust/
        Gray_Leaf_Spot/
        Healthy/

Jalankan: python 01_preprocessing.py
"""

import os
import shutil
import random
from pathlib import Path
from collections import Counter

# ── Konfigurasi ──────────────────────────────────────────────
DATASET_RAW_DIR  = "dataset/data"     # folder kelas langsung ada di sini
OUTPUT_DIR       = "data"             # output split train/val/test
IMG_SIZE         = 224                # EfficientNet-B0 input size
SPLIT_RATIO      = (0.70, 0.20, 0.10) # train / val / test
RANDOM_SEED      = 42

# folder_name di dataset → label standar yang dipakai di app
CLASS_NAMES = {
    "Blight"        : "Northern_Leaf_Blight",
    "Common_Rust"   : "Common_Rust",
    "Gray_Leaf_Spot": "Gray_Leaf_Spot",
    "Healthy"       : "Healthy",
}
# ─────────────────────────────────────────────────────────────


def audit_dataset(raw_dir: str) -> dict:
    """Cek jumlah gambar per kelas sebelum preprocessing."""
    print("\n AUDIT DATASET")
    print("=" * 45)

    counts = {}
    raw_path = Path(raw_dir)

    if not raw_path.exists():
        print(f" Folder '{raw_dir}' tidak ditemukan.")
        print("   Download dulu dari Kaggle, lalu ekstrak ke folder 'dataset/'")
        return {}

    for folder_name, label in CLASS_NAMES.items():
        folder_path = raw_path / folder_name
        if folder_path.exists():
            images = list(folder_path.glob("*.jpg")) + \
                     list(folder_path.glob("*.jpeg")) + \
                     list(folder_path.glob("*.png"))
            counts[label] = len(images)
            print(f"   {label:<25} : {len(images):>5} gambar")
        else:
            counts[label] = 0
            print(f"   {label:<25} : folder tidak ditemukan!")

    print(f"\n  Total gambar  : {sum(counts.values())}")
    min_count = min(counts.values()) if counts else 0
    max_count = max(counts.values()) if counts else 0

    if min_count == 0:
        print("\n  Ada kelas yang kosong. Periksa struktur folder dataset.")
    elif max_count / max(min_count, 1) > 3:
        print(f"\n  Imbalanced dataset terdeteksi!")
        print(f"   Min: {min_count} | Max: {max_count}")
        print(f"   Pertimbangkan class_weight saat training.")
    else:
        print("\n Distribusi kelas terlihat seimbang.")

    return counts


def split_dataset(raw_dir: str, output_dir: str):
    """Split dataset ke train/val/test dengan stratified split."""
    print("\n SPLIT DATASET")
    print("=" * 45)

    random.seed(RANDOM_SEED)
    train_r, val_r, test_r = SPLIT_RATIO

    splits = ["train", "val", "test"]
    for split in splits:
        for label in CLASS_NAMES.values():
            os.makedirs(os.path.join(output_dir, split, label), exist_ok=True)

    for folder_name, label in CLASS_NAMES.items():
        src_folder = Path(raw_dir) / folder_name
        if not src_folder.exists():
            continue

        images = list(src_folder.glob("*.jpg")) + \
                 list(src_folder.glob("*.jpeg")) + \
                 list(src_folder.glob("*.png"))
        random.shuffle(images)

        n = len(images)
        n_train = int(n * train_r)
        n_val   = int(n * val_r)

        split_data = {
            "train": images[:n_train],
            "val"  : images[n_train:n_train + n_val],
            "test" : images[n_train + n_val:],
        }

        for split, files in split_data.items():
            dest_folder = Path(output_dir) / split / label
            for f in files:
                shutil.copy2(f, dest_folder / f.name)
            print(f"  {split:<6} | {label:<25}: {len(files)} gambar")

    print("\n Split selesai. Struktur output:")
    for split in splits:
        total = sum(
            len(list((Path(output_dir) / split / label).glob("*")))
            for label in CLASS_NAMES.values()
        )
        print(f"  data/{split}/  → {total} gambar")


def get_augmentation_config() -> dict:
    """
    Konfigurasi augmentasi untuk ImageDataGenerator.
    Dikembalikan sebagai dict, di-pass langsung ke ImageDataGenerator(**config).

    Augmentasi hanya untuk train set.
    Val dan test TIDAK diaugmentasi — hanya rescale.
    """
    return {
        "rescale"           : 1.0 / 255,
        "rotation_range"    : 20,
        "width_shift_range" : 0.1,
        "height_shift_range": 0.1,
        "zoom_range"        : 0.15,
        "horizontal_flip"   : True,
        "fill_mode"         : "nearest",
    }


def verify_split(output_dir: str):
    """Verifikasi hasil split — tampilkan ringkasan akhir."""
    print("\n🔍 VERIFIKASI HASIL SPLIT")
    print("=" * 45)

    for split in ["train", "val", "test"]:
        print(f"\n  [{split.upper()}]")
        for label in CLASS_NAMES.values():
            folder = Path(output_dir) / split / label
            if folder.exists():
                count = len(list(folder.glob("*")))
                print(f"    {label:<25}: {count}")


if __name__ == "__main__":
    print(" JAGUNG SEHAT - Preprocessing Pipeline")
    print("=========================================")

    # Step 1: Audit
    counts = audit_dataset(DATASET_RAW_DIR)

    if all(v > 0 for v in counts.values()):
        # Step 2: Split
        split_dataset(DATASET_RAW_DIR, OUTPUT_DIR)

        # Step 3: Verifikasi
        verify_split(OUTPUT_DIR)

        print("\nPreprocessing selesai!")
        print("   Lanjut ke: python 02_training.py")
    else:
        print("\nPreprocessing dibatalkan. Perbaiki dataset terlebih dahulu.")
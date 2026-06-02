"""
================================================
JAGUNG SEHAT — Hari 3-4: Training EfficientNet-B0
================================================
Strategi  : Transfer Learning (2 tahap)
            Tahap 1 — Freeze base, latih head saja (10 epoch)
            Tahap 2 — Unfreeze 30 layer terakhir, fine-tune (30 epoch)
Target    : val_accuracy >= 90%
Output    : saved_model/jagung_sehat.h5
            saved_model/jagung_sehat_savedmodel/

Jalankan  : python 02_training.py
GPU       : Disarankan pakai Google Colab / Kaggle Notebook (gratis GPU)`
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications.efficientnet import preprocess_input


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)

# ── Konfigurasi ──────────────────────────────────────────────
DATA_DIR     = "data"
SAVE_DIR     = "saved_model"
LOG_DIR      = "logs"

IMG_SIZE     = 224
BATCH_SIZE   = 32
NUM_CLASSES  = 4
RANDOM_SEED  = 42

# Tahap 1 — hanya latih head
STAGE1_EPOCHS = 10
STAGE1_LR     = 1e-3

# Tahap 2 — fine-tune 30 layer terakhir
STAGE2_EPOCHS       = 30
STAGE2_LR           = 1e-4
UNFREEZE_LAST_N     = 80

# Urutan HARUS alfabetikal — ImageDataGenerator sort otomatis
CLASS_NAMES = ["Common_Rust", "Gray_Leaf_Spot", "Healthy", "Northern_Leaf_Blight"]

# class_weight untuk handle imbalanced dataset
# Gray_Leaf_Spot (~574) jauh lebih sedikit dari kelas lain (~1100-1300)
# Weight = total_samples / (n_classes * samples_per_class)
# Akan dihitung otomatis setelah data di-load
USE_CLASS_WEIGHT = True
# ─────────────────────────────────────────────────────────────

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR,  exist_ok=True)

tf.random.set_seed(RANDOM_SEED)


# ── 1. Data Generator ────────────────────────────────────────

def build_generators():
    train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    )
    val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size  = (IMG_SIZE, IMG_SIZE),
        batch_size   = BATCH_SIZE,
        class_mode   = "categorical",
        shuffle      = True,
        seed         = RANDOM_SEED,
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "val"),
        target_size  = (IMG_SIZE, IMG_SIZE),
        batch_size   = BATCH_SIZE,
        class_mode   = "categorical",
        shuffle      = False,
    )
    test_gen = val_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "test"),
        target_size  = (IMG_SIZE, IMG_SIZE),
        batch_size   = BATCH_SIZE,
        class_mode   = "categorical",
        shuffle      = False,
    )

    print(f"\n Data loaded:")
    print(f"  Train  : {train_gen.samples} gambar")
    print(f"  Val    : {val_gen.samples} gambar")
    print(f"  Test   : {test_gen.samples} gambar")
    print(f"  Kelas  : {train_gen.class_indices}")

    return train_gen, val_gen, test_gen


def compute_class_weight(train_gen) -> dict:
    """
    Hitung class_weight untuk handle imbalanced dataset.
    Gray_Leaf_Spot (~574 gambar) jauh lebih sedikit dari kelas lain.
    Weight = total / (n_classes * count_per_class)
    """
    from collections import Counter
    import numpy as np

    counts = Counter(train_gen.classes)
    total  = sum(counts.values())
    n_cls  = len(counts)

    weights = {
        cls_idx: total / (n_cls * count)
        for cls_idx, count in counts.items()
    }

    print("\n  Class weights (imbalanced handler):")
    idx_to_name = {v: k for k, v in train_gen.class_indices.items()}
    for idx, w in sorted(weights.items()):
        print(f"  [{idx}] {idx_to_name[idx]:<25} weight: {w:.3f}")

    return weights


# ── 2. Build Model ───────────────────────────────────────────

def build_model() -> keras.Model:
    """
    EfficientNet-B0 + custom classification head.
    Base layer di-freeze semua untuk Tahap 1.
    """
    base_model = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
    base_model.trainable = False  # freeze semua untuk tahap 1

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # EfficientNet sudah ada preprocessing internal — tidak perlu rescale ulang
    # tapi karena kita pakai ImageDataGenerator rescale 1/255, kita skip
    # built-in preprocessing dengan include_preprocessing=False (default False di B0)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="JagungSehat_EfficientNetB0")

    print(f"\n  Model summary:")
    print(f"  Total params    : {model.count_params():,}")
    print(f"  Trainable params: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

    return model


# ── 3. Callbacks ─────────────────────────────────────────────

def get_callbacks(stage: int) -> list:
    checkpoint_path = os.path.join(SAVE_DIR, f"best_stage{stage}.h5")
    return [
        ModelCheckpoint(
            checkpoint_path,
            monitor   = "val_accuracy",
            save_best_only= True,
            verbose   = 1,
        ),
        EarlyStopping(
            monitor   = "val_accuracy",
            patience  = 7,
            restore_best_weights = True,
            verbose   = 1,
        ),
        ReduceLROnPlateau(
            monitor   = "val_loss",
            factor    = 0.5,
            patience  = 3,
            min_lr    = 1e-7,
            verbose   = 1,
        ),
        TensorBoard(log_dir=os.path.join(LOG_DIR, f"stage{stage}")),
    ]


# ── 4. Training ──────────────────────────────────────────────

def train_stage1(model, train_gen, val_gen, class_weight=None):
    """Tahap 1: Freeze base, hanya latih classification head."""
    print("\n" + "=" * 50)
    print(" TAHAP 1 — Training classification head")
    print(f"   Epochs: {STAGE1_EPOCHS} | LR: {STAGE1_LR}")
    print("=" * 50)

    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=STAGE1_LR),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )

    history1 = model.fit(
        train_gen,
        epochs          = STAGE1_EPOCHS,
        validation_data = val_gen,
        callbacks       = get_callbacks(stage=1),
        class_weight    = class_weight,
        verbose         = 1,
    )
    return history1


def train_stage2(model, train_gen, val_gen, class_weight=None):
    """Tahap 2: Unfreeze 30 layer terakhir, fine-tune dengan LR kecil."""
    print("\n" + "=" * 50)
    print("TAHAP 2 — Fine-tuning 30 layer terakhir")
    print(f"   Epochs: {STAGE2_EPOCHS} | LR: {STAGE2_LR}")
    print("=" * 50)

    # Unfreeze base model, freeze kecuali N layer terakhir
    base_model = model.layers[1]
    for i, layer in enumerate(model.layers):
        print(i, layer.name)
    base_model.trainable = True

    total_layers = len(base_model.layers)
    freeze_until = total_layers - UNFREEZE_LAST_N
    for i, layer in enumerate(base_model.layers):
        layer.trainable = i >= freeze_until

    trainable_count = sum(
        tf.size(w).numpy() for w in model.trainable_weights
    )
    print(f"  Trainable params sekarang: {trainable_count:,}")

    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=STAGE2_LR),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )

    history2 = model.fit(
        train_gen,
        epochs          = STAGE2_EPOCHS,
        validation_data = val_gen,
        callbacks       = get_callbacks(stage=2),
        class_weight    = class_weight,
        verbose         = 1,
    )
    return history2


# ── 5. Evaluasi ──────────────────────────────────────────────

def evaluate_model(model, test_gen):
    print("\n" + "=" * 50)
    print(" EVALUASI MODEL — Test Set")
    print("=" * 50)

    loss, accuracy = model.evaluate(test_gen, verbose=0)
    print(f"\n  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {accuracy * 100:.2f}%")

    if accuracy >= 0.90:
        print("\n  Target accuracy >= 90% TERCAPAI!")
    else:
        print(f"\n  Accuracy {accuracy*100:.1f}% belum mencapai target 90%.")
        print("     Coba: tambah epoch, cek kualitas dataset, atau sesuaikan augmentasi.")

    # Classification report
    test_gen.reset()
    y_pred_prob = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = test_gen.classes

    print("\n Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot      = True,
        fmt        = "d",
        cmap       = "Greens",
        xticklabels= CLASS_NAMES,
        yticklabels= CLASS_NAMES,
    )
    plt.title("Confusion Matrix — Jagung Sehat")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "confusion_matrix.png"), dpi=150)
    print(f"\n  Confusion matrix disimpan: {SAVE_DIR}/confusion_matrix.png")

    return accuracy


def plot_history(h1, h2):
    """Plot training curve gabungan tahap 1 dan 2."""
    acc  = h1.history["accuracy"]     + h2.history["accuracy"]
    val  = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss = h1.history["loss"]         + h2.history["loss"]
    vloss= h1.history["val_loss"]     + h2.history["val_loss"]
    ep   = range(1, len(acc) + 1)
    boundary = len(h1.history["accuracy"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(ep, acc,  label="Train Accuracy")
    ax1.plot(ep, val,  label="Val Accuracy")
    ax1.axvline(boundary, color="gray", linestyle="--", label="Fine-tune start")
    ax1.set_title("Accuracy")
    ax1.legend()
    ax1.set_xlabel("Epoch")

    ax2.plot(ep, loss,  label="Train Loss")
    ax2.plot(ep, vloss, label="Val Loss")
    ax2.axvline(boundary, color="gray", linestyle="--", label="Fine-tune start")
    ax2.set_title("Loss")
    ax2.legend()
    ax2.set_xlabel("Epoch")

    plt.suptitle("Training History — EfficientNet-B0")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "training_history.png"), dpi=150)
    print(f"  Training history disimpan: {SAVE_DIR}/training_history.png")


# ── 6. Simpan Model ──────────────────────────────────────────

def save_model(model):
    # Format .h5
    h5_path = os.path.join(SAVE_DIR, "jagung_sehat.h5")
    model.save(h5_path)
    print(f"\n Model disimpan:")
    print(f"  .h5          : {h5_path}")

    # Format SavedModel (untuk konversi TFLite)
    sm_path = os.path.join(SAVE_DIR, "jagung_sehat_savedmodel")
    model.save(sm_path)
    print(f"  SavedModel   : {sm_path}/")
    print("\n  Lanjut ke: python 03_convert_tflite.py")


# ── Main ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print(" JAGUNG SEHAT — Training Pipeline")
    print("=====================================")
    print(f"  GPU tersedia: {tf.config.list_physical_devices('GPU')}")

    train_gen, val_gen, test_gen = build_generators()
    model = build_model()

    # Hitung class_weight untuk imbalanced dataset
    cw = compute_class_weight(train_gen) if USE_CLASS_WEIGHT else None

    # Training 2 tahap
    history1 = train_stage1(model, train_gen, val_gen, class_weight=cw)
    history2 = train_stage2(model, train_gen, val_gen, class_weight=cw)

    # Evaluasi
    accuracy = evaluate_model(model, test_gen)

    # Plot
    plot_history(history1, history2)

    # Simpan
    save_model(model)

    print("\n Training selesai!")
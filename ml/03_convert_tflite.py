"""
================================================
JAGUNG SEHAT — Hari 5: Konversi ke TFLite
================================================
Input   : saved_model/jagung_sehat_savedmodel/
Output  : tflite/jagung_sehat.tflite          (float32, full precision)
          tflite/jagung_sehat_fp16.tflite      (float16, ukuran ~50% lebih kecil)
          tflite/jagung_sehat_int8.tflite      (int8 quantization, paling ringan)

Rekomendasi untuk production: jagung_sehat_fp16.tflite
  → Akurasi hampir sama dengan float32
  → Ukuran ~50% lebih kecil (~5-6 MB)
  → Inference lebih cepat di device modern

Jalankan: python 03_convert_tflite.py
"""

import os
import time
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Konfigurasi ──────────────────────────────────────────────
SAVED_MODEL_DIR = "saved_model/jagung_sehat_savedmodel"
H5_PATH         = "saved_model/jagung_sehat.h5"
TFLITE_DIR      = "tflite"
DATA_DIR        = "data"
IMG_SIZE        = 224
BATCH_SIZE      = 32

CLASS_NAMES = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

# Label yang ditampilkan di app (sesuai brief client)
DISPLAY_NAMES = {
    "Common_Rust"          : "Common Rust (Karat Daun)",
    "Gray_Leaf_Spot"       : "Gray Leaf Spot (Bercak Abu)",
    "Healthy"              : "Healthy (Daun Sehat)",
    "Northern_Leaf_Blight" : "Northern Leaf Blight (Hawar Daun)",
}
# ─────────────────────────────────────────────────────────────

os.makedirs(TFLITE_DIR, exist_ok=True)


# ── 1. Load Model ────────────────────────────────────────────

def load_model():
    model_path = SAVED_MODEL_DIR if Path(SAVED_MODEL_DIR).exists() else H5_PATH
    print(f"  Loading model dari: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print(f"  ✅ Model loaded. Input shape: {model.input_shape}")
    return model


# ── 2. Konversi Float32 (baseline) ───────────────────────────

def convert_float32(model) -> str:
    print("\n🔄 Konversi FLOAT32 (baseline, full precision)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    path = os.path.join(TFLITE_DIR, "jagung_sehat.tflite")
    with open(path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  Ukuran : {size_mb:.2f} MB")
    print(f"  Disimpan: {path}")
    return path


# ── 3. Konversi Float16 (rekomendasi production) ─────────────

def convert_float16(model) -> str:
    print("\n🔄 Konversi FLOAT16 (rekomendasi untuk production)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()

    path = os.path.join(TFLITE_DIR, "jagung_sehat_fp16.tflite")
    with open(path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  Ukuran : {size_mb:.2f} MB")
    print(f"  Disimpan: {path}")
    return path


# ── 4. Konversi Int8 (paling ringan, butuh representative dataset) ──

def get_representative_dataset():
    """Generator untuk calibration data saat konversi int8."""
    datagen = ImageDataGenerator(rescale=1.0 / 255)
    gen = datagen.flow_from_directory(
        os.path.join(DATA_DIR, "val"),
        target_size = (IMG_SIZE, IMG_SIZE),
        batch_size  = 1,
        shuffle     = True,
    )
    for i, (images, _) in enumerate(gen):
        yield [images.astype(np.float32)]
        if i >= 200:  # 200 sampel cukup untuk calibration
            break


def convert_int8(model) -> str:
    print("\n🔄 Konversi INT8 (paling ringan, perlu calibration data)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = get_representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.float32  # tetap float32 input agar mudah
    converter.inference_output_type = tf.float32

    tflite_model = converter.convert()

    path = os.path.join(TFLITE_DIR, "jagung_sehat_int8.tflite")
    with open(path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  Ukuran : {size_mb:.2f} MB")
    print(f"  Disimpan: {path}")
    return path


# ── 5. Validasi TFLite vs Model Asli ─────────────────────────

def validate_tflite(tflite_path: str, model, test_gen):
    """
    Bandingkan prediksi TFLite vs model Keras asli.
    Jika ada perbedaan signifikan, ada masalah di konversi.
    """
    print(f"\n🔍 Validasi: {Path(tflite_path).name}")

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    test_gen.reset()
    n_samples   = min(100, test_gen.samples)
    match_count = 0
    total_time  = 0.0

    for i in range(n_samples):
        img_batch, label_batch = next(test_gen)
        img = img_batch[0:1]  # ambil 1 gambar

        # Prediksi TFLite
        t_start = time.time()
        interpreter.set_tensor(input_details[0]["index"], img.astype(np.float32))
        interpreter.invoke()
        tflite_pred = interpreter.get_tensor(output_details[0]["index"])
        total_time += (time.time() - t_start)

        # Prediksi Keras
        keras_pred = model.predict(img, verbose=0)

        if np.argmax(tflite_pred) == np.argmax(keras_pred):
            match_count += 1

    match_pct = match_count / n_samples * 100
    avg_time_ms = (total_time / n_samples) * 1000

    print(f"  Kesesuaian prediksi : {match_pct:.1f}% ({match_count}/{n_samples})")
    print(f"  Rata-rata inference : {avg_time_ms:.1f} ms/gambar (CPU laptop)")

    if match_pct >= 95.0:
        print(f"  ✅ Konversi valid — perbedaan prediksi < 5%")
    else:
        print(f"  ⚠️  Perbedaan prediksi cukup besar ({100-match_pct:.1f}%)")
        print(f"     Coba pakai float32 atau periksa preprocessing.")

    return match_pct


# ── 6. Buat labels.txt untuk Android ─────────────────────────

def save_labels():
    """
    Buat file labels.txt — urutan harus sama persis dengan
    output index model (sesuai class_indices dari ImageDataGenerator).
    ImageDataGenerator mengurutkan kelas secara alfabetikal.
    """
    labels_path = os.path.join(TFLITE_DIR, "labels.txt")
    with open(labels_path, "w") as f:
        for name in CLASS_NAMES:  # sudah alfabetikal
            f.write(DISPLAY_NAMES[name] + "\n")

    print(f"\n🏷️  labels.txt disimpan: {labels_path}")
    print("   Isi:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"     [{i}] {DISPLAY_NAMES[name]}")

    # Buat juga versi JSON untuk konten info penyakit di app
    import json
    disease_info = {
        "Common_Rust": {
            "display_name" : "Common Rust (Karat Daun)",
            "penyebab"     : "Disebabkan oleh jamur Puccinia sorghi.",
            "gejala"       : [
                "Muncul pustul berwarna coklat kemerahan di permukaan daun.",
                "Pustul tersebar merata di seluruh permukaan daun.",
                "Daun menguning dan mengering pada infeksi berat.",
            ],
            "penanganan"   : [
                "Gunakan varietas jagung tahan karat.",
                "Aplikasikan fungisida berbahan aktif mancozeb atau propiconazole.",
                "Rotasi tanaman dengan tanaman non-inang.",
                "Hindari penanaman terlalu rapat.",
            ],
        },
        "Gray_Leaf_Spot": {
            "display_name" : "Gray Leaf Spot (Bercak Abu)",
            "penyebab"     : "Disebabkan oleh jamur Cercospora zeae-maydis.",
            "gejala"       : [
                "Bercak persegi panjang abu-abu atau coklat memanjang sejajar tulang daun.",
                "Bercak dikelilingi tepi berwarna kuning.",
                "Pada infeksi berat, daun mengering dari bawah ke atas.",
            ],
            "penanganan"   : [
                "Gunakan benih bersertifikat tahan Gray Leaf Spot.",
                "Rotasi tanaman minimal 2 musim.",
                "Aplikasikan fungisida strobilurin saat gejala awal muncul.",
                "Jaga kebersihan sisa tanaman di lahan.",
            ],
        },
        "Healthy": {
            "display_name" : "Healthy (Daun Sehat)",
            "penyebab"     : "-",
            "gejala"       : [
                "Daun berwarna hijau segar dan merata.",
                "Tidak ada bercak, pustul, atau perubahan warna abnormal.",
                "Pertumbuhan tanaman normal.",
            ],
            "penanganan"   : [
                "Pertahankan kondisi lahan: drainase baik dan kelembaban optimal.",
                "Pemupukan berimbang N-P-K sesuai kebutuhan tanaman.",
                "Lakukan monitoring rutin minimal seminggu sekali.",
            ],
        },
        "Northern_Leaf_Blight": {
            "display_name" : "Northern Leaf Blight (Hawar Daun)",
            "penyebab"     : "Disebabkan oleh jamur Exserohilum turcicum.",
            "gejala"       : [
                "Bercak memanjang berwarna hijau keabu-abuan hingga coklat.",
                "Bentuk bercak seperti cerutu, panjang 5–15 cm.",
                "Bercak dapat meluas dan menyebabkan daun mengering.",
            ],
            "penanganan"   : [
                "Gunakan benih tahan penyakit hawar daun.",
                "Rotasi tanaman dengan kacang-kacangan atau padi.",
                "Gunakan fungisida berbahan aktif azoxystrobin.",
                "Jaga kebersihan dan sanitasi lahan dari sisa tanaman.",
            ],
        },
    }

    json_path = os.path.join(TFLITE_DIR, "disease_info.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(disease_info, f, ensure_ascii=False, indent=2)
    print(f"   disease_info.json disimpan: {json_path}")
    print("   → Salin kedua file ini ke folder assets/ di project Android")


# ── Main ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🌽 JAGUNG SEHAT — TFLite Conversion Pipeline")
    print("=============================================")

    # Load model
    model = load_model()

    # Konversi semua format
    path_f32  = convert_float32(model)
    path_fp16 = convert_float16(model)
    path_int8 = convert_int8(model)

    # Persiapkan test generator untuk validasi
    datagen  = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)
    test_gen = datagen.flow_from_directory(
        os.path.join(DATA_DIR, "test"),
        target_size = (IMG_SIZE, IMG_SIZE),
        batch_size  = 1,
        shuffle     = False,
    )

    # Validasi ketiga model
    print("\n" + "=" * 50)
    print("🔍 VALIDASI SEMUA FORMAT")
    print("=" * 50)
    validate_tflite(path_f32,  model, test_gen)
    validate_tflite(path_fp16, model, test_gen)
    validate_tflite(path_int8, model, test_gen)

    # Ringkasan ukuran file
    print("\n📦 RINGKASAN UKURAN FILE")
    print("=" * 50)
    for path in [path_f32, path_fp16, path_int8]:
        size = os.path.getsize(path) / (1024 * 1024)
        name = Path(path).name
        rec  = " ← PAKAI INI" if "fp16" in name else ""
        print(f"  {name:<35} {size:.2f} MB{rec}")

    # Buat labels.txt dan disease_info.json
    save_labels()

    print("\n✅ Konversi selesai!")
    print("\n📱 File yang perlu disalin ke Android project:")
    print(f"  tflite/jagung_sehat_fp16.tflite  → app/src/main/assets/")
    print(f"  tflite/labels.txt                → app/src/main/assets/")
    print(f"  tflite/disease_info.json         → app/src/main/assets/")
    print("\n  Lanjut ke setup Android project (Hari 8).")
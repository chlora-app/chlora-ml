"""
Benchmark Isolation Forest terhadap metode deteksi anomali lain (B3-B6)
=========================================================================
Skripsi Chlora - Deteksi Anomali Lingkungan Budidaya Microgreens Lobak

Menjawab:
  B3 - Benchmark IF vs LOF, One-Class SVM, Elliptic Envelope
  B4 - Split data & skenario evaluasi identik untuk seluruh metode
  B5 - Precision, recall, F1, accuracy, FPR, FNR, PR-AUC, waktu inferensi,
       penggunaan memori
  B6 - Kondisi ketika Isolation Forest lebih baik/buruk dibanding baseline

CARA PAKAI
----------
1. Isi TRAIN_CSV_PATH dan EVAL_CSV_PATH di bawah.
2. (Opsional) Isi IFOREST_MODEL_PATH bila ingin memakai model
   chlora_iforest_v1 yang sudah dilatih, alih-alih melatih ulang.
3. Jalankan: python3 benchmark_anomaly_detection.py
4. Output: benchmark_results.csv, benchmark_summary.md, dan
   confusion matrix per metode di folder ./output/
"""

import json
import time
import tracemalloc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# =========================================================================
# 1. KONFIGURASI - SESUAIKAN BAGIAN INI
# =========================================================================

TRAIN_CSV_PATH = "dataset.csv"          # <-- ISI INI
EVAL_CSV_PATH = "eval.csv"

# Isi path model chlora_iforest_v1 (.pkl atau .joblib) bila ingin memakai
# model yang SUDAH DILATIH dan dipakai di Bab 4, alih-alih melatih ulang
# Isolation Forest dari nol. Sangat disarankan diisi, karena melatih ulang
# berisiko menghasilkan angka yang berbeda dari Bab 4 meskipun random_state
# sama, apabila data training yang dipakai tidak identik persis.
# Kosongkan ("" atau None) untuk melatih ulang dari TRAIN_CSV_PATH.
IFOREST_MODEL_PATH = "chlora_iforest_v1.pkl"  # <-- ISI INI, atau "" untuk skip

FEATURES = ["temperature", "humidity", "soil_moisture"]
GROUND_TRUTH_COL = "ground_truth"
ANOMALY_LABEL = "Data Anomaly"

# Proporsi anomali yang diharapkan model (harus SAMA untuk semua metode
# agar benchmark adil - lihat B4). Nilai ini harus sama dengan
# contamination yang dipakai chlora_iforest_v1.
CONTAMINATION = 0.025

# Kriteria cleansing data training (harus sama dengan yang dipakai untuk
# melatih chlora_iforest_v1 - lihat notebook iforest_analysis.ipynb dan
# Bab 4 sub-bab 4.2.3.2). Layer 1 membuang is_valid==False dan device_id
# 'sensor-test'; layer 1b membuang battery_level==0 (baterai habis,
# BUKAN dihitung sebagai "nilai sensor di luar rentang normal" - lihat
# koreksi Tabel 4.2.3); layer 2 membuang nilai di luar rentang wajar.
TRAIN_CLEAN_RULES = {
    "temperature": (15, 40),
    "humidity": (40, 100),
    "soil_moisture": (45, 100),
}
EXCLUDE_ZERO_BATTERY = True  # wajib True agar n_train == 23.126 sesuai Bab 4

OUTPUT_DIR = Path("./output")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# =========================================================================
# 2. MUAT DAN BERSIHKAN DATA
# =========================================================================

def load_and_clean_training_data(path: str) -> pd.DataFrame:
    """
    Memuat data training dan menerapkan two-layer cleaning yang sama
    dengan yang dipakai untuk melatih chlora_iforest_v1:
      layer 1: buang baris is_valid == False
      layer 2: buang baris di luar rentang TRAIN_CLEAN_RULES
    """
    df = pd.read_csv(path)

    n_before = len(df)

    # Layer 1: validator backend
    if "is_valid" in df.columns:
        df = df[df["is_valid"] == True]  # noqa: E712
    n_after_layer1 = len(df)

    # Layer 1b: buang device sensor-test bila ada
    if "device_id" in df.columns:
        df = df[df["device_id"] != "sensor-test"]

    # Layer 1c: buang baris battery_level == 0 (baterai habis / gangguan
    # konektivitas, bukan penyimpangan nilai sensor - lihat Tabel 4.2.3)
    if EXCLUDE_ZERO_BATTERY and "battery_level" in df.columns:
        df = df[df["battery_level"] > 0]
    n_after_battery = len(df)

    # Layer 2: rentang nilai wajar
    for col, (lo, hi) in TRAIN_CLEAN_RULES.items():
        if col in df.columns:
            df = df[(df[col] >= lo) & (df[col] <= hi)]
    n_after_layer2 = len(df)

    df = df.dropna(subset=FEATURES)
    n_final = len(df)

    print(f"[Data Training] awal={n_before} | setelah layer1={n_after_layer1} "
          f"| setelah buang battery=0 ={n_after_battery} "
          f"| setelah layer2={n_after_layer2} | setelah dropna={n_final}")

    return df.reset_index(drop=True)


def load_evaluation_data(path: str) -> pd.DataFrame:
    """
    Memuat data evaluasi dan menerapkan cleansing yang SAMA dengan yang
    dipakai untuk menghasilkan dataEvaluasi_labeled20.csv pada Bab 4
    (6.716 baris): buang is_valid==False, device_id=='sensor-test', dan
    battery_level==0. Tanpa langkah ini, jumlah baris evaluasi tidak akan
    cocok dengan Bab 4 dan TP/FN benchmark tidak bisa dibandingkan
    langsung dengan hasil Bab 4.
    """
    df = pd.read_csv(path)
    n_before = len(df)

    if "is_valid" in df.columns:
        df = df[df["is_valid"] == True]  # noqa: E712
    if "device_id" in df.columns:
        df = df[df["device_id"] != "sensor-test"]
    if EXCLUDE_ZERO_BATTERY and "battery_level" in df.columns:
        df = df[df["battery_level"] > 0]

    df = df.dropna(subset=FEATURES + [GROUND_TRUTH_COL])
    print(f"[Data Evaluasi] awal={n_before} | setelah cleansing & dropna={len(df)}")
    return df.reset_index(drop=True)


# =========================================================================
# 3. DEFINISI MODEL - DIKONFIGURASI AGAR SEBANDING (B4)
# =========================================================================

def build_models(contamination: float, random_state: int) -> dict:
    """
    Mengembalikan dict {nama_model: estimator}.

    Catatan kesetaraan (B4):
    - Semua model memakai parameter proporsi anomali yang identik
      (contamination / nu = CONTAMINATION).
    - Isolation Forest tidak sensitif terhadap skala fitur, tetapi tetap
      dipasang di atas StandardScaler yang sama agar seluruh metode
      diproses melalui satu pipeline preprocessing yang identik -
      menghindari perbedaan perlakuan yang bisa menjadi sumber bias.
    - LOF diset novelty=True agar bisa dilatih pada training set lalu
      dipakai memprediksi evaluation set (mode default LOF tidak
      mendukung predict terpisah, hanya fit_predict pada satu dataset).

    Isolation Forest di sini HANYA dipakai apabila IFOREST_MODEL_PATH
    kosong. Bila IFOREST_MODEL_PATH diisi, model chlora_iforest_v1 yang
    sudah dilatih akan dipakai langsung - lihat load_pretrained_iforest().
    """
    models = {
        "Isolation Forest": IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=random_state,
        ),
        "Local Outlier Factor": LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=True,
        ),
        "One-Class SVM": OneClassSVM(
            kernel="rbf",
            nu=contamination,
            gamma="scale",
        ),
        "Elliptic Envelope": EllipticEnvelope(
            contamination=contamination,
            random_state=random_state,
        ),
    }
    return models


def load_pretrained_iforest(path: str):
    """
    Memuat model chlora_iforest_v1 yang sudah dilatih (.pkl / .joblib).
    Mengembalikan None apabila path kosong/tidak valid, sehingga main()
    tahu harus melatih ulang sebagai fallback.

    Model yang disimpan bisa berupa estimator IsolationForest polos,
    atau berupa dict/Pipeline yang membungkusnya (tergantung cara
    penyimpanan pada notebook pelatihan). Fungsi ini mencoba menangani
    beberapa kemungkinan struktur yang umum dipakai.
    """
    if not path:
        return None

    p = Path(path)
    if not p.exists():
        print(f"[Peringatan] IFOREST_MODEL_PATH '{path}' tidak ditemukan, "
              f"Isolation Forest akan dilatih ulang dari TRAIN_CSV_PATH.")
        return None

    obj = joblib.load(p)

    # Kasus 1: langsung berupa estimator IsolationForest
    if isinstance(obj, IsolationForest):
        return obj

    # Kasus 2: dibungkus dict, ambil kunci umum yang mungkin dipakai
    if isinstance(obj, dict):
        for key in ("model", "iforest", "estimator", "clf"):
            if key in obj and isinstance(obj[key], IsolationForest):
                return obj[key]
        raise ValueError(
            f"File {path} berisi dict, tetapi kunci model IsolationForest "
            f"tidak ditemukan. Kunci yang tersedia: {list(obj.keys())}. "
            f"Sesuaikan load_pretrained_iforest() dengan struktur file ini."
        )

    # Kasus 3: sklearn Pipeline (scaler + model dalam satu objek).
    # Dikembalikan UTUH (bukan cuma langkah IsolationForest-nya), karena
    # Pipeline ini punya StandardScaler sendiri yang sudah di-fit pada
    # data training asli. Memakainya utuh dan memberi input MENTAH
    # (belum di-scale skrip ini) adalah cara paling aman menghindari
    # scaling ganda.
    if hasattr(obj, "steps"):
        step_names = [s[0] for s in obj.steps]
        print(f"[Info] Model termuat sebagai Pipeline dengan langkah: "
              f"{step_names}. Pipeline dipakai utuh (predict menerima "
              f"data mentah, TIDAK di-scale ulang oleh skrip ini) agar "
              f"tidak terjadi scaling ganda.")
        return obj

    raise ValueError(
        f"Struktur objek pada {path} tidak dikenali (tipe: {type(obj)}). "
        f"Sesuaikan load_pretrained_iforest() secara manual."
    )


# =========================================================================
# 4. EVALUASI
# =========================================================================

def get_continuous_score(model, X: np.ndarray) -> np.ndarray:
    """
    Mengambil skor kontinu untuk PR-AUC. Konvensi setiap metode berbeda,
    sehingga dinormalkan agar 'semakin tinggi = semakin anomali'.
    """
    name = type(model).__name__
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        # decision_function pada sklearn: skor rendah/negatif = anomali
        # dibalik tandanya agar konsisten (tinggi = anomali)
        return -raw
    if hasattr(model, "score_samples"):
        raw = model.score_samples(X)
        return -raw
    raise ValueError(f"Model {name} tidak memiliki fungsi skor kontinu")


def evaluate_model(name, model, needs_scaling, X_train, X_eval, y_true, scaler,
                    skip_fit=False):
    """Melatih satu model (kecuali skip_fit=True untuk model yang sudah
    dilatih sebelumnya, mis. chlora_iforest_v1), mengukur waktu & memori,
    lalu menghitung seluruh metrik yang diminta B5.

    needs_scaling=False dipakai khusus untuk Pipeline pretrained yang
    sudah punya StandardScaler sendiri di dalamnya - data mentah
    diberikan langsung, Pipeline yang menangani scaling secara internal.
    """

    Xtr = scaler.transform(X_train) if needs_scaling else X_train
    Xev = scaler.transform(X_eval) if needs_scaling else X_eval

    # --- waktu & memori saat fit ---
    # Untuk model pretrained (skip_fit=True), fit_time dilaporkan sebagai
    # 0 dan diberi catatan terpisah, karena waktu fit sesungguhnya sudah
    # dilaporkan pada Bab 4 (Gambar 4.2.9) saat model pertama kali dilatih.
    # PENTING: Bila model dimuat dari file yang dilatih pada data MENTAH
    # (belum di-scale) sementara Xtr di sini sudah di-scale, prediksinya
    # akan salah. Periksa notebook pelatihan asli - bila StandardScaler
    # dipakai sebelum .fit(), maka pemakaian scaler di sini sudah benar.
    if skip_fit:
        fit_time = float("nan")
        peak_fit = 0
    else:
        tracemalloc.start()
        t0 = time.perf_counter()
        model.fit(Xtr)
        fit_time = time.perf_counter() - t0
        _, peak_fit = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    # --- waktu & memori saat predict ---
    tracemalloc.start()
    t0 = time.perf_counter()
    y_pred_raw = model.predict(Xev)  # 1 = normal, -1 = anomali (konvensi sklearn)
    inference_time = time.perf_counter() - t0
    _, peak_predict = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    y_pred = (y_pred_raw == -1).astype(int)  # 1 = anomali, 0 = normal

    scores = get_continuous_score(model, Xev)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    pr_auc = average_precision_score(y_true, scores)

    n_eval = len(y_true)
    inference_time_per_sample_ms = (inference_time / n_eval) * 1000

    result = {
        "Model": name,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4),
        "Accuracy": round(accuracy, 4),
        "FPR": round(fpr, 4),
        "FNR": round(fnr, 4),
        "PR-AUC": round(pr_auc, 4),
        "Fit Time (s)": ("n/a (model pretrained)" if skip_fit else round(fit_time, 4)),
        "Inference Time Total (s)": round(inference_time, 4),
        "Inference Time per Sample (ms)": round(inference_time_per_sample_ms, 4),
        "Peak Memory Fit (MB)": round(peak_fit / 1e6, 2),
        "Peak Memory Predict (MB)": round(peak_predict / 1e6, 2),
    }

    np.save(OUTPUT_DIR / f"scores_{name.replace(' ', '_')}.npy", scores)
    np.save(OUTPUT_DIR / f"preds_{name.replace(' ', '_')}.npy", y_pred)

    return result


# =========================================================================
# 5. MAIN
# =========================================================================

def main():
    print("=" * 70)
    print("BENCHMARK DETEKSI ANOMALI - CHLORA")
    print("=" * 70)

    # --- Muat data ---
    df_train = load_and_clean_training_data(TRAIN_CSV_PATH)
    df_eval = load_evaluation_data(EVAL_CSV_PATH)

    X_train = df_train[FEATURES].values
    X_eval = df_eval[FEATURES].values
    y_true = (df_eval[GROUND_TRUTH_COL] == ANOMALY_LABEL).astype(int).values

    # DataFrame bernama kolom, khusus untuk model pretrained yang punya
    # scaler ber-feature_names_in_ sendiri. WAJIB dipakai (bukan X_eval
    # array polos) karena Pipeline pretrained bisa saja dilatih dengan
    # urutan kolom BERBEDA dari FEATURES di atas - sklearn akan menyusun
    # ulang otomatis berdasarkan nama kolom, menghindari salah pasang
    # nilai antarfitur yang tidak terdeteksi tanpa nama kolom.
    X_train_df = df_train[FEATURES]
    X_eval_df = df_eval[FEATURES]

    print(f"\nJumlah data training : {len(X_train)}")
    print(f"Jumlah data evaluasi  : {len(X_eval)}")
    print(f"Jumlah anomali (GT)   : {y_true.sum()} ({y_true.mean()*100:.2f}%)")

    # --- Scaler tunggal, dipakai bersama seluruh metode (B4) ---
    scaler = StandardScaler()
    scaler.fit(X_train)

    # --- Bangun & jalankan seluruh model ---
    models = build_models(CONTAMINATION, RANDOM_STATE)

    # Bila tersedia, ganti Isolation Forest dengan model chlora_iforest_v1
    # yang sudah dilatih, supaya angkanya konsisten dengan Bab 4 (bukan
    # hasil melatih ulang yang bisa berbeda meski random_state sama).
    pretrained_if = load_pretrained_iforest(IFOREST_MODEL_PATH)
    using_pretrained = pretrained_if is not None
    if using_pretrained:
        models["Isolation Forest"] = pretrained_if
        # Susun ulang kolom X_train_df/X_eval_df PERSIS sesuai urutan
        # feature_names_in_ milik scaler pada Pipeline pretrained, karena
        # sklearn memvalidasi urutan kolom secara ketat (bukan cuma nama).
        pipeline_scaler = pretrained_if.named_steps.get("scaler")
        if pipeline_scaler is not None and hasattr(pipeline_scaler, "feature_names_in_"):
            expected_order = list(pipeline_scaler.feature_names_in_)
            print(f"[Info] Menyusun ulang kolom sesuai urutan model pretrained: "
                  f"{expected_order}")
            X_train_df = X_train_df[expected_order]
            X_eval_df = X_eval_df[expected_order]
        print("[Info] Isolation Forest memakai model chlora_iforest_v1 "
              "yang sudah dilatih (bukan dilatih ulang).")
    else:
        print("[Info] Isolation Forest DILATIH ULANG dari TRAIN_CSV_PATH. "
              "Pastikan CSV training ini identik dengan yang dipakai "
              "melatih chlora_iforest_v1 di Bab 4, atau angkanya bisa "
              "sedikit berbeda.")

    results = []
    for name, model in models.items():
        print(f"\n[Menjalankan] {name} ...")
        is_pretrained_if = (name == "Isolation Forest" and using_pretrained)
        # Pipeline pretrained sudah punya scaler sendiri -> beri DataFrame
        # bernama kolom (bukan array polos) agar sklearn menyusun ulang
        # urutan fitur sesuai feature_names_in_ milik scaler tersebut.
        needs_scaling = not is_pretrained_if
        skip_fit = is_pretrained_if
        Xtr_arg = X_train_df if is_pretrained_if else X_train
        Xev_arg = X_eval_df if is_pretrained_if else X_eval
        res = evaluate_model(name, model, needs_scaling, Xtr_arg, Xev_arg, y_true,
                              scaler, skip_fit=skip_fit)
        results.append(res)
        print(f"  Precision={res['Precision']:.4f}  Recall={res['Recall']:.4f}  "
              f"F1={res['F1-Score']:.4f}  PR-AUC={res['PR-AUC']:.4f}")

    # --- Simpan hasil ---
    df_results = pd.DataFrame(results)
    df_results.to_csv(OUTPUT_DIR / "benchmark_results.csv", index=False)

    with open(OUTPUT_DIR / "benchmark_config.json", "w") as f:
        json.dump({
            "contamination": CONTAMINATION,
            "random_state": RANDOM_STATE,
            "features": FEATURES,
            "train_clean_rules": TRAIN_CLEAN_RULES,
            "n_train": len(X_train),
            "n_eval": len(X_eval),
            "n_anomaly_gt": int(y_true.sum()),
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("HASIL AKHIR")
    print("=" * 70)
    print(df_results.to_string(index=False))
    print(f"\nDisimpan ke: {OUTPUT_DIR.resolve()}")

    generate_markdown_summary(df_results)


def generate_markdown_summary(df_results: pd.DataFrame):
    """Menghasilkan tabel Markdown siap tempel ke Bab 4."""
    lines = ["# Ringkasan Hasil Benchmark\n"]
    cols = ["Model", "Precision", "Recall", "F1-Score", "Accuracy",
            "FPR", "FNR", "PR-AUC", "Inference Time per Sample (ms)"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, row in df_results.iterrows():
        vals = [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")

    (OUTPUT_DIR / "benchmark_summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
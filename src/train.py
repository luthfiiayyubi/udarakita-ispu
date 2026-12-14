"""
Langkah 2: Melatih dan membandingkan model prediksi kategori ISPU besok.

Cara pakai:
    python src/train.py
    python src/train.py --start 2021-01-01        # hanya pakai data mulai 2021 (ada PM2.5)
    python src/train.py --test-start 2024-01-01   # atur sendiri awal periode uji

Hasil:
    models/model.joblib          -> model terbaik + daftar fitur
    reports/metrics.json         -> angka evaluasi semua model
    reports/perbandingan_model.csv
    reports/confusion_matrix.png
    reports/feature_importance.png
"""
from pathlib import Path
import argparse, json, sys

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features, feature_columns, LABELS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "ispu_clean.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def get_models(seed=42):
    return {
        "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Decision Tree": make_pipeline(SimpleImputer(strategy="median"),
                                       DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=seed)),
        "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                              class_weight="balanced", n_jobs=-1, random_state=seed)),
        # Gradient boosting bawaan scikit-learn (setara XGBoost/LightGBM, tanpa library tambahan)
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                            class_weight="balanced", random_state=seed),
    }


def evaluate(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
        "precision_tidak_sehat": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "recall_tidak_sehat": round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None, help="pakai data mulai tanggal ini (YYYY-MM-DD)")
    ap.add_argument("--test-start", default=None, help="awal periode uji (default: 20%% data terakhir)")
    args = ap.parse_args()

    df = pd.read_csv(DATA, parse_dates=["tanggal"])
    if args.start:
        df = df[df["tanggal"] >= args.start]
    # Kalau PM2.5 hampir kosong di periode ini, jangan dipakai sebagai fitur
    pollutants = ["pm10", "pm25", "so2", "co", "o3", "no2", "max"]
    if df["pm25"].isna().mean() > 0.5:
        pollutants.remove("pm25")
        print("Catatan: PM2.5 >50% kosong pada periode ini -> tidak dipakai sebagai fitur.")

    feats = build_features(df, pollutants)
    labeled = feats.dropna(subset=["target"]).copy()
    labeled["target"] = labeled["target"].astype(int)
    cols = feature_columns(feats)

    # ---- Split BERDASARKAN WAKTU (bukan acak) ----
    test_start = pd.Timestamp(args.test_start) if args.test_start else \
        labeled["tanggal"].quantile(0.8).normalize()
    train = labeled[labeled["tanggal"] < test_start]
    test = labeled[labeled["tanggal"] >= test_start]
    Xtr, ytr, Xte, yte = train[cols], train["target"], test[cols], test["target"]
    print(f"Train: {train['tanggal'].min().date()} s/d {train['tanggal'].max().date()} ({len(train)} baris)")
    print(f"Test : {test['tanggal'].min().date()} s/d {test['tanggal'].max().date()} ({len(test)} baris)")
    print(f"Proporsi 'Tidak Sehat' -> train {ytr.mean():.1%}, test {yte.mean():.1%}\n")

    results = {}
    # Baseline tanpa ML: "kategori besok = kategori hari ini"
    base_pred = test["tidak_sehat_hari_ini"].fillna(0).astype(int)
    results["Baseline (besok = hari ini)"] = evaluate(yte, base_pred)

    fitted = {}
    for name, model in get_models().items():
        model.fit(Xtr, ytr)
        fitted[name] = model
        results[name] = evaluate(yte, model.predict(Xte))

    table = pd.DataFrame(results).T.sort_values("f1_macro", ascending=False)
    print(table.to_string(), "\n")

    best_name = table.drop(index="Baseline (besok = hari ini)").index[0]
    best = fitted[best_name]
    y_pred = best.predict(Xte)
    print(f"Model terbaik (berdasarkan F1-macro): {best_name}\n")
    print(classification_report(yte, y_pred, target_names=LABELS, digits=3))

    REPORTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "perbandingan_model.csv")

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(yte, y_pred), display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {best_name}")
    fig.tight_layout(); fig.savefig(REPORTS / "confusion_matrix.png", dpi=150); plt.close(fig)

    # Feature importance (permutation importance pada data uji)
    pi = permutation_importance(best, Xte, yte, n_repeats=5, random_state=42,
                                scoring="f1_macro", n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#3b7dd8")
    ax.set_title("15 Fitur Paling Berpengaruh (permutation importance)")
    ax.set_xlabel("Penurunan F1 jika fitur diacak")
    fig.tight_layout(); fig.savefig(REPORTS / "feature_importance.png", dpi=150); plt.close(fig)

    # Simpan model + info yang dibutuhkan aplikasi
    medians = train[cols].median(numeric_only=True).to_dict()
    joblib.dump({"model": best, "model_name": best_name, "features": cols,
                 "pollutants": pollutants, "importance": imp.to_dict(),
                 "train_medians": medians, "test_start": str(test_start.date())},
                MODELS / "model.joblib", compress=3)  # dikompres supaya < 25 MB (batas upload GitHub)
    with open(REPORTS / "metrics.json", "w") as f:
        json.dump({"model_terbaik": best_name, "periode_uji_mulai": str(test_start.date()),
                   "n_train": len(train), "n_test": len(test), "hasil": results}, f, indent=2)
    print(f"Model tersimpan di {MODELS / 'model.joblib'}")
    print(f"Laporan & grafik tersimpan di {REPORTS}/")


if __name__ == "__main__":
    main()

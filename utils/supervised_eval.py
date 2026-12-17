"""Evaluasi dan visualisasi hasil supervised learning."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

# Background grafik gelap (samain dengan tema Streamlit), tulisan putih
BG = "#0E1117"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": "white", "axes.labelcolor": "white", "axes.edgecolor": "white",
    "xtick.color": "white", "ytick.color": "white",
    "legend.facecolor": BG, "legend.edgecolor": "white",
})


def hitung_metrik(task, y_test, y_pred):
    """Return dict {nama metrik: nilai}. task: 'classification' / 'regression'."""
    if task == "classification":
        y_test, y_pred = _label(y_test), _label(y_pred)
        opsi = {"average": "weighted", "zero_division": 0}
        return {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, **opsi),
            "Recall": recall_score(y_test, y_pred, **opsi),
            "F1-Score": f1_score(y_test, y_pred, **opsi),
        }
    if task == "regression":
        mse = mean_squared_error(y_test, y_pred)
        return {
            "MAE": mean_absolute_error(y_test, y_pred),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": r2_score(y_test, y_pred) if len(y_test) > 1 else np.nan,
        }
    raise ValueError(f"task tidak dikenal: {task}")


def tabel_prediksi(task, y_test, y_pred, X_test=None):
    """DataFrame berisi fitur (jika ada), nilai aktual, dan prediksi."""
    if X_test is not None:
        df = pd.DataFrame(X_test).reset_index(drop=True).copy()
    else:
        df = pd.DataFrame(index=range(len(y_test)))
    aktual, prediksi = np.asarray(y_test).ravel(), np.asarray(y_pred).ravel()
    df["Aktual"] = aktual
    df["Prediksi"] = prediksi
    if task == "classification":
        df["Benar"] = _label(aktual) == _label(prediksi)
    else:
        df["Error"] = aktual - prediksi
    return df


def buat_grafik(task, y_test, y_pred):
    """Return list of (judul, figure matplotlib)."""
    if task == "classification":
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            _label(y_test), _label(y_pred), ax=ax, cmap="YlOrBr", colorbar=False,
            xticks_rotation=45,
        )
        ax.set(xlabel="Prediksi", ylabel="Aktual")
        fig.tight_layout()
        return [("Confusion Matrix", fig)]

    aktual = np.asarray(y_test, dtype=float).ravel()
    prediksi = np.asarray(y_pred, dtype=float).ravel()

    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.scatter(aktual, prediksi, alpha=0.6)
    batas = [min(aktual.min(), prediksi.min()), max(aktual.max(), prediksi.max())]
    ax1.plot(batas, batas, "r--", label="Prediksi sempurna")
    ax1.set(xlabel="Aktual", ylabel="Prediksi")
    ax1.legend()
    fig1.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.scatter(prediksi, aktual - prediksi, alpha=0.6)
    ax2.axhline(0, color="red", linestyle="--")
    ax2.set(xlabel="Prediksi", ylabel="Residual (aktual - prediksi)")
    fig2.tight_layout()

    return [("Aktual vs Prediksi", fig1), ("Residual Plot", fig2)]


def _label(y):
    # Disamakan ke string supaya label campuran (angka/teks) tidak error
    return np.asarray(y).ravel().astype(str)


def ambil_hasil_supervised(res):
    """Ubah st.session_state['sup_result'] (dari 2_Supervised.py) ke format halaman Results."""
    if res is None:
        return None
    df = res["pred_df"]
    kol_aktual = f"{res['target']}_aktual"
    kol_prediksi = f"{res['target']}_prediksi"
    bukan_fitur = [kol_aktual, kol_prediksi, "benar", "error"]
    return {
        "task": res["task"],
        "model_name": res["algo"],
        "y_test": df[kol_aktual],
        "y_pred": df[kol_prediksi],
        "X_test": df.drop(columns=bukan_fitur, errors="ignore"),
    }

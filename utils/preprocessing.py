"""
utils/preprocessing.py
Fungsi preprocessing yang DIPANGGIL oleh halaman Supervised & Unsupervised.
File ini tidak punya tampilan (UI), hanya fungsi.

Cara pakai (contoh di halaman Supervised):
    from utils.preprocessing import split_columns, clean_categorical, build_preprocessor
    num_cols, cat_cols = split_columns(X)
    X = clean_categorical(X, cat_cols)
    prep = build_preprocessor(num_cols, cat_cols)

Cara pakai (contoh di halaman Unsupervised):
    from utils.preprocessing import prepare_clustering_matrix
    X_scaled = prepare_clustering_matrix(df, fitur_terpilih)
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def replace_inf(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah nilai tak hingga (inf) menjadi NaN agar bisa diisi imputer."""
    return df.replace([np.inf, -np.inf], np.nan)


def split_columns(df: pd.DataFrame, cols=None):
    """Pisahkan kolom menjadi (numerik, kategorik)."""
    cols = list(df.columns) if cols is None else list(cols)
    num = [
        c for c in cols
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    cat = [c for c in cols if c not in num]
    return num, cat


def clean_categorical(X: pd.DataFrame, cat_cols) -> pd.DataFrame:
    """Samakan tipe kolom kategorik menjadi string (NaN tetap NaN agar bisa diisi)."""
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].where(X[c].isna(), X[c].astype(str)).astype(object)
    return X


def build_preprocessor(num_cols, cat_cols, scale=True) -> ColumnTransformer:
    """
    Preprocessing untuk supervised learning:
      - numerik   : isi missing dengan median -> standarisasi (opsional)
      - kategorik : isi missing dengan modus  -> one-hot encoding
    Dipakai di dalam Pipeline bersama model, sehingga fit hanya pada data training
    (tidak ada data leakage).
    """
    transformers = []
    if num_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), list(num_cols)))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers)


def prepare_clustering_matrix(df: pd.DataFrame, features, scale=True) -> np.ndarray:
    """
    Preprocessing untuk clustering (hanya fitur numerik):
    ubah ke angka -> isi missing dengan median -> standarisasi (opsional).
    Mengembalikan array numpy siap dipakai KMeans, DBSCAN, dll.
    """
    X = replace_inf(df[list(features)].apply(pd.to_numeric, errors="coerce"))
    kosong = [c for c in X.columns if X[c].notna().sum() == 0]
    if kosong:
        raise ValueError(f"Fitur tidak punya nilai numerik valid: {', '.join(kosong)}")
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps).fit_transform(X)

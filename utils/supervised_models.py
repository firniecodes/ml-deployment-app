import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

TASKS = {"Klasifikasi": "classification", "Regresi": "regression"}
ALGORITHMS = {
    "classification": ["SVM", "Decision Tree", "Random Forest", "AdaBoost"],
    "regression": ["SVR", "Regression Tree", "Random Forest", "AdaBoost"],
}
SPLIT_OPTIONS = {
    "80% Training : 20% Testing": 0.2,
    "70% Training : 30% Testing": 0.3,
    "60% Training : 40% Testing": 0.4,
}
# parameter yang ditampilkan di kotak JSON (Detail Metrik)
HYPER_KEYS = {
    "C", "kernel", "max_iter", "epsilon", "criterion", "max_depth",
    "min_samples_split", "n_estimators", "learning_rate", "random_state",
}


# ================================================================ preprocessing
def replace_inf(df: pd.DataFrame) -> pd.DataFrame:
    """Ganti nilai tak hingga dengan NaN."""
    return df.replace([np.inf, -np.inf], np.nan)


def split_columns(df: pd.DataFrame, features=None):
    """Kembalikan (kolom numerik, kolom kategorik)."""
    X = df if features is None else df[features]
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return num, cat


def clean_categorical(X: pd.DataFrame, cat_cols: list) -> pd.DataFrame:
    """Ubah kolom kategorik jadi string dan isi nilai kosong dengan 'Unknown'."""
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype(str).fillna("Unknown")
    return X


def make_preprocessor(num_cols: list, cat_cols: list) -> ColumnTransformer:
    """Imputasi + scaling untuk numerik, imputasi + one-hot untuk kategorik."""
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])


# ================================================================ logika ML
def detect_task(series: pd.Series) -> str:
    """Tebak jenis kasus dari variabel target."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "classification"
    s = series.dropna()
    is_integer = bool(np.all(np.isclose(s, np.round(s)))) if len(s) else False
    return "classification" if (s.nunique() <= 10 and is_integer) else "regression"


def build_model(task: str, algo: str, p: dict, seed: int):
    """Buat objek model sesuai algoritma dan parameter."""
    depth = p.get("max_depth") or None  # 0 berarti tanpa batas
    if task == "classification":
        if algo == "SVM":
            return SVC(C=p["C"], kernel=p["kernel"], max_iter=p["max_iter"], random_state=seed)
        if algo == "Decision Tree":
            return DecisionTreeClassifier(max_depth=depth, min_samples_split=p["min_samples_split"], random_state=seed)
        if algo == "Random Forest":
            return RandomForestClassifier(
                n_estimators=p["n_estimators"], max_depth=depth,
                min_samples_split=p["min_samples_split"], random_state=seed, n_jobs=1,
            )
        if algo == "AdaBoost":
            return AdaBoostClassifier(
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=seed,
            )
    else:
        if algo == "SVR":
            return SVR(C=p["C"], kernel=p["kernel"], epsilon=p["epsilon"], max_iter=p["max_iter"])
        if algo == "Regression Tree":
            return DecisionTreeRegressor(max_depth=depth, min_samples_split=p["min_samples_split"], random_state=seed)
        if algo == "Random Forest":
            return RandomForestRegressor(
                n_estimators=p["n_estimators"], max_depth=depth,
                min_samples_split=p["min_samples_split"], random_state=seed, n_jobs=1,
            )
        if algo == "AdaBoost":
            return AdaBoostRegressor(
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=seed,
            )
    raise ValueError(f"Algoritma tidak dikenal: {algo}")


def get_importance(pipe: Pipeline):
    """Kembalikan (DataFrame, label) tingkat kepentingan fitur, atau None jika tidak tersedia."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    try:
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    except Exception:
        return None
    if hasattr(model, "feature_importances_"):
        vals, label = model.feature_importances_, "Feature importance"
    elif hasattr(model, "coef_"):
        vals, label = np.abs(np.atleast_2d(model.coef_)).mean(axis=0), "|Koefisien| rata-rata"
    else:
        return None
    if len(vals) != len(names):
        return None
    imp = pd.DataFrame({"Fitur": names, "Nilai": vals}).sort_values("Nilai", ascending=False).head(20)
    return imp, label


def build_report(y_true, y_pred, classes) -> pd.DataFrame:
    """Classification report sebagai tabel (satu baris per kelas + rata-rata)."""
    rep = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    rows = []
    for k, v in rep.items():
        if isinstance(v, dict):
            rows.append({
                "Kelas": str(k), "Precision": v["precision"], "Recall": v["recall"],
                "F1-Score": v["f1-score"], "Support (Jumlah)": int(v["support"]),
            })
        else:  # baris accuracy berupa angka tunggal
            rows.append({
                "Kelas": str(k), "Precision": np.nan, "Recall": np.nan,
                "F1-Score": v, "Support (Jumlah)": len(y_true),
            })
    return pd.DataFrame(rows)


def train_and_evaluate(df, target, features, task, algo, params, test_size, seed=42) -> dict:
    """Latih model pada data training, lalu evaluasi pada data testing."""
    features = [f for f in features if f != target]
    if not features:
        raise ValueError("Pilih minimal satu fitur (selain variabel target).")

    data = replace_inf(df[features + [target]].copy()).dropna(subset=[target])
    y, X = data[target], data[features]
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce")
        ok = y.notna()
        X, y = X[ok], y[ok]
    else:
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("Variabel target klasifikasi harus memiliki minimal 2 kelas.")
    if len(X) < 10:
        raise ValueError("Jumlah observasi valid terlalu sedikit (minimal 10).")

    num_cols, cat_cols = split_columns(X)
    X = clean_categorical(X, cat_cols)

    strat = y if (task == "classification" and y.value_counts().min() >= 2) else None
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)

    model = build_model(task, algo, params, seed)
    pipe = Pipeline([("prep", make_preprocessor(num_cols, cat_cols)), ("model", model)])
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)

    res = {
        "task": task, "algo": algo, "params": params, "target": target, "features": features,
        "test_size": test_size, "n_train": len(X_tr), "n_test": len(X_te),
        "hyper": {k: v for k, v in model.get_params(deep=False).items() if k in HYPER_KEYS},
    }

    pred_df = X_te.copy()
    pred_df.insert(0, "row_id", X_te.index)
    pred_df[f"{target}_aktual"] = y_te.values
    pred_df[f"{target}_prediksi"] = y_pred

    if task == "classification":
        classes = list(pipe.named_steps["model"].classes_)
        metrics = {
            "Accuracy": accuracy_score(y_te, y_pred),
            "Precision (weighted)": precision_score(y_te, y_pred, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(y_te, y_pred, average="weighted", zero_division=0),
            "F1-score (weighted)": f1_score(y_te, y_pred, average="weighted", zero_division=0),
        }
        if len(classes) == 2:
            step = pipe.named_steps["model"]
            score = None
            if hasattr(step, "predict_proba"):
                score = pipe.predict_proba(X_te)[:, 1]
            elif hasattr(step, "decision_function"):
                score = pipe.decision_function(X_te)
            if score is not None:
                pos = (y_te.values == classes[1]).astype(int)
                res["roc_y"] = pos
                res["roc_score"] = score
                metrics["ROC-AUC"] = roc_auc_score(pos, score)
        res["classes"] = classes
        res["cm"] = confusion_matrix(y_te, y_pred, labels=classes)
        res["report"] = build_report(y_te, y_pred, classes)
        pred_df["benar"] = (y_te.values == y_pred)
    else:
        mse = mean_squared_error(y_te, y_pred)
        metrics = {
            "R²": r2_score(y_te, y_pred),
            "MAE": mean_absolute_error(y_te, y_pred),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
        }
        pred_df["error"] = y_te.values - y_pred

    res["metrics"] = metrics
    res["pred_df"] = pred_df.reset_index(drop=True)
    res["importance"] = get_importance(pipe)
    return res
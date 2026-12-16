
"""Modul clustering untuk Unsupervised Learning."""

import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ALGORITHMS = {
    "K-Means": "Dasar",
    "Agglomerative (Hierarchical)": "Dasar",
    "DBSCAN": "Advanced",
    "Gaussian Mixture Model (GMM)": "Advanced",
}


# =====================================================
# Persiapan data
# =====================================================

def prepare_matrix(df, features, scale=True):
    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    empty = [c for c in features if X[c].notna().sum() == 0]

    if empty:
        raise ValueError(
            f"Fitur tidak memiliki nilai numerik valid: {', '.join(empty)}"
        )

    steps = [
        ("imp", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(("sc", StandardScaler()))

    pipeline = Pipeline(steps)

    return pipeline.fit_transform(X)


# =====================================================
# Pembuatan model
# =====================================================

def build_model(algo, params, seed=42):

    if algo == "K-Means":
        return KMeans(
            n_clusters=params["k"],
            n_init=10,
            max_iter=params["max_iter"],
            random_state=seed
        )

    elif algo == "Agglomerative (Hierarchical)":
        return AgglomerativeClustering(
            n_clusters=params["k"],
            linkage=params["linkage"]
        )

    elif algo == "DBSCAN":
        return DBSCAN(
            eps=params["eps"],
            min_samples=params["min_samples"]
        )

    elif algo == "Gaussian Mixture Model (GMM)":
        return GaussianMixture(
            n_components=params["k"],
            covariance_type=params["covariance_type"],
            random_state=seed
        )

    else:
        raise ValueError(f"Algoritma tidak dikenal: {algo}")


# =====================================================
# Evaluasi clustering
# =====================================================

def evaluate_clusters(X, labels):

    mask = labels != -1
    n_clusters = len(set(labels[mask]))

    metrics = {
        "Jumlah cluster": n_clusters,
        "Jumlah noise": int((~mask).sum()),
        "Silhouette": None,
        "Davies-Bouldin": None,
        "Calinski-Harabasz": None
    }

    if n_clusters >= 2 and mask.sum() > n_clusters:

        metrics["Silhouette"] = float(
            silhouette_score(X[mask], labels[mask])
        )

        metrics["Davies-Bouldin"] = float(
            davies_bouldin_score(X[mask], labels[mask])
        )

        metrics["Calinski-Harabasz"] = float(
            calinski_harabasz_score(X[mask], labels[mask])
        )

    return metrics


# =====================================================
# Menjalankan clustering
# =====================================================

def run_clustering(df, features, algo, params, scale=True, seed=42):

    if len(features) < 2:
        raise ValueError("Pilih minimal 2 fitur numerik untuk clustering.")

    X = prepare_matrix(df, features, scale)

    model = build_model(algo, params, seed)
    labels = np.asarray(model.fit_predict(X))

    metrics = evaluate_clusters(X, labels)

    if algo == "K-Means":
        metrics["Inertia (WCSS)"] = float(model.inertia_)

    if algo.startswith("Gaussian"):
        metrics["BIC"] = float(model.bic(X))
        metrics["AIC"] = float(model.aic(X))

    pca = PCA(n_components=2, random_state=seed)
    pcs = pca.fit_transform(X)

    output = df.copy()
    output["Cluster"] = labels

    profile = output.groupby("Cluster")[features].mean().round(3)
    profile.insert(
        0,
        "Jumlah anggota",
        output.groupby("Cluster").size()
    )

    return {
        "algo": algo,
        "params": params,
        "features": features,
        "scale": scale,
        "labels": labels,
        "metrics": metrics,
        "pcs": pcs,
        "explained": pca.explained_variance_ratio_,
        "df_out": output,
        "profile": profile
    }


# =====================================================
# Pemilihan jumlah cluster (Elbow & Silhouette)
# =====================================================

def k_selection(
    df,
    features,
    k_min=2,
    k_max=10,
    scale=True,
    seed=42
):

    X = prepare_matrix(df, features, scale)

    k_max = min(k_max, len(X) - 1)

    rows = []

    for k in range(k_min, k_max + 1):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=seed
        )

        model.fit(X)

        rows.append({
            "k": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(X, model.labels_)
        })

    return pd.DataFrame(rows)


# =====================================================
# Visualisasi hasil clustering
# =====================================================

def _cluster_names(labels):
    return [
        "Noise" if label == -1 else f"Cluster {label}"
        for label in labels
    ]


def _order(names):
    return sorted(
        set(names),
        key=lambda x: (
            x == "Noise",
            int(x.split()[-1]) if x != "Noise" else 0
        )
    )


def _color_map(order):

    palette = px.colors.qualitative.Set2 + px.colors.qualitative.Dark24

    cmap = {}
    i = 0

    for name in order:

        if name == "Noise":
            cmap[name] = "#9CA3AF"
        else:
            cmap[name] = palette[i % len(palette)]
            i += 1

    return cmap


def render_clustering_result(res):

    metrics = res["metrics"]

    fmt = lambda value, d=4: (
        "N/A" if value is None else f"{value:.{d}f}"
    )

    import streamlit as st

    st.markdown(
        f"**Algoritma:** {res['algo']} | "
        f"**Fitur:** {', '.join(res['features'])}"
    )

    c = st.columns(5)

    c[0].metric("Jumlah cluster", metrics["Jumlah cluster"])

    c[1].metric(
        "Silhouette ↑",
        fmt(metrics["Silhouette"])
    )

    c[2].metric(
        "Davies-Bouldin ↓",
        fmt(metrics["Davies-Bouldin"])
    )

    c[3].metric(
        "Calinski-Harabasz ↑",
        fmt(metrics["Calinski-Harabasz"], 2)
    )

    c[4].metric("Noise", metrics["Jumlah noise"])

    extra = {
        k: v for k, v in metrics.items()
        if k in ("Inertia (WCSS)", "BIC", "AIC")
    }

    if extra:
        st.caption(
            " | ".join(
                f"{k}: {v:,.2f}" for k, v in extra.items()
            )
        )

    if metrics["Silhouette"] is None:
        st.warning(
            "Metrik evaluasi tidak dapat dihitung karena "
            "cluster yang terbentuk kurang dari 2. Ubah parameter."
        )

    names = _cluster_names(res["labels"])
    order = _order(names)
    cmap = _color_map(order)

    t1, t2, t3 = st.tabs([
        "Visualisasi",
        "Keanggotaan Cluster",
        "Profil Cluster"
    ])

    with t1:

        mode = st.radio(
            "Sumbu visualisasi",
            ["PCA (2 komponen)", "Pilih 2 fitur asli"],
            horizontal=True,
            key="uns_axes"
        )

        if mode.startswith("PCA"):

            plot = pd.DataFrame(
                res["pcs"],
                columns=["PC1", "PC2"]
            )

            xl, yl = "PC1", "PC2"

            ev = res["explained"]

            title = (
                f"Hasil clustering (PCA, "
                f"varians terjelaskan {ev.sum() * 100:.1f}%)"
            )

        else:

            a, b = st.columns(2)

            xl = a.selectbox(
                "Sumbu X",
                res["features"],
                index=0,
                key="uns_x"
            )

            yl = b.selectbox(
                "Sumbu Y",
                res["features"],
                index=1,
                key="uns_y"
            )

            plot = res["df_out"][[xl, yl]].reset_index(drop=True)

            title = f"Hasil clustering ({xl} vs {yl})"

        plot["Cluster"] = names

        st.plotly_chart(
            px.scatter(
                plot,
                x=xl,
                y=yl,
                color="Cluster",
                category_orders={"Cluster": order},
                color_discrete_map=cmap,
                title=title,
                opacity=0.8
            ),
            width="stretch"
        )

        sizes = (
            pd.Series(names)
            .value_counts()
            .reindex(order)
            .reset_index()
        )

        sizes.columns = ["Cluster", "Jumlah"]

        st.plotly_chart(
            px.bar(
                sizes,
                x="Cluster",
                y="Jumlah",
                color="Cluster",
                color_discrete_map=cmap,
                text="Jumlah",
                title="Ukuran tiap cluster"
            ),
            width="stretch"
        )

    with t2:

        st.caption(
            "Dataset asli dengan tambahan kolom Cluster "
            "(-1 = noise pada DBSCAN)."
        )

        st.dataframe(res["df_out"], width="stretch")

    with t3:

        st.caption(
            "Rata-rata nilai tiap fitur per cluster (skala asli)."
        )

        st.dataframe(res["profile"], width="stretch")

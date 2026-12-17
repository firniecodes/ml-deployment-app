"""Modul clustering untuk Unsupervised Learning."""
import numpy as np
import pandas as pd
import plotly.express as px
import skfuzzy as fuzz

from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ALGORITHMS = [
    "K-Means",
    "Agglomerative (Hierarchical)",
    "DBSCAN",
    "Gaussian Mixture Model (GMM)",
    "Fuzzy C-Means (FCM)",]

# Persiapan data dan standarisasi
def prepare_matrix(df, features, scale=True):
    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    empty = [c for c in features if X[c].notna().sum() == 0]
    if empty:
        raise ValueError(f"Fitur tidak memiliki nilai numerik valid: {', '.join(empty)}")
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    pipeline = Pipeline(steps)
    return pipeline.fit_transform(X)

# Pembuatan model clustering berdasarkan algoritma
def build_model(algo, params, seed=42):
    if algo == "K-Means":
        return KMeans(n_clusters=params["k"], n_init=10, max_iter=params["max_iter"], random_state=seed)
    elif algo == "Agglomerative (Hierarchical)":
        return AgglomerativeClustering(n_clusters=params["k"], linkage=params["linkage"])
    elif algo == "DBSCAN":
        return DBSCAN(eps=params["eps"], min_samples=params["min_samples"])
    elif algo == "Gaussian Mixture Model (GMM)":
        return GaussianMixture(n_components=params["k"], covariance_type=params["covariance_type"], random_state=seed)
    else:
        raise ValueError(f"Algoritma tidak dikenal: {algo}")

# Evaluasi hasil clustering menggunakan metrik
def evaluate_clusters(X, labels):
    mask = labels != -1
    valid_labels = labels[mask]
    n_clusters = len(np.unique(valid_labels))
    metrics = {
        "Jumlah cluster": n_clusters,
        "Jumlah noise": int((~mask).sum()),
        "Silhouette": None,
        "Davies-Bouldin": None,
        "Calinski-Harabasz": None}
    if n_clusters >= 2 and mask.sum() > n_clusters:
        metrics["Silhouette"] = float(silhouette_score(X[mask], valid_labels))
        metrics["Davies-Bouldin"] = float(davies_bouldin_score(X[mask], valid_labels))
        metrics["Calinski-Harabasz"] = float(calinski_harabasz_score(X[mask], valid_labels))
    return metrics

# Menjalankan clustering dan menghasilkan profil cluster
def run_clustering(df, features, algo, params, scale=True, seed=42):
    if len(features) < 2:
        raise ValueError("Pilih minimal 2 fitur numerik untuk clustering.")
    if "Cluster" in features:
        raise ValueError("Ganti nama kolom 'Cluster' sebelum dipakai sebagai fitur.")
    X = prepare_matrix(df, features, scale)
    if algo == "Fuzzy C-Means (FCM)":
        if params["k"] >= len(X):
            raise ValueError("Jumlah cluster harus lebih kecil dari jumlah data.")
        if params["m"] <= 1:
            raise ValueError("Nilai fuzziness (m) harus lebih dari 1.")
    if algo == "Fuzzy C-Means (FCM)":
        rng = np.random.default_rng(seed)
        init = rng.random((params["k"], len(X)))
        init = init / init.sum(axis=0)
        centers, membership, _, _, _, _, fpc = fuzz.cluster.cmeans(X.T, c=params["k"], m=params["m"], error=params["error"], maxiter=params["max_iter"], init=init)
        labels = np.argmax(membership, axis=0)
        metrics = evaluate_clusters(X, labels)
        metrics["Fuzzy Partition Coefficient"] = float(fpc)
    else:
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
    output = df.rename(columns={"Cluster": "Cluster_asli"})
    output["Cluster"] = labels
    profile = output.groupby("Cluster")[features].mean().round(3)
    profile.insert(0, "Jumlah anggota", output.groupby("Cluster").size())
    return {
        "algo": algo,
        "params": params,
        "features": features,
        "scale": scale,
        "labels": labels,
        "membership": membership if algo == "Fuzzy C-Means (FCM)" else None,
        "metrics": metrics,
        "pcs": pcs,
        "explained": pca.explained_variance_ratio_,
        "df_out": output,
        "profile": profile}

# Menentukan jumlah cluster menggunakan Elbow dan Silhouette
def k_selection(df, features, k_min=2, k_max=10, scale=True, seed=42):
    X = prepare_matrix(df, features, scale)
    k_max = min(k_max, len(X) - 1)
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        model.fit(X)
        rows.append({
            "k": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(X, model.labels_)})
    return pd.DataFrame(rows)

# Palet warna (disamakan dengan halaman Supervised Learning)
ORANYE, GELAP, COKELAT = "#F5A623", "#1E1E1F", "#6B4D0A"
WARNA = [ORANYE, GELAP, COKELAT, "#FFD27F", "#8C8C8C", "#C77D0A", "#4A4A4C", "#FFB743",
         "#3A2A05", "#D0D0D0", "#A86B00", "#FFE4B0", "#666668", "#B8860B", "#2F2F31"]

# Mengatur nama, urutan, dan warna cluster
def _cluster_names(labels):
    return ["Noise" if label == -1 else f"Cluster {label}" for label in labels]

def _order(names):
    return sorted(set(names), key=lambda x: (x == "Noise", int(x.split()[-1]) if x != "Noise" else 0))

def _color_map(order):
    cmap = {}
    i = 0
    for name in order:
        if name == "Noise":
            cmap[name] = "#B5B5B5"
        else:
            cmap[name] = WARNA[i % len(WARNA)]
            i += 1
    return cmap

def gaya_grafik(fig):
    fig.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#111111"),
                      margin=dict(l=20, r=20, t=55, b=20))
    fig.update_xaxes(gridcolor="#EEEEEE", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#EEEEEE", zeroline=False, automargin=True)
    return fig

# Menampilkan hasil evaluasi dan visualisasi clustering
def render_clustering_result(res):
    from html import escape
    import streamlit as st

    metrics = res["metrics"]
    fmt = lambda value, d=4: ("N/A" if value is None else f"{value:,.{d}f}")
    lain = [("Jumlah cluster", metrics["Jumlah cluster"]),
            ("Davies-Bouldin ↓", fmt(metrics["Davies-Bouldin"])),
            ("Calinski-Harabasz ↑", fmt(metrics["Calinski-Harabasz"], 2)),
            ("Noise", metrics["Jumlah noise"])]
    for nama in ("Inertia (WCSS)", "BIC", "AIC", "Fuzzy Partition Coefficient"):
        if nama in metrics:
            lain.append((nama, fmt(metrics[nama], 2)))
    isi = "".join(f"<div><span>{a}</span><b>{b}</b></div>" for a, b in lain)
    st.markdown(f'<div class="un-score"><div class="un-utama"><small>Silhouette ↑ · {res["algo"]}</small>'
                f'<b>{fmt(metrics["Silhouette"])}</b></div><div class="un-list">{isi}</div></div>',
                unsafe_allow_html=True)
    if metrics["Silhouette"] is None:
        st.warning("Metrik evaluasi tidak dapat dihitung. Diperlukan minimal 2 cluster.")

    names = _cluster_names(res["labels"])
    order = _order(names)
    cmap = _color_map(order)
    t1, t2, t3 = st.tabs(["Visualisasi", "Karakter Cluster", "Keanggotaan Cluster"])

    with t1:
        mode = st.radio("Sumbu visualisasi", ["PCA (2 komponen)", "Pilih 2 fitur asli"], horizontal=True, key="uns_axes")
        if mode.startswith("PCA"):
            plot = pd.DataFrame(res["pcs"], columns=["PC1", "PC2"])
            xl, yl = "PC1", "PC2"
            title = f"Sebaran cluster (PCA, varians {res['explained'].sum() * 100:.1f}%)"
        else:
            a, b = st.columns(2)
            xl = a.selectbox("Sumbu X", res["features"], index=0, key="uns_x")
            yl = b.selectbox("Sumbu Y", res["features"], index=1, key="uns_y")
            plot = res["df_out"][list(dict.fromkeys([xl, yl]))].reset_index(drop=True)
            title = f"Sebaran cluster ({xl} vs {yl})"
        plot["Cluster"] = names
        fig = px.scatter(plot, x=xl, y=yl, color="Cluster", category_orders={"Cluster": order},
                         color_discrete_map=cmap, title=title)
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color="#FFFFFF")))
        fig = gaya_grafik(fig).update_layout(legend=dict(orientation="h", y=-0.2, title_text=""))

        sizes = pd.Series(names).value_counts().reindex(order)
        donat = px.pie(names=order, values=sizes.values, hole=0.65, color=order,
                       color_discrete_map=cmap, category_orders={"names": order}, title="Ukuran tiap cluster")
        donat.update_traces(sort=False, textinfo="percent")
        donat.add_annotation(text=f"<b>{len(names):,}</b><br>data", showarrow=False, font=dict(size=18))
        donat = gaya_grafik(donat).update_layout(legend=dict(orientation="h", y=-0.05))

        kiri, kanan = st.columns([1.7, 1])
        kiri.plotly_chart(fig, width="stretch", theme=None)
        kanan.plotly_chart(donat, width="stretch", theme=None)

    with t2:
        # Selisih rata-rata tiap cluster dari rata-rata seluruh data (satuan simpangan baku)
        data = res["df_out"][res["features"]].replace([np.inf, -np.inf], np.nan)
        z = (data.groupby(pd.Series(names, index=data.index)).mean() - data.mean()) / data.std(ddof=0).replace(0, np.nan)
        z = z.loc[order]
        for nama in order:
            jumlah = names.count(nama)
            ciri = z.loc[nama].dropna()
            ciri = ciri.reindex(ciri.abs().sort_values(ascending=False).index).head(3)
            chip = "".join(
                f'<span class="un-chip{"" if v > 0 else " turun"}">{"▲" if v > 0 else "▼"} {escape(str(f))} {abs(v):.2f} SD</span>'
                for f, v in ciri.items())
            st.markdown(f'<div class="un-cluster" style="border-left:8px solid {cmap[nama]}"><div><h4>{nama}</h4>'
                        f'<small>{jumlah:,} data · {jumlah / len(names) * 100:.1f}%</small></div><div>{chip}</div></div>',
                        unsafe_allow_html=True)
        st.caption("▲ di atas, ▼ di bawah rata-rata seluruh data (SD = simpangan baku).")
        fig = px.imshow(z, text_auto=".2f", aspect="auto", zmin=-1.5, zmax=1.5,
                        color_continuous_scale=["#1E1E1F", "#6E6E73", "#FFF4DF", "#FF9F0A", "#C2410C"],
                        title="Peta karakter cluster")
        fig.update_traces(xgap=4, ygap=4, textfont=dict(size=15))
        st.plotly_chart(gaya_grafik(fig).update_layout(height=420), width="stretch", theme=None)
        st.caption("Rata-rata nilai tiap fitur per cluster (skala asli).")
        st.dataframe(res["profile"], width="stretch")

    with t3:
        st.caption("Dataset asli dengan tambahan kolom Cluster (-1 = noise pada DBSCAN).")
        st.dataframe(res["df_out"], width="stretch")
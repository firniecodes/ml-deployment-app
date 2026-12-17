import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.supervised_eval import ambil_hasil_supervised, buat_grafik, hitung_metrik, tabel_prediksi  # noqa: E402

st.title("Results")


def tombol_download(df, nama_file):
    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=nama_file,
        mime="text/csv",
    )


def tampil_metrik(metrik):
    for kolom, (nama, nilai) in zip(st.columns(len(metrik)), metrik.items()):
        kolom.metric(nama, f"{nilai:.4f}")


def tampil_supervised(hasil):
    task, y_test, y_pred = hasil["task"], hasil["y_test"], hasil["y_pred"]
    st.subheader(hasil.get("model_name", "Model"))

    st.markdown("#### Metrik Evaluasi")
    tampil_metrik(hitung_metrik(task, y_test, y_pred))

    st.markdown("#### Visualisasi")
    for kolom, (judul, fig) in zip(st.columns(3), buat_grafik(task, y_test, y_pred)):
        with kolom:
            st.markdown(f"**{judul}**")
            st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Hasil Prediksi")
    df = tabel_prediksi(task, y_test, y_pred, hasil.get("X_test"))
    st.dataframe(df)
    tombol_download(df, "hasil_prediksi.csv")


def tampil_clustering(hasil):
    data = pd.DataFrame(hasil["data"]).reset_index(drop=True)
    labels = pd.Series(list(hasil["labels"]), name="Cluster")
    st.subheader(hasil.get("model_name", "Clustering"))

    X = data.select_dtypes("number")
    X = X.fillna(X.median())
    if X.shape[1]:
        X_scaled = StandardScaler().fit_transform(X)

    st.markdown("#### Metrik Evaluasi")
    valid = labels != -1  # -1 = noise pada DBSCAN/HDBSCAN
    n_cluster = labels[valid].nunique()
    kiri, kanan = st.columns(2)
    kiri.metric("Jumlah cluster", n_cluster)
    kanan.metric("Jumlah noise", int((~valid).sum()))
    if X.shape[1] and 2 <= n_cluster < valid.sum():
        Xv, lv = X_scaled[valid.to_numpy()], labels[valid]
        tampil_metrik({
            "Silhouette": silhouette_score(Xv, lv),
            "Davies-Bouldin": davies_bouldin_score(Xv, lv),
            "Calinski-Harabasz": calinski_harabasz_score(Xv, lv),
        })
        st.caption(
            "Silhouette dan Calinski-Harabasz: makin tinggi makin baik. "
            "Davies-Bouldin: makin rendah makin baik. Dihitung pada fitur numerik "
            "yang distandardisasi, tanpa titik noise."
        )
    else:
        st.info("Metrik butuh fitur numerik dan minimal 2 cluster yang valid.")

    st.markdown("#### Visualisasi")
    kiri, kanan, _ = st.columns(3)
    if X.shape[1] >= 2 and len(X) >= 2:
        pca = PCA(n_components=2)
        titik = pca.fit_transform(X_scaled)
        fig, ax = plt.subplots(figsize=(6, 5))
        for c in sorted(labels.unique(), key=str):
            m = (labels == c).to_numpy()
            ax.scatter(titik[m, 0], titik[m, 1], alpha=0.7,
                       label="Noise" if c == -1 else f"Cluster {c}")
        ax.set(xlabel="PC1", ylabel="PC2", title="Hasil clustering (PCA 2D)")
        ax.legend()
        kiri.pyplot(fig)
        plt.close(fig)
    jumlah = labels.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(jumlah.index.astype(str), jumlah.values)
    ax.set(xlabel="Cluster", ylabel="Jumlah data", title="Jumlah anggota per cluster")
    kanan.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Keanggotaan Cluster")
    df = data.assign(Cluster=labels)
    st.dataframe(df)
    tombol_download(df, "hasil_clustering.csv")


tab1, tab2 = st.tabs(["Supervised Learning", "Unsupervised Learning"])

with tab1:
    hasil = ambil_hasil_supervised(st.session_state.get("sup_result"))
    if hasil is None:
        st.info("Belum ada hasil. Jalankan model dulu di halaman Supervised.")
    else:
        try:
            tampil_supervised(hasil)
        except Exception as e:
            st.error(f"Gagal menampilkan hasil supervised: {e!r}")

with tab2:
    uns = st.session_state.get("uns_result")
    hasil = None if uns is None else {
        "model_name": uns["algo"],
        "data": uns["df_out"][uns["features"]],
        "labels": uns["labels"],
    }
    if hasil is None:
        st.info("Belum ada hasil. Jalankan clustering dulu di halaman Unsupervised.")
    else:
        try:
            tampil_clustering(hasil)
        except Exception as e:
            st.error(f"Gagal menampilkan hasil clustering: {e!r}")
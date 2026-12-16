
"""Modul Unsupervised Learning."""

import plotly.express as px
import streamlit as st

from utils.preprocessing import split_columns
from utils.clustering import (
    ALGORITHMS,
    run_clustering,
    k_selection,
    render_clustering_result
)


# ================================================================
# Tampilan
def param_inputs(algo: str) -> dict:
    p = {}

    if algo == "K-Means":
        p["k"] = st.slider("Jumlah cluster (k)", 2, 15, 3, key="uns_k")
        p["max_iter"] = st.slider("Maksimum iterasi", 50, 1000, 300, 50, key="uns_iter")

    elif algo == "Agglomerative (Hierarchical)":
        p["k"] = st.slider("Jumlah cluster", 2, 15, 3, key="uns_k_agg")
        p["linkage"] = st.selectbox(
            "Linkage", ["ward", "complete", "average", "single"], key="uns_link"
        )

    elif algo == "DBSCAN":
        p["eps"] = st.number_input(
            "eps (radius tetangga)", 0.05, 20.0, 0.5, 0.05, key="uns_eps"
        )
        p["min_samples"] = st.slider("min_samples", 2, 50, 5, key="uns_ms")

    else:
        p["k"] = st.slider("Jumlah komponen (cluster)", 2, 15, 3, key="uns_k_gmm")
        p["covariance_type"] = st.selectbox(
            "Tipe kovarians", ["full", "tied", "diag", "spherical"], key="uns_cov"
        )

    return p


def page():
    if "df" not in st.session_state:
        st.warning("Silakan upload dataset terlebih dahulu.")
        st.stop()

    df = st.session_state["df"]

    st.header("🧩 Unsupervised Learning")

    num_cols, _ = split_columns(df)

    if len(num_cols) < 2:
        st.error("Dataset harus memiliki minimal 2 variabel numerik untuk clustering.")
        st.stop()

    ds = st.session_state.get("df_name", "")

    st.subheader("1. Pemilihan fitur")

    features = st.multiselect(
        "Fitur untuk clustering (numerik)",
        num_cols,
        default=num_cols[:min(len(num_cols), 6)],
        key=f"uns_feat_{ds}"
    )

    scale = st.checkbox(
        "Standarisasi fitur (disarankan)",
        value=True,
        key="uns_scale"
    )

    st.caption(
        "Missing values diisi median. Variabel kategorik tidak digunakan karena clustering berbasis jarak."
    )

    st.subheader("2. Algoritma & parameter")

    c1, c2 = st.columns(2)

    algo = c1.selectbox(
        "Algoritma clustering",
        list(ALGORITHMS),
        key="uns_algo",
        format_func=lambda a: f"{a} [{ALGORITHMS[a]}]"
    )

    with c2:
        params = param_inputs(algo)

    seed = c1.number_input("Random state", 0, 9999, 42, key="uns_seed")

    if len(features) >= 2:
        with st.expander("💡 Bantu pilih jumlah cluster (Elbow & Silhouette K-Means)"):
            kmax = st.slider("k maksimum", 3, 12, 8, key="uns_kmax")

            if st.button("Hitung", key="uns_kbtn"):
                try:
                    ks = k_selection(df, features, 2, kmax, scale, int(seed))

                    a, b = st.columns(2)

                    a.plotly_chart(
                        px.line(ks, x="k", y="Inertia", markers=True, title="Elbow (Inertia)"),
                        width="stretch"
                    )

                    b.plotly_chart(
                        px.line(ks, x="k", y="Silhouette", markers=True, title="Silhouette"),
                        width="stretch"
                    )

                except Exception as e:
                    st.error(f"Gagal menghitung: {e}")

    if st.button("▶️ Jalankan Clustering", type="primary", key="uns_run"):
        try:
            with st.spinner("Menjalankan clustering..."):
                res = run_clustering(df, features, algo, params, scale, int(seed))

            st.session_state["uns_result"] = res

            m = res["metrics"]

            st.session_state.setdefault("uns_history", []).append({
                "Algoritma": algo,
                "Jumlah fitur": len(features),
                "Jumlah cluster": m["Jumlah cluster"],
                "Noise": m["Jumlah noise"],
                "Silhouette": None if m["Silhouette"] is None else round(m["Silhouette"], 4),
                "Davies-Bouldin": None if m["Davies-Bouldin"] is None else round(m["Davies-Bouldin"], 4),
                "Calinski-Harabasz": None if m["Calinski-Harabasz"] is None else round(m["Calinski-Harabasz"], 2),
            })

            st.success("Clustering selesai.")

        except Exception as e:
            st.error(f"Clustering gagal: {e}")

    if "uns_result" in st.session_state:
        st.divider()
        st.subheader("Hasil clustering")

        render_clustering_result(st.session_state["uns_result"])

        st.info("Unduh keanggotaan cluster dan bandingkan algoritma di halaman **Results**.")


page()

"""Modul Unsupervised Learning."""
from html import escape
import plotly.express as px
import streamlit as st
from streamlit import config
from utils.preprocessing import split_columns
from utils.clustering import (ALGORITHMS, run_clustering, k_selection, render_clustering_result, gaya_grafik)

# Palet: oranye, arang, cokelat (tata letak landscape)
STYLE = """
<style>
.block-container {max-width:100%; padding:3.2rem 2.5rem 2rem;}
.un-top {display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px;
  background:#1E1E1F; border-radius:20px; padding:18px 28px; margin-bottom:6px;}
.un-top h1 {font-size:2rem; font-weight:800; letter-spacing:-0.02em; margin:0; padding:0; color:#FFFFFF; line-height:1.15;}
.un-top h1 i {font-style:normal; color:#F5A623;}
.un-top p {margin:4px 0 0; color:#C9C9C9; font-size:0.9rem;}
.un-pill {display:inline-block; border-radius:999px; padding:6px 14px; font-size:0.8rem; margin-left:6px;
  background:#333335; color:#FFFFFF; font-weight:600;}
.un-pill.gelap {background:#F5A623; color:#1E1E1F;}
.un-label {font-size:1rem; font-weight:700; color:#6B4D0A; border-bottom:2px solid #F5C56B;
  padding-bottom:6px; margin-bottom:4px;}
.st-key-uns_fitur, .st-key-uns_metode, .st-key-uns_param {background:#FFF9EE; border-radius:18px;
  padding:18px 20px; border:1px solid #F6E3BC; height:100%;}
[data-baseweb="tag"] {background:#F5A623 !important;}
[data-baseweb="tag"] span, [data-baseweb="tag"] svg {color:#1E1E1F !important; fill:#1E1E1F !important;}
.un-kosong {border:2px dashed #F5C56B; border-radius:20px; text-align:center; padding:56px 30px; color:#6B4D0A;}
.un-kosong b {display:block; font-size:1.3rem; color:#1E1E1F; margin:14px 0 4px;}
.un-titik span {display:inline-block; width:18px; height:18px; border-radius:50%; margin:0 4px;}
.un-score {background:#1E1E1F; border-radius:20px; padding:18px 28px; display:flex; flex-wrap:wrap; gap:30px;
  align-items:center; margin:6px 0 12px; color:#FFFFFF;}
.un-utama {border-right:1px solid #444; padding-right:36px;}
.un-utama small, .un-score span {display:block; font-size:0.75rem; color:#BDBDBD;}
.un-utama b {display:block; font-size:2.8rem; color:#F5A623; line-height:1.15; font-weight:800;}
.un-list {flex:1; display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:14px;}
.un-list b {font-size:1.35rem;}
.un-cluster {display:grid; grid-template-columns:180px 1fr; gap:18px; border:1px solid #EFEFEF; border-radius:16px;
  padding:14px 18px; margin-bottom:10px; color:#111; background:#FFFFFF; align-items:center;}
.un-cluster h4 {margin:0; padding:0; font-size:1rem; color:#111;}
.un-cluster small {color:#666;}
.un-chip {display:inline-block; border-radius:999px; padding:5px 12px; margin:3px; font-size:0.8rem;
  background:#FFF4DF; color:#3A2A05;}
.un-chip.turun {background:#EEEEEF; color:#1E1E1F;}
.st-key-uns_cta button, .st-key-uns_run button {background:#F5A623; color:#000000; border:none;
  border-radius:999px; font-weight:700;}
.st-key-uns_cta button:hover, .st-key-uns_run button:hover {background:#FFB743; color:#000000;}
@media (max-width:700px) {.un-cluster {grid-template-columns:1fr;} .un-utama {border-right:none;}}
</style>
"""

# Input parameter setiap algoritma clustering
def param_inputs(algo: str) -> dict:
    p = {}
    if algo == "K-Means":
        p["k"] = st.slider("Jumlah cluster (k)", 2, 15, 3, key="uns_k")
        p["max_iter"] = st.slider("Maksimum iterasi", 50, 1000, 300, 50, key="uns_iter")
    elif algo == "Agglomerative (Hierarchical)":
        p["k"] = st.slider("Jumlah cluster", 2, 15, 3, key="uns_k_agg")
        p["linkage"] = st.selectbox("Linkage", ["ward", "complete", "average", "single"], key="uns_link")
    elif algo == "DBSCAN":
        p["eps"] = st.number_input("eps (radius tetangga)", 0.05, 20.0, 0.5, 0.05, key="uns_eps")
        p["min_samples"] = st.slider("min_samples", 2, 50, 5, key="uns_ms")
    elif algo == "Gaussian Mixture Model (GMM)":
        p["k"] = st.slider("Jumlah komponen (cluster)", 2, 15, 3, key="uns_k_gmm")
        p["covariance_type"] = st.selectbox("Tipe kovarians", ["full", "tied", "diag", "spherical"], key="uns_cov")
    elif algo == "Fuzzy C-Means (FCM)":
        p["k"] = st.slider("Jumlah cluster", 2, 15, 3, key="uns_k_fcm")
        p["m"] = st.slider("Fuzziness (m)", 1.1, 3.0, 2.0, 0.1, key="uns_m_fcm")
        p["error"] = st.number_input("Error tolerance", 0.0001, 0.1, 0.005, format="%.4f", key="uns_error_fcm")
        p["max_iter"] = st.slider("Maksimum iterasi", 50, 1000, 300, 50, key="uns_iter_fcm")
    return p

# Halaman utama Unsupervised Learning
def page():
    st.set_page_config(layout="wide")
    # Warna centang, slider, dan tab dibuat oranye (tanpa file config)
    if config.get_option("theme.primaryColor") != "#F5A623":
        config.set_option("theme.primaryColor", "#F5A623")
        st.rerun()
    st.markdown(STYLE, unsafe_allow_html=True)
    if "df" not in st.session_state:
        st.markdown('''<div class="un-top"><div><h1>Cluster <i>Studio</i></h1>
<p>Temukan kelompok tersembunyi di data Anda.</p></div></div>
<div class="un-kosong"><div class="un-titik"><span style="background:#F5A623"></span>
<span style="background:#1E1E1F"></span><span style="background:#6B4D0A"></span></div>
<b>Belum ada dataset</b>Unggah file .csv di menu Upload Data untuk memulai.</div>''', unsafe_allow_html=True)
        if st.button("Unggah Dataset  →", key="uns_cta"):
            st.switch_page("pages/1_Upload_Data.py")
        return
    df = st.session_state["df"]
    num_cols, _ = split_columns(df)
    if len(num_cols) < 2:
        st.error("Dataset harus memiliki minimal 2 variabel numerik untuk clustering.")
        st.stop()
    ds = st.session_state.get("df_name", "")

    st.markdown(f'<div class="un-top"><div><h1>Cluster <i>Studio</i></h1><p>Atur di atas, baca ceritanya di bawah.</p></div>'
                f'<div><span class="un-pill gelap">{escape(str(ds))}</span><span class="un-pill">{df.shape[0]:,} baris</span>'
                f'<span class="un-pill">{df.shape[1]} kolom</span></div></div>', unsafe_allow_html=True)

    # Panel pengaturan mendatar: Fitur | Metode | Parameter
    kol_fitur, kol_metode, kol_param = st.columns([1.6, 1, 1], gap="medium")

    with kol_fitur, st.container(key="uns_fitur"):
        st.markdown('<div class="un-label">Fitur</div>', unsafe_allow_html=True)
        features = st.multiselect("Fitur untuk clustering (numerik)", num_cols, default=num_cols[:min(len(num_cols), 6)], key=f"uns_feat_{ds}")
        scale = st.checkbox("Standarisasi fitur (disarankan)", value=True, key="uns_scale")
        st.caption("Missing values diisi median. Variabel kategorik tidak digunakan.")

    with kol_metode, st.container(key="uns_metode"):
        st.markdown('<div class="un-label">Metode</div>', unsafe_allow_html=True)
        algo = st.selectbox("Algoritma clustering", list(ALGORITHMS), key="uns_algo")
        seed = st.number_input("Random state", 0, 9999, 42, key="uns_seed")
        jalankan = st.button("Jalankan Clustering  →", type="primary", key="uns_run", width="stretch")

    with kol_param, st.container(key="uns_param"):
        st.markdown('<div class="un-label">Parameter</div>', unsafe_allow_html=True)
        params = param_inputs(algo)

    if len(features) >= 2:
        with st.expander("💡 Bantu pilih jumlah cluster"):
            kmax = st.slider("k maksimum", 3, 12, 8, key="uns_kmax")
            if st.button("Hitung", key="uns_kbtn"):
                try:
                    ks = k_selection(df, features, 2, kmax, scale, int(seed))
                    grafik = st.columns(2)
                    for kol, (y, judul) in zip(grafik, (("Inertia", "Elbow (Inertia)"), ("Silhouette", "Silhouette"))):
                        fig = px.line(ks, x="k", y=y, markers=True, title=judul, color_discrete_sequence=["#F5A623"])
                        kol.plotly_chart(gaya_grafik(fig).update_layout(height=280), width="stretch", theme=None)
                except Exception as e:
                    st.error(f"Gagal menghitung: {e}")

    # Menjalankan clustering dan menyimpan hasil
    if jalankan:
        try:
            with st.spinner("Menjalankan clustering..."):
                res = run_clustering(df, features, algo, params, scale, int(seed))
            res["dataset"] = ds
            st.session_state["uns_result"] = res
            m = res["metrics"]
            row = {
                "Dataset": ds,
                "Parameter": str(params),
                "Standarisasi": scale,
                "Seed": int(seed),
                "Algoritma": algo,
                "Jumlah fitur": len(features),
                "Jumlah cluster": m["Jumlah cluster"],
                "Noise": m["Jumlah noise"],
                "Silhouette": None if m["Silhouette"] is None else round(m["Silhouette"], 4),
                "Davies-Bouldin": None if m["Davies-Bouldin"] is None else round(m["Davies-Bouldin"], 4),
                "Calinski-Harabasz": None if m["Calinski-Harabasz"] is None else round(m["Calinski-Harabasz"], 2),}
            history = st.session_state.setdefault("uns_history", [])
            if row not in history:
                history.append(row)
            st.toast("Clustering selesai.")
        except Exception as e:
            st.error(f"Clustering gagal: {e}")

    # Hasil memakai lebar penuh
    if st.session_state.get("uns_result", {}).get("dataset") == ds:
        render_clustering_result(st.session_state["uns_result"])
        st.info("Unduh keanggotaan cluster dan bandingkan algoritma di halaman **Results**.")
    else:
        st.markdown('''<div class="un-kosong"><div class="un-titik"><span style="background:#F5A623"></span>
<span style="background:#1E1E1F"></span><span style="background:#6B4D0A"></span></div>
<b>Peta cluster akan muncul di sini</b>Pilih fitur dan metode, lalu klik Jalankan Clustering.</div>''', unsafe_allow_html=True)

page()
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.supervised_models import ALGORITHMS, SPLIT_OPTIONS, TASKS, detect_task, split_columns, train_and_evaluate

ALGO_LABELS = {
    "SVM": "SVM (Support Vector Machine)",
    "SVR": "SVR (Support Vector Regression)",
    "Decision Tree": "Decision Tree",
    "Regression Tree": "Regression Tree",
    "Random Forest": "Random Forest",
    "AdaBoost": "AdaBoost",
}

STYLE = """
<style>
.sl-hero {background:#1E1E1F; border-top:4px solid #F5A623; border-radius:14px; padding:26px 30px; margin-bottom:18px;}
.sl-eyebrow {color:#F5A623; font-size:0.75rem; letter-spacing:0.12em; font-weight:600; text-transform:uppercase;}
.sl-hero h1 {color:#FFFFFF; font-size:1.9rem; margin:8px 0 8px 0;}
.sl-hero p {color:#D0D0D0; margin:0;}
.sl-ds {font-size:0.9rem; color:#333; margin-bottom:14px;}
.sl-ok {background:#E6F7EC; color:#1E7B3A; border-radius:999px; padding:3px 10px; font-size:0.78rem; margin-left:6px;}
.sl-sec {font-size:1.05rem; font-weight:700; color:#111; margin:4px 0 10px 0;}
.sl-alert {background:#3A2A05; border:1px solid #6B4D0A; border-radius:14px; padding:22px 26px; color:#FFFFFF; margin-bottom:8px;}
.sl-alert h3 {color:#FFFFFF; margin:6px 0; font-size:1.1rem;}
.sl-alert p {color:#E8DCC0; margin:0;}
.sl-cards {display:grid; grid-template-columns:repeat(3, 1fr); gap:16px; margin-top:10px;}
.sl-card {background:#FFFFFF; border:1px solid #E5E5E5; border-radius:12px; padding:20px; color:#111;}
.sl-card h4 {margin:10px 0 6px 0; font-size:1rem;}
.sl-card p {color:#555; font-size:0.9rem; margin:0;}
.sl-icon {color:#F5A623; font-size:1.2rem; font-weight:700;}
.st-key-card1, .st-key-card2, .st-key-card3 {background:#FFFFFF; border-radius:14px;}
.st-key-cta_upload button, .st-key-sup_run button {background:#F5A623; color:#000000; border:none; font-weight:600;}
.st-key-cta_upload button:hover, .st-key-sup_run button:hover {background:#FFB743; color:#000000;}
</style>
"""


def require_data_or_landing() -> bool:
    """Tampilkan halaman awal jika belum ada dataset. Kembalikan True jika dataset tersedia."""
    if "df" in st.session_state:
        return True

    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        """
<div class="sl-hero">
<div class="sl-eyebrow">Supervised Learning</div>
<h1>Siap untuk Analisis Supervised Learning?</h1>
<p>Latih model prediksi atau klasifikasi dengan data Anda sendiri. Silakan unggah dataset terlebih dahulu untuk memulai analisis.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
<div class="sl-alert">
<div class="sl-icon">&#8593;</div>
<h3>Belum Ada Dataset yang Dipilih</h3>
<p>Untuk mulai menggunakan Supervised Learning, unggah file dataset (.csv) di menu <b>Upload Data</b> terlebih dahulu.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    if st.button("Unggah Dataset Sekarang  →", key="cta_upload"):
        st.switch_page("pages/1_Upload_Data.py")

    st.markdown(
        """
<h3 style="margin-top:28px; color:#111;">Apa yang Bisa Dilakukan Setelah Upload Data?</h3>
<div class="sl-cards">
<div class="sl-card"><div class="sl-icon">01</div><h4>Klasifikasi Data</h4>
<p>Prediksi label kategori menggunakan algoritma seperti SVM, Random Forest, atau AdaBoost.</p></div>
<div class="sl-card"><div class="sl-icon">02</div><h4>Regresi &amp; Prediksi</h4>
<p>Prediksi nilai numerik kontinu berdasarkan variabel fitur yang Anda miliki.</p></div>
<div class="sl-card"><div class="sl-icon">03</div><h4>Evaluasi &amp; Hasil</h4>
<p>Analisis akurasi model, confusion matrix, dan visualisasi evaluasi secara otomatis.</p></div>
</div>
""",
        unsafe_allow_html=True,
    )
    return False


def param_inputs(algo: str, prefix: str, first_row) -> dict:
    """Parameter dasar tiap algoritma, ditata 3 kolom per baris."""
    k = lambda n: f"{prefix}_{n}"
    specs = []
    if algo == "SVM":
        specs = [
            ("C", lambda c: c.number_input("Penalti Kesalahan (C)", 0.001, 1000.0, 1.0, 0.1, format="%.3f", key=k("C"),
                                           help="Seberapa keras model dihukum saat salah. Nilai besar lebih ketat terhadap data latih.")),
            ("kernel", lambda c: c.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], key=k("kernel"),
                                             help="Cara SVM memisahkan data. Linear untuk garis lurus, RBF untuk pola melengkung.")),
            ("max_iter", lambda c: c.slider("Maksimum Iterasi (-1 = tanpa batas)", -1, 5000, 1000, 100, key=k("iter"))),
        ]
    elif algo == "SVR":
        specs = [
            ("C", lambda c: c.number_input("Penalti Kesalahan (C)", 0.001, 1000.0, 1.0, 0.1, format="%.3f", key=k("C"))),
            ("kernel", lambda c: c.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], key=k("kernel"))),
            ("epsilon", lambda c: c.number_input("Epsilon (Toleransi Error)", 0.0, 10.0, 0.1, 0.05, format="%.2f", key=k("eps"),
                                                 help="Selisih prediksi yang masih dianggap benar, tidak dihukum.")),
            ("max_iter", lambda c: c.slider("Maksimum Iterasi (-1 = tanpa batas)", -1, 5000, 1000, 100, key=k("iter"))),
        ]
    elif algo in ("Decision Tree", "Regression Tree"):
        specs = [
            ("max_depth", lambda c: c.slider("Kedalaman Maksimum (0 = tanpa batas)", 0, 30, 5, key=k("depth"))),
            ("min_samples_split", lambda c: c.slider("Minimum Sampel untuk Split", 2, 20, 2, key=k("mss"))),
        ]
    elif algo == "Random Forest":
        specs = [
            ("n_estimators", lambda c: c.slider("Jumlah Pohon", 10, 300, 100, 10, key=k("n"))),
            ("max_depth", lambda c: c.slider("Kedalaman Maksimum (0 = tanpa batas)", 0, 30, 10, key=k("depth"))),
            ("min_samples_split", lambda c: c.slider("Minimum Sampel untuk Split", 2, 20, 2, key=k("mss"))),
        ]
    elif algo == "AdaBoost":
        specs = [
            ("n_estimators", lambda c: c.slider("Jumlah Estimator", 10, 300, 50, 10, key=k("n"))),
            ("learning_rate", lambda c: c.number_input("Learning Rate", 0.01, 2.0, 1.0, 0.01, format="%.2f", key=k("lr"))),
        ]

    p, row = {}, first_row
    for i, (name, render) in enumerate(specs):
        if i and i % 3 == 0:
            row = st.columns(3)
        p[name] = render(row[i % 3])
    return p


def metric_row(metrics: dict):
    cols = st.columns(len(metrics))
    for col, (name, val) in zip(cols, metrics.items()):
        col.metric(name, f"{val:.4f}")


def render_result(res: dict):
    st.markdown(
        f"**Model:** {ALGO_LABELS.get(res['algo'], res['algo'])} &nbsp;|&nbsp; **Kasus:** "
        f"{'Klasifikasi' if res['task'] == 'classification' else 'Regresi'} &nbsp;|&nbsp; "
        f"**Target:** `{res['target']}` &nbsp;|&nbsp; **Train/Test:** {res['n_train']}/{res['n_test']} observasi"
    )
    metric_row(res["metrics"])
    t1, t2, t3 = st.tabs(["Visualisasi", "Tabel Prediksi", "Detail Metrik"])

    with t1:
        if res["task"] == "classification":
            fig = px.imshow(
                res["cm"], x=res["classes"], y=res["classes"], text_auto=True, aspect="auto",
                labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                color_continuous_scale="YlOrBr", title="Confusion Matrix",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            pdf = res["pred_df"]
            a, b = pdf[f"{res['target']}_aktual"], pdf[f"{res['target']}_prediksi"]
            c1, c2 = st.columns(2)
            fig = px.scatter(x=a, y=b, labels={"x": "Aktual", "y": "Prediksi"}, title="Aktual vs Prediksi", opacity=0.7)
            lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y = x", line=dict(dash="dash")))
            c1.plotly_chart(fig, use_container_width=True)
            c2.plotly_chart(
                px.histogram(pdf, x="error", nbins=30, title="Distribusi Residual (Aktual - Prediksi)"),
                use_container_width=True,
            )
        if res["importance"] is not None:
            imp, label = res["importance"]
            fig = px.bar(imp.iloc[::-1], x="Nilai", y="Fitur", orientation="h", title=f"{label} (Top 20)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Algoritma ini tidak menyediakan feature importance.")

    with t2:
        st.caption("Hasil prediksi pada data testing.")
        st.dataframe(res["pred_df"], use_container_width=True)

    with t3:
        if res["task"] == "classification":
            st.markdown("**Classification Report per Kelas**")
            st.dataframe(res["report"], use_container_width=True)
        st.markdown("**Parameter yang Digunakan**")
        st.json(res["params"] if res["params"] else {"info": "Tanpa parameter"})


def page():
    if not require_data_or_landing():
        return

    df = st.session_state["df"]
    ds = st.session_state.get("df_name", "")
    cols = list(df.columns)

    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        f'<div class="sl-ds">Dataset Aktif: <b>{ds}</b> ({df.shape[0]} baris, {df.shape[1]} kolom)'
        f'<span class="sl-ok">Dataset Terunggah</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
<div class="sl-hero">
<div class="sl-eyebrow">Supervised Learning</div>
<h1>Siap untuk Analisis Supervised Learning?</h1>
<p>Konfigurasikan variabel, tentukan algoritma, dan latih model klasifikasi atau regresi Anda.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    # ---- 01. variabel & jenis kasus
    with st.container(border=True, key="card1"):
        st.markdown('<div class="sl-sec">01. Pilih Variabel &amp; Jenis Kasus</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        target = c1.selectbox("Variabel Target (y)", cols, index=len(cols) - 1, key=f"sup_target_{ds}")
        default_task = detect_task(df[target])
        task_label = c2.radio(
            "Jenis Kasus", list(TASKS), horizontal=True,
            index=0 if default_task == "classification" else 1, key=f"sup_task_{ds}_{target}",
            help="Ditebak otomatis dari tipe target, tetapi dapat diubah.",
        )
        task = TASKS[task_label]
        if task == "regression" and not pd.api.types.is_numeric_dtype(df[target]):
            st.error("Regresi membutuhkan target bertipe numerik. Pilih target lain atau gunakan Klasifikasi.")
            st.stop()
        if task == "classification" and df[target].nunique() > 20:
            st.warning(f"Target memiliki {df[target].nunique()} nilai unik. Pastikan ini memang kasus klasifikasi.")

        options = [c for c in cols if c != target]
        features = st.multiselect("Variabel Fitur (X)", options, default=options, key=f"sup_feat_{ds}_{target}")
        _, cat_f = split_columns(df, features)
        high_card = [c for c in cat_f if df[c].nunique() > 50]
        if high_card:
            st.warning(f"Fitur kategorik dengan banyak nilai unik (mis. ID/nama) sebaiknya dihapus: {', '.join(high_card)}")

    # ---- 02. algoritma & parameter
    with st.container(border=True, key="card2"):
        st.markdown('<div class="sl-sec">02. Pilih Algoritma &amp; Parameter</div>', unsafe_allow_html=True)
        row = st.columns(4)
        algo = row[0].selectbox(
            "Algoritma", ALGORITHMS[task], key=f"sup_algo_{task}",
            format_func=lambda a: ALGO_LABELS.get(a, a),
        )
        params = param_inputs(algo, f"sup_{task}_{algo}", row[1:])

    # ---- 03. pembagian data
    with st.container(border=True, key="card3"):
        st.markdown('<div class="sl-sec">03. Pembagian Data</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        split_label = c1.selectbox("Proporsi Data", list(SPLIT_OPTIONS), index=0, key="sup_split")
        test_size = SPLIT_OPTIONS[split_label]
        seed = c2.number_input("Random State", 0, 9999, 42, key="sup_seed",
                               help="Angka acuan agar pembagian data selalu sama setiap dijalankan.")

    _, btn_col = st.columns([3, 1])
    run = btn_col.button("Jalankan Analisis  →", type="primary", key="sup_run", use_container_width=True)

    if run:
        if not features:
            st.error("Pilih minimal satu fitur.")
        else:
            try:
                with st.spinner("Melatih model..."):
                    res = train_and_evaluate(df, target, features, task, algo, params, test_size, int(seed))
                res["algo"] = algo
                st.session_state["sup_result"] = res
                row_hist = {"Kasus": task_label, "Target": target, "Algoritma": algo, "Test (%)": int(test_size * 100)}
                row_hist.update({k: round(float(v), 4) for k, v in res["metrics"].items()})
                st.session_state.setdefault("sup_history", []).append(row_hist)
                st.success("Analisis selesai.")
            except Exception as e:
                st.error(f"Analisis gagal: {e}")

    if "sup_result" in st.session_state:
        st.divider()
        st.subheader("Hasil Analisis")
        render_result(st.session_state["sup_result"])
        st.info("Unduh hasil prediksi dan bandingkan beberapa model di halaman **Results**.")


page()
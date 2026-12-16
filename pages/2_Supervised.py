import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.supervised_models import ALGORITHMS, TASKS, detect_task, split_columns, train_and_evaluate


def require_data() -> pd.DataFrame:
    if "df" not in st.session_state:
        st.warning("Upload dataset dulu di halaman Upload Data.")
        st.stop()
    return st.session_state["df"]


def param_inputs(task: str, algo: str, prefix: str) -> dict:
    """Widget parameter dasar tiap algoritma."""
    k = lambda n: f"{prefix}_{n}"
    p = {}
    if algo == "Logistic Regression":
        p["C"] = st.number_input("C (kebalikan kekuatan regularisasi)", 0.001, 1000.0, 1.0, 0.1, format="%.3f", key=k("C"))
        p["max_iter"] = st.slider("Maksimum iterasi", 100, 3000, 500, 100, key=k("iter"))
    elif algo == "Ridge Regression":
        p["alpha"] = st.number_input("Alpha (kekuatan regularisasi)", 0.001, 1000.0, 1.0, 0.1, format="%.3f", key=k("alpha"))
    elif algo == "K-Nearest Neighbors":
        p["k"] = st.slider("Jumlah tetangga (k)", 1, 50, 5, key=k("k"))
        p["weights"] = st.selectbox("Pembobotan", ["uniform", "distance"], key=k("w"))
    elif algo == "Decision Tree":
        p["max_depth"] = st.slider("Kedalaman maksimum (0 = tanpa batas)", 0, 30, 5, key=k("depth"))
        p["min_samples_split"] = st.slider("Minimum sampel untuk split", 2, 20, 2, key=k("mss"))
    elif algo == "Random Forest":
        p["n_estimators"] = st.slider("Jumlah pohon", 10, 300, 100, 10, key=k("n"))
        p["max_depth"] = st.slider("Kedalaman maksimum (0 = tanpa batas)", 0, 30, 10, key=k("depth"))
        p["min_samples_split"] = st.slider("Minimum sampel untuk split", 2, 20, 2, key=k("mss"))
    else:
        st.info("Linear Regression tidak memiliki parameter dasar yang perlu diatur.")
    return p


def metric_row(metrics: dict):
    cols = st.columns(len(metrics))
    for col, (name, val) in zip(cols, metrics.items()):
        col.metric(name, f"{val:.4f}")


def render_result(res: dict):
    """Tampilkan metrik, tabel prediksi, dan visualisasi hasil supervised learning."""
    st.markdown(
        f"**Model:** {res['algo']} &nbsp;|&nbsp; **Kasus:** "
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
                color_continuous_scale="Blues", title="Confusion Matrix",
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
                px.histogram(pdf, x="error", nbins=30, title="Distribusi Residual (aktual - prediksi)"),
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
            st.markdown("**Classification report per kelas**")
            st.dataframe(res["report"], use_container_width=True)
        st.markdown("**Parameter yang digunakan**")
        st.json(res["params"] if res["params"] else {"info": "tanpa parameter"})


def page():
    df = require_data()
    st.header("🎓 Supervised Learning")
    ds = st.session_state.get("df_name", "")
    cols = list(df.columns)

    # ---- 1. target, kasus, fitur
    st.subheader("1. Variabel & jenis kasus")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Variabel target (y)", cols, index=len(cols) - 1, key=f"sup_target_{ds}")
    default_task = detect_task(df[target])
    task_label = c2.radio(
        "Jenis kasus", list(TASKS), horizontal=True,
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
    features = st.multiselect("Variabel fitur (X)", options, default=options, key=f"sup_feat_{ds}_{target}")
    _, cat_f = split_columns(df, features)
    high_card = [c for c in cat_f if df[c].nunique() > 50]
    if high_card:
        st.warning(f"Fitur kategorik dengan banyak nilai unik (mis. ID/nama) sebaiknya dihapus: {', '.join(high_card)}")

    # ---- 2. algoritma & parameter
    st.subheader("2. Algoritma & parameter")
    c1, c2 = st.columns(2)
    algo = c1.selectbox("Algoritma", ALGORITHMS[task], key=f"sup_algo_{task}")
    with c2:
        params = param_inputs(task, algo, f"sup_{task}_{algo}")

    # ---- 3. pembagian data
    st.subheader("3. Pembagian data")
    c1, c2 = st.columns(2)
    test_pct = c1.slider("Proporsi data testing (%)", 10, 50, 20, 5, key="sup_test")
    seed = c2.number_input("Random state", 0, 9999, 42, key="sup_seed")
    c1.caption(f"Training: {100 - test_pct}% | Testing: {test_pct}%")

    if st.button("▶️ Jalankan Analisis", type="primary", key="sup_run"):
        if not features:
            st.error("Pilih minimal satu fitur.")
        else:
            try:
                with st.spinner("Melatih model..."):
                    res = train_and_evaluate(df, target, features, task, algo, params, test_pct / 100, int(seed))
                res["algo"] = algo
                st.session_state["sup_result"] = res
                row = {"Kasus": task_label, "Target": target, "Algoritma": algo, "Test (%)": test_pct}
                row.update({k: round(float(v), 4) for k, v in res["metrics"].items()})
                st.session_state.setdefault("sup_history", []).append(row)
                st.success("Analisis selesai.")
            except Exception as e:
                st.error(f"Analisis gagal: {e}")

    if "sup_result" in st.session_state:
        st.divider()
        st.subheader("Hasil analisis")
        render_result(st.session_state["sup_result"])
        st.info("Unduh hasil prediksi dan bandingkan beberapa model di halaman **Results**.")


page()
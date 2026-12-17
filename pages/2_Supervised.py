import html
import json
import math

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics import auc, roc_curve

from utils.supervised_models import ALGORITHMS, SPLIT_OPTIONS, TASKS, detect_task, split_columns, train_and_evaluate

ALGO_LABELS = {
    "SVM": "SVM (Support Vector Machine)",
    "SVR": "SVR (Support Vector Regression)",
    "Decision Tree": "Decision Tree",
    "Regression Tree": "Regression Tree",
    "Random Forest": "Random Forest",
    "AdaBoost": "AdaBoost",
}

PLOT_CFG = {"displaylogo": False, "modeBarButtonsToAdd": ["drawrect", "eraseshape"]}

STYLE = """
<style>
.stApp {background:#FAFAFA;}
[data-testid="stSidebar"] {background:#111111;}
[data-testid="stSidebarNav"] span {color:#E5E5E5 !important;}
[data-testid="stSidebarNav"] a[aria-current="page"] span {color:#F5A623 !important;}

.sl-hero {background:#1E1E1F; border-top:4px solid #F5A623; border-radius:14px; padding:26px 30px; margin-bottom:18px;}
.sl-eyebrow {color:#F5A623; font-size:0.75rem; letter-spacing:0.12em; font-weight:600; text-transform:uppercase;}
.sl-hero h1 {color:#FFFFFF; font-size:1.9rem; margin:8px 0 8px 0;}
.sl-hero p {color:#D0D0D0; margin:0;}
.sl-ds {font-size:0.9rem; color:#333; margin-bottom:14px;}
.sl-ok {background:#E6F7EC; color:#1E7B3A; border-radius:999px; padding:3px 10px; font-size:0.78rem; margin-left:6px;}
.sl-sec {font-size:1.05rem; font-weight:700; color:#111; margin:4px 0 10px 0;}
.sl-head {font-size:1.25rem; font-weight:700; color:#111; margin:4px 0 8px 0;}
.sl-meta {color:#333; font-size:0.92rem; margin-bottom:14px;}
.sl-meta span {margin-right:18px;}
.sl-alert {background:#3A2A05; border:1px solid #6B4D0A; border-radius:14px; padding:22px 26px; color:#FFFFFF; margin-bottom:8px;}
.sl-alert h3 {color:#FFFFFF; margin:6px 0; font-size:1.1rem;}
.sl-alert p {color:#E8DCC0; margin:0;}
.sl-cards {display:grid; grid-template-columns:repeat(3, 1fr); gap:16px; margin-top:10px;}
.sl-card {background:#FFFFFF; border:1px solid #E5E5E5; border-radius:12px; padding:20px; color:#111;}
.sl-card h4 {margin:10px 0 6px 0; font-size:1rem;}
.sl-card p {color:#555; font-size:0.9rem; margin:0;}
.sl-icon {color:#F5A623; font-size:1.2rem; font-weight:700;}

.sl-mcard {background:#111111; border:1px solid #111111; border-radius:12px; padding:14px 18px;
           height:112px; box-sizing:border-box; display:flex; flex-direction:column; justify-content:center;}
.sl-mlbl {color:#FFFFFF; font-size:0.9rem;}
.sl-mval {color:#FFFFFF; font-size:1.9rem; font-weight:700; line-height:1.2; margin-top:4px;}
.sl-msub {color:#9BD3AE; font-size:0.78rem; margin-top:4px; min-height:1em;}

.sl-cardhead {margin-bottom:8px;}
.sl-cardhead b {font-size:1.05rem; color:#111;}
.sl-cardhead small {color:#666;}
.sl-lbl-inline {text-align:right; font-size:0.9rem; color:#333;}

.sl-tbl-wrap {overflow-x:auto; border:1px solid #E5E5E5; border-radius:10px; background:#FFFFFF;}
.sl-tbl {width:100%; border-collapse:collapse; font-size:0.88rem; color:#111;}
.sl-tbl th {text-align:left; padding:10px 12px; background:#FFFFFF; border-bottom:1px solid #E5E5E5; color:#333; font-weight:600; white-space:nowrap;}
.sl-tbl td {padding:9px 12px; border-bottom:1px solid #F0F0F0; white-space:nowrap;}
.sl-tbl tr:last-child td {border-bottom:none;}
.sl-tbl tr.sl-bold td {font-weight:700;}
.sl-pill-ok {background:#E6F7EC; color:#1E7B3A; border-radius:6px; padding:2px 8px; font-size:0.8rem;}
.sl-pill-no {background:#FDECEC; color:#B42318; border-radius:6px; padding:2px 8px; font-size:0.8rem;}

.sl-note {display:block; box-sizing:border-box; height:40px; line-height:24px; background:#FFFFFF;
          border:1px solid #E5E5E5; border-radius:8px; padding:7px 14px; color:#333; font-size:0.92rem;
          white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
[data-testid="stMarkdownContainer"]:has(> .sl-note),
div[data-testid="stElementContainer"]:has(.sl-note),
div.element-container:has(.sl-note) {margin:0 !important; padding:0 !important;}

.st-key-cta_upload button, .st-key-sup_run button, .st-key-go_results button {background:#F5A623; color:#000000; border:none; font-weight:600;}
.st-key-cta_upload button:hover, .st-key-sup_run button:hover, .st-key-go_results button:hover {background:#FFB743; color:#000000;}
div[data-testid="stSegmentedControl"] button[aria-checked="true"] {background:#F5A623 !important; color:#000000 !important;}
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
<div class="sl-icon" style="color:#FFFFFF;">&#8593;</div>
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


# ================================================================ helper tampilan hasil
def html_table(headers, rows, bold=()):
    """Bangun tabel HTML. Sel sudah dalam bentuk HTML (sudah di-escape oleh pemanggil)."""
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = ""
    for i, r in enumerate(rows):
        cls = ' class="sl-bold"' if i in bold else ""
        body += f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return (
        f'<div class="sl-tbl-wrap"><table class="sl-tbl"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def fmt_cell(v) -> str:
    if isinstance(v, float):
        if pd.isna(v):
            return ""
        return f"{v:.1f}" if v.is_integer() else f"{v:.4f}".rstrip("0").rstrip(".")
    return html.escape(str(v))


def f3(v) -> str:
    return "" if pd.isna(v) else f"{float(v):.3f}"


def metric_cards(metrics: dict):
    items = list(metrics.items())
    cols = st.columns(len(items))
    for col, (name, val) in zip(cols, items):
        sub = f"{val * 100:.1f}% akurasi" if name == "Accuracy" else "&nbsp;"
        col.markdown(
            f'<div class="sl-mcard"><div class="sl-mlbl">{html.escape(name)}</div>'
            f'<div class="sl-mval">{val:.4f}</div><div class="sl-msub">{sub}</div></div>',
            unsafe_allow_html=True,
        )


def render_visual(res: dict):
    if res["task"] == "classification":
        with st.container(border=True, key="res_cm"):
            st.markdown('<div class="sl-cardhead"><b>Confusion Matrix</b></div>', unsafe_allow_html=True)
            fig = px.imshow(
                res["cm"], x=res["classes"], y=res["classes"], text_auto=True, aspect="auto",
                color_continuous_scale="Oranges",
                labels=dict(x="Prediksi (Predicted Label)", y="Aktual (True Label)", color="Jumlah Sampel"),
            )
            fig.update_layout(template="plotly_white", height=340, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
            st.caption("Arahkan kursor ke grafik untuk zoom dan unduh gambar lewat toolbar di pojok kanan atas.")
    else:
        pdf = res["pred_df"]
        a, b = pdf[f"{res['target']}_aktual"], pdf[f"{res['target']}_prediksi"]
        with st.container(border=True, key="res_reg"):
            c1, c2 = st.columns(2)
            fig = px.scatter(x=a, y=b, labels={"x": "Aktual", "y": "Prediksi"}, title="Aktual vs Prediksi", opacity=0.7)
            lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y = x", line=dict(dash="dash")))
            fig.update_layout(template="plotly_white", height=320)
            c1.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
            fig2 = px.histogram(pdf, x="error", nbins=30, title="Distribusi Residual (Aktual - Prediksi)")
            fig2.update_layout(template="plotly_white", height=320)
            c2.plotly_chart(fig2, use_container_width=True, config=PLOT_CFG)

    with st.container(border=True, key="res_imp"):
        st.markdown(
            '<div class="sl-cardhead"><b>Feature Importance (Top 20)</b><br>'
            '<small>Kontribusi fitur terhadap prediksi model</small></div>',
            unsafe_allow_html=True,
        )
        if res["importance"] is not None:
            imp, _ = res["importance"]
            fig = px.bar(
                imp.iloc[::-1], x="Nilai", y="Fitur", orientation="h", text="Nilai",
                color="Nilai", color_continuous_scale=["#FCE3B6", "#F5A623", "#8A4A0B"],
            )
            fig.update_traces(texttemplate="%{x:.2f}", textposition="outside", cliponaxis=False)
            fig.update_layout(
                template="plotly_white", coloraxis_showscale=False, height=max(260, 34 * len(imp)),
                margin=dict(l=10, r=40, t=10, b=10), xaxis_title=None, yaxis_title=None,
            )
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
        else:
            st.caption("Algoritma ini tidak menyediakan feature importance.")


def reset_page():
    st.session_state["pred_page"] = 1


def pg_change(cur: int, total: int):
    """Callback pagination: panah ‹ ›, atau nomor halaman yang dipilih."""
    sel = st.session_state.get(f"pg_seg_{cur}")
    if sel == "‹":
        new = cur - 1
    elif sel == "›":
        new = cur + 1
    elif sel and str(sel).isdigit():
        new = int(sel)
    else:
        return
    st.session_state["pred_page"] = max(1, min(total, new))


def page_window(cur: int, total: int, span: int = 5) -> list:
    start = max(1, min(cur - span // 2, total - span + 1))
    end = min(total, start + span - 1)
    return list(range(start, end + 1))


def render_tabel(res: dict):
    pdf = res["pred_df"]

    with st.container(border=True, key="res_tabel"):
        h = st.columns([4, 3, 1.3, 1.1, 1.6], vertical_alignment="center")
        h[0].markdown(
            '<div class="sl-cardhead" style="margin:0"><b>Hasil Prediksi pada Data Testing</b></div>',
            unsafe_allow_html=True,
        )
        q = h[1].text_input("Cari data", placeholder="Cari data...", key="pred_q",
                            label_visibility="collapsed", on_change=reset_page)
        h[2].markdown('<div class="sl-lbl-inline">Tampilkan baris</div>', unsafe_allow_html=True)
        per = h[3].selectbox("Tampilkan baris", [10, 25, 50], key="pred_per",
                             label_visibility="collapsed", on_change=reset_page)
        h[4].download_button(
            "Unduh CSV", pdf.to_csv(index=False).encode("utf-8"),
            file_name=f"prediksi_{res['algo']}.csv", mime="text/csv", key="dl_tabel",
        )
        st.markdown(
            f'<div class="sl-cardhead"><small>Menampilkan {len(pdf)} data pengujian. '
            'Tabel dapat digeser, diurutkan, dan dicari.</small></div>',
            unsafe_allow_html=True,
        )

        if q:
            mask = pdf.astype(str).apply(lambda s: s.str.contains(q, case=False, regex=False)).any(axis=1)
            filt = pdf[mask]
        else:
            filt = pdf

        total = max(1, math.ceil(len(filt) / per))
        cur = min(max(1, st.session_state.get("pred_page", 1)), total)
        st.session_state["pred_page"] = cur
        start = (cur - 1) * per
        view = filt.iloc[start:start + per]

        rows = []
        for _, r in view.iterrows():
            cells = []
            for col in view.columns:
                v = r[col]
                if col == "benar":
                    cells.append('<span class="sl-pill-ok">✓ Benar</span>' if bool(v)
                                 else '<span class="sl-pill-no">✗ Salah</span>')
                else:
                    cells.append(fmt_cell(v.item() if hasattr(v, "item") else v))
            rows.append(cells)
        st.markdown(html_table(list(view.columns), rows), unsafe_allow_html=True)

        shown_from = start + 1 if len(filt) else 0
        f = st.columns([5, 3], vertical_alignment="center")
        f[0].caption(f"Menampilkan {shown_from}-{min(start + per, len(filt))} dari {len(filt)} data")
        if total > 1:
            nums = [str(n) for n in page_window(cur, total)]
            f[1].segmented_control(
                "Halaman", ["‹"] + nums + ["›"], default=str(cur),
                key=f"pg_seg_{cur}", on_change=pg_change, args=(cur, total),
                label_visibility="collapsed",
            )


def report_frame(res: dict) -> pd.DataFrame:
    """Samakan format classification report dan isi Support untuk baris Accuracy."""
    rep = res["report"].copy()
    if "Kelas" not in rep.columns:
        rep = rep.reset_index().rename(columns={"index": "Kelas"})
    rep = rep.rename(columns={
        "precision": "Precision", "recall": "Recall", "f1-score": "F1-Score", "support": "Support (Jumlah)",
    })
    names = {"accuracy": "Accuracy", "macro avg": "Macro Avg", "weighted avg": "Weighted Avg"}
    classes_str = [str(c) for c in res["classes"]]
    rep["Kelas"] = rep["Kelas"].astype(str).map(
        lambda k: f"Kelas {k}" if k in classes_str else names.get(k, k)
    )
    n = len(res["pred_df"])
    is_acc = rep["Kelas"] == "Accuracy"
    rep.loc[is_acc, "Support (Jumlah)"] = n
    return rep


def render_param(res: dict):
    """Parameter model dirender dalam iframe terpisah agar CSS Streamlit tidak menimpa tampilannya."""
    hyper = res.get("hyper") or res.get("params") or {}
    js = html.escape(json.dumps(hyper, indent=2, default=str))
    label = html.escape(ALGO_LABELS.get(res["algo"], res["algo"]))

    with st.container(border=True, key="res_param"):
        st.markdown(
            '<div class="sl-cardhead"><b>Parameter Model yang Digunakan</b><br>'
            f'<small>Konfigurasi hyperparameter model {label}</small></div>',
            unsafe_allow_html=True,
        )
        doc = f"""
<html><head><meta charset="utf-8"><style>
  html, body {{ margin:0; padding:0; background:transparent; font-family:"Source Sans Pro", Arial, sans-serif; }}
  .wrap {{ display:flex; gap:16px; align-items:stretch; }}
  .code {{ flex:1.6; background:#1E1E1F; border-radius:10px; padding:16px 18px; box-sizing:border-box; min-height:120px; }}
  pre {{ margin:0; color:#FFFFFF; font-size:13px; line-height:1.45; font-family:Consolas, monospace; white-space:pre-wrap; }}
  .card {{ flex:1; border:1px solid #E5E5E5; border-radius:10px; padding:16px 18px; box-sizing:border-box;
           background:#FFFFFF; color:#111; display:flex; flex-direction:column; justify-content:space-between; }}
  .ht {{ font-weight:700; font-size:15px; }}
  .hn {{ color:#555; font-size:13px; margin-top:14px; }}
</style></head><body>
  <div class="wrap">
    <div class="code"><pre>{js}</pre></div>
    <div class="card">
      <div class="ht">&#9881; Hyperparameters (JSON)</div>
      <div class="hn">&#9432; Model dilatih menggunakan scikit-learn dengan parameter yang dipilih.</div>
    </div>
  </div>
</body></html>
"""
        components.html(doc, height=190)


def render_detail(res: dict):
    if res["task"] == "classification":
        rep = report_frame(res)
        with st.container(border=True, key="res_rep"):
            h1, h2, h3c = st.columns([6, 1.5, 1.7], vertical_alignment="center")
            h1.markdown(
                '<div class="sl-cardhead"><b>Classification Report per Kelas</b><br>'
                '<small>Metrik performa model untuk setiap kategori/kelas target</small></div>',
                unsafe_allow_html=True,
            )
            with h2.popover("Salin Laporan"):
                st.code(rep.to_string(index=False), language=None)
            show_roc = h3c.toggle("Lihat Kurva ROC", key="roc_toggle")

            rows, bold = [], []
            for _, r in rep.iterrows():
                name = str(r["Kelas"])
                if name in ("Accuracy", "Macro Avg", "Weighted Avg"):
                    bold.append(len(rows))
                sup = "" if pd.isna(r["Support (Jumlah)"]) else str(int(r["Support (Jumlah)"]))
                rows.append([
                    html.escape(name), f3(r["Precision"]), f3(r["Recall"]), f3(r["F1-Score"]), sup,
                ])
            st.markdown(
                html_table(["Kelas", "Precision", "Recall", "F1-Score", "Support (Jumlah)"], rows, bold),
                unsafe_allow_html=True,
            )

            if show_roc:
                if "roc_y" in res:
                    fpr, tpr, _ = roc_curve(res["roc_y"], res["roc_score"])
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {auc(fpr, tpr):.3f})",
                                             line=dict(color="#F5A623")))
                    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak", line=dict(dash="dash")))
                    fig.update_layout(template="plotly_white", height=360,
                                      xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
                    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
                else:
                    st.info("Kurva ROC hanya tersedia untuk klasifikasi dua kelas dengan model yang menghasilkan skor.")
    else:
        with st.container(border=True, key="res_rep"):
            st.markdown(
                '<div class="sl-cardhead"><b>Metrik Evaluasi Regresi</b><br>'
                '<small>Ringkasan performa model pada data testing</small></div>',
                unsafe_allow_html=True,
            )
            rows = [[html.escape(k), f"{v:.4f}"] for k, v in res["metrics"].items()]
            st.markdown(html_table(["Metrik", "Nilai"], rows), unsafe_allow_html=True)

    render_param(res)


def render_hasil(res: dict):
    st.markdown(
        '<div class="sl-head">Hasil Analisis <span class="sl-ok">Model Siap Diunduh</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="sl-meta"><span><b>Model:</b> {ALGO_LABELS.get(res["algo"], res["algo"])}</span>'
        f'<span><b>Kasus:</b> {"Klasifikasi" if res["task"] == "classification" else "Regresi"}</span>'
        f'<span><b>Target:</b> {res["target"]}</span>'
        f'<span><b>Train/Test:</b> {res["n_train"]} / {res["n_test"]} observasi</span></div>',
        unsafe_allow_html=True,
    )
    metric_cards(res["metrics"])

    view = st.segmented_control(
        "Tampilan", ["Visualisasi", "Tabel Prediksi", "Detail Metrik"],
        default="Visualisasi", key="sup_view",
    ) or "Visualisasi"

    if view == "Visualisasi":
        render_visual(res)
    elif view == "Tabel Prediksi":
        render_tabel(res)
    else:
        render_detail(res)

    csv_bytes = res["pred_df"].to_csv(index=False).encode("utf-8")
    c1, c2, c3 = st.columns([5, 1.3, 1.8], vertical_alignment="center")
    c1.markdown(
        '<div class="sl-note">Unduh hasil prediksi dan bandingkan beberapa model di halaman <b>Results</b>.</div>',
        unsafe_allow_html=True,
    )
    c2.download_button("Unduh CSV", csv_bytes, file_name=f"prediksi_{res['algo']}.csv",
                       mime="text/csv", key="dl_bawah")
    if c3.button("Lanjut ke Results  →", key="go_results"):
        st.switch_page("pages/4_Results.py")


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
                st.session_state["pred_page"] = 1
                hist = {"Kasus": task_label, "Target": target, "Algoritma": algo, "Test (%)": int(test_size * 100)}
                hist.update({k: round(float(v), 4) for k, v in res["metrics"].items()})
                st.session_state.setdefault("sup_history", []).append(hist)
                st.success("Analisis selesai.")
            except Exception as e:
                st.error(f"Analisis gagal: {e}")

    if "sup_result" in st.session_state:
        st.divider()
        render_hasil(st.session_state["sup_result"])


page()
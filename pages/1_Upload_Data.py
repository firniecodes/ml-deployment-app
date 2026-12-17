from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Upload Data · ML App Kelompok", layout="wide")


# =========================================================
# PENGATURAN TAMPILAN (warna mengikuti halaman Supervised)
# hitam #171717 | amber #F5A623 | cokelat tua #3B2A08 | putih
# =========================================================

CSS = """
<style>

/* ---------- dasar ---------- */
.stApp { background-color: #FFFFFF; color: #1A1A1A; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }
h1, h2, h3 { color: #1A1A1A !important; font-weight: 800 !important; }
p, label { color: #333333; }
hr { border-color: #EBEBEB !important; }

/* ---------- sidebar gelap ---------- */
[data-testid="stSidebar"] { background-color: #171717; }
[data-testid="stSidebar"] * { color: #FFFFFF; }
[data-testid="stSidebarNavLink"] { border-radius: 10px; padding: .55rem .8rem; }
[data-testid="stSidebarNavLink"]:hover { background-color: #232323; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background-color: #262626; }
[data-testid="stSidebarNavLink"][aria-current="page"] * { color: #F5A623 !important; font-weight: 700; }

/* ---------- kartu judul gelap (membungkus judul + stiker) ---------- */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"]:first-child .hero-mark) {
    background-color: #1E1E1E;
    border-top: 3px solid #F5A623;
    border-radius: 16px;
    padding: 1.2rem 1.6rem;
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"]:first-child .hero-mark) h1 { color: #FFFFFF !important; padding-bottom: .2rem; }
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"]:first-child .hero-mark) [data-testid="stCaptionContainer"] * { color: #CFCFCF !important; }
.hero-mark { display: none; }
.kicker { color: #F5A623; font-size: .72rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; margin-bottom: .2rem; }

/* ---------- kotak pesan (cokelat tua) ---------- */
.callout { background-color: #3B2A08; color: #FFFFFF; border-radius: 12px; padding: 1rem 1.3rem; margin: .5rem 0 1rem; line-height: 1.55; }
.callout b, .callout strong { color: #F5A623; }
.callout .mark { color: #F5A623; font-weight: 800; margin-right: .4rem; }

/* ---------- tombol & link ---------- */
.stButton > button {
    background-color: #F5A623; color: #1A1A1A; border: none; border-radius: 8px;
    font-weight: 700; padding: .55rem 1.3rem; transition: 0.2s;
}
.stButton > button:hover { background-color: #E39A1C; color: #1A1A1A; }
a[data-testid="stPageLink-NavLink"] { background-color: #F5A623; border-radius: 8px; padding: .65rem 1.1rem; transition: 0.2s; }
a[data-testid="stPageLink-NavLink"]:hover { background-color: #E39A1C; }
a[data-testid="stPageLink-NavLink"] p { color: #1A1A1A !important; font-weight: 700; }
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] { background: transparent; }

/* ---------- input ---------- */
.stRadio > div { background-color: #F6F6F6; padding: 12px 16px; border-radius: 12px; }
[data-testid="stFileUploader"] { background-color: #FFF8EC; border: 1.5px dashed #F5A623; border-radius: 14px; padding: 15px; }
.stSelectbox > div > div { border-radius: 10px; }
[data-baseweb="slider"] div[role="slider"] { background-color: #F5A623 !important; }

/* ---------- kartu angka ---------- */
[data-testid="stMetric"] { background-color: #FFFFFF; border: 1px solid #EAEAEA; border-top: 4px solid #F5A623; padding: 16px 18px; border-radius: 12px; }
[data-testid="stMetricLabel"] p { color: #6B6B6B; font-weight: 600; }
[data-testid="stMetricValue"] { color: #1A1A1A; font-weight: 800; }

/* ---------- tabel, expander ---------- */
[data-testid="stDataFrame"] { border: 1px solid #EAEAEA; border-radius: 12px; overflow: hidden; }
[data-testid="stExpander"] { border: 1px solid #EAEAEA; border-radius: 12px; }
[data-testid="stAlert"] { border-radius: 12px; }

/* tombol "perbesar gambar" pada stiker disembunyikan */
[data-testid="stImage"] button { display: none; }

</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# =========================================================
# FOLDER STIKER (assets/stickers) DAN DATASET CONTOH
# =========================================================

STICKER_DIR = Path(__file__).resolve().parent.parent / "assets" / "stickers"
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def sticker(name: str, width: int):
    """Tampilkan stiker. Kalau filenya tidak ada, dilewati (aplikasi tidak error)."""
    path = STICKER_DIR / name
    if path.exists():
        st.image(str(path), width=width)


def callout(text: str):
    """Kotak pesan cokelat tua (pengganti st.info / st.success)."""
    st.markdown(f'<div class="callout"><span class="mark">&rsaquo;</span>{text}</div>', unsafe_allow_html=True)


# =========================================================
# BATASAN TUGAS
# =========================================================

MAX_FILE_MB = 5
MAX_ROWS = 5000
MAX_COLS = 30

SAMPLES = {
    "iris.csv": "Iris - klasifikasi & clustering (target: species)",
    "wine.csv": "Wine - klasifikasi & clustering (target: wine_class)",
    "diabetes.csv": "Diabetes - regresi (target: disease_progression)",
    "customers.csv": "Customers - clustering (ada missing values & kategorik)",
}


# =========================================================
# FUNGSI BANTU
# =========================================================

def load_csv(file) -> pd.DataFrame:
    """Baca CSV lalu cek batasan ukuran."""

    size = getattr(file, "size", None)

    if size is not None and size > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(
            f"Ukuran file {size / 1024 / 1024:.2f} MB "
            f"melebihi batas {MAX_FILE_MB} MB."
        )

    try:
        df = pd.read_csv(file, sep=None, engine="python")

    except Exception:
        file.seek(0)

        try:
            df = pd.read_csv(file)

        except Exception as e:
            raise ValueError(f"File tidak bisa dibaca sebagai CSV: {e}")

    if df.empty:
        raise ValueError("Dataset kosong.")

    if df.shape[0] > MAX_ROWS:
        raise ValueError(
            f"Jumlah observasi {df.shape[0]:,} "
            f"melebihi batas {MAX_ROWS:,} baris."
        )

    if df.shape[1] > MAX_COLS:
        raise ValueError(
            f"Jumlah variabel {df.shape[1]} "
            f"melebihi batas {MAX_COLS} variabel."
        )

    df.columns = [str(c).strip() for c in df.columns]

    return df


def save_dataset(df: pd.DataFrame, name: str):
    """Simpan dataset ke session_state (dipakai halaman lain)."""

    if st.session_state.get("df_name") != name:

        for key in ("sup_result", "uns_result", "sup_history", "uns_history"):
            st.session_state.pop(key, None)

    st.session_state["df"] = df
    st.session_state["df_name"] = name


# =========================================================
# HEADER  (stiker: strawberry kiri, kucing kanan)
# =========================================================

with st.container():

    st.markdown('<span class="hero-mark"></span>', unsafe_allow_html=True)

    header_left, header_title, header_right = st.columns([1.2, 5, 1.5])

    with header_left:
        sticker("strawberry.png", 115)

    with header_title:
        st.markdown('<div class="kicker">Langkah 1</div>', unsafe_allow_html=True)
        st.title("Upload Data")
        st.caption(
            "Upload dan eksplorasi dataset sebelum melakukan analisis Machine Learning."
        )

    with header_right:
        sticker("cat.png", 120)

st.divider()

star_col, flower_col, empty_col = st.columns([1, 1, 8])

with star_col:
    sticker("star.png", 55)

with flower_col:
    sticker("flower.png", 65)


# =========================================================
# PILIH SUMBER DATASET  (stiker: bunny + fish di kanan)
# =========================================================

st.subheader("Pilih Sumber Dataset")

source_col, sticker_col = st.columns([5, 1.5])

with source_col:

    source = st.radio(
        "Sumber data",
        ["Upload file CSV", "Gunakan dataset contoh"],
        horizontal=True
    )

    if source == "Upload file CSV":

        uploaded_file = st.file_uploader(
            "Upload Dataset CSV",
            type=["csv"],
            help=f"Maksimal {MAX_FILE_MB} MB."
        )

        if uploaded_file is not None:

            ident = f"{uploaded_file.name}-{uploaded_file.size}"

            if st.session_state.get("df_ident") != ident:

                try:
                    save_dataset(load_csv(uploaded_file), uploaded_file.name)
                    st.session_state["df_ident"] = ident
                    callout("Dataset berhasil diunggah.")

                except ValueError as e:
                    st.error(str(e))
                    st.stop()

    else:

        name = st.selectbox(
            "Dataset contoh",
            list(SAMPLES),
            format_func=lambda n: f"{n} - {SAMPLES[n]}"
        )

        if st.button("Muat dataset contoh"):
            save_dataset(pd.read_csv(SAMPLE_DIR / name), name)
            st.session_state["df_ident"] = f"sample-{name}"

with sticker_col:
    st.write("")
    sticker("bunny.png", 125)
    sticker("fish.png", 145)


# =========================================================
# DATASET AKTIF
# =========================================================

df = st.session_state.get("df")

if df is None:
    callout("Belum ada dataset. Upload file CSV atau pilih dataset contoh untuk memulai.")
    st.stop()

callout(f"Dataset aktif: <b>{st.session_state['df_name']}</b>")


# =========================================================
# PREVIEW DATASET
# =========================================================

st.divider()

st.subheader("Preview Dataset")

n_preview = min(10, len(df))

if len(df) > 5:
    n_preview = st.slider("Jumlah baris yang ditampilkan", 5, min(100, len(df)), n_preview)

st.dataframe(df.head(n_preview))


# =========================================================
# INFORMASI DASAR DATASET
# =========================================================

st.divider()

st.subheader("Informasi Dataset")

n_num = df.select_dtypes(include="number").shape[1]

c1, c2, c3 = st.columns(3)
c1.metric("Jumlah observasi", f"{df.shape[0]:,}")
c2.metric("Jumlah variabel", df.shape[1])
c3.metric("Total missing values", f"{int(df.isna().sum().sum()):,}")

c4, c5, c6 = st.columns(3)
c4.metric("Variabel numerik", n_num)
c5.metric("Variabel kategorik", df.shape[1] - n_num)
c6.metric("Baris duplikat", int(df.duplicated().sum()))


# =========================================================
# DETAIL PER VARIABEL
# =========================================================

info = pd.DataFrame({
    "Variabel": df.columns,
    "Tipe": [str(t) for t in df.dtypes],
    "Missing": df.isna().sum().values,
    "% Missing": (df.isna().mean() * 100).round(2).values,
    "Nilai unik": df.nunique().values,
})

left, right = st.columns([3, 2])

with left:
    st.markdown("**Detail Per Variabel**")
    st.dataframe(info, hide_index=True)

with right:
    st.markdown("**Missing Values Per Variabel**")
    missing = info[info["Missing"] > 0]

    if missing.empty:
        callout("Tidak ada missing values. Datanya bersih.")
    else:
        st.bar_chart(missing.set_index("Variabel")["Missing"], color="#F5A623")


# =========================================================
# STATISTIK DESKRIPTIF
# =========================================================

if n_num > 0:
    with st.expander("Statistik Deskriptif (Variabel Numerik)"):
        st.dataframe(df.describe().T.round(3))


# =========================================================
# PENUTUP: tombol lanjut ke halaman berikutnya
# =========================================================

st.divider()

callout("Dataset siap dipakai. Pilih analisis yang ingin dijalankan.")

nav1, nav2 = st.columns(2)
nav1.page_link("pages/2_Supervised.py", label="Lanjut ke Supervised Learning", icon=":material/arrow_forward:")
nav2.page_link("pages/3_Unsupervised.py", label="Lanjut ke Unsupervised Learning", icon=":material/arrow_forward:")

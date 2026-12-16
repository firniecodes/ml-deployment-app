from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Upload Data", page_icon="📂", layout="wide")

# ---------------------------------------------------------------- batasan tugas
MAX_FILE_MB = 5
MAX_ROWS = 5000
MAX_COLS = 30

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
SAMPLES = {
    "iris.csv": "Iris - klasifikasi & clustering (target: species)",
    "wine.csv": "Wine - klasifikasi & clustering (target: wine_class)",
    "diabetes.csv": "Diabetes - regresi (target: disease_progression)",
    "customers.csv": "Customers - clustering (ada missing values & kategorik)",
}


# ---------------------------------------------------------------- fungsi bantu
def load_csv(file) -> pd.DataFrame:
    """Baca CSV lalu cek batasan ukuran. Error dilempar sebagai ValueError."""
    size = getattr(file, "size", None)
    if size is not None and size > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"Ukuran file {size / 1024 / 1024:.2f} MB melebihi batas {MAX_FILE_MB} MB.")
    try:
        df = pd.read_csv(file, sep=None, engine="python")  # deteksi koma / titik koma otomatis
    except Exception:
        file.seek(0)
        try:
            df = pd.read_csv(file)
        except Exception as e:
            raise ValueError(f"File tidak bisa dibaca sebagai CSV: {e}")
    if df.empty:
        raise ValueError("Dataset kosong.")
    if df.shape[0] > MAX_ROWS:
        raise ValueError(f"Jumlah observasi {df.shape[0]:,} melebihi batas {MAX_ROWS:,} baris.")
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"Jumlah variabel {df.shape[1]} melebihi batas {MAX_COLS} variabel.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def save_dataset(df: pd.DataFrame, name: str):
    """Simpan ke session_state. Jika dataset berganti, hasil analisis lama dihapus."""
    if st.session_state.get("df_name") != name:
        for key in ("sup_result", "uns_result", "sup_history", "uns_history"):
            st.session_state.pop(key, None)
    st.session_state["df"] = df          # <- dipakai halaman lain
    st.session_state["df_name"] = name


# ---------------------------------------------------------------- tampilan
st.title("📂 Upload Data")
st.caption(f"Format CSV, maksimal {MAX_FILE_MB} MB, {MAX_ROWS:,} baris, dan {MAX_COLS} variabel.")

source = st.radio("Sumber data", ["Upload file CSV", "Gunakan dataset contoh"], horizontal=True)

if source == "Upload file CSV":
    uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])
    if uploaded_file is not None:
        ident = f"{uploaded_file.name}-{uploaded_file.size}"
        if st.session_state.get("df_ident") != ident:   # baca ulang hanya jika file baru
            try:
                save_dataset(load_csv(uploaded_file), uploaded_file.name)
                st.session_state["df_ident"] = ident
                st.success("Dataset berhasil diunggah!")
            except ValueError as e:
                st.error(str(e))
                st.stop()
else:
    name = st.selectbox("Dataset contoh", list(SAMPLES), format_func=lambda n: f"{n} - {SAMPLES[n]}")
    if st.button("Muat dataset contoh"):
        save_dataset(pd.read_csv(SAMPLE_DIR / name), name)
        st.session_state["df_ident"] = f"sample-{name}"

df = st.session_state.get("df")
if df is None:
    st.info("Silakan upload file CSV atau pilih dataset contoh.")
    st.stop()

st.success(f"Dataset aktif: **{st.session_state['df_name']}**")

# ---- preview
st.subheader("Preview dataset")
n_preview = min(10, len(df))
if len(df) > 5:
    n_preview = st.slider("Jumlah baris yang ditampilkan", 5, min(100, len(df)), n_preview)
st.dataframe(df.head(n_preview))

# ---- informasi dasar
st.subheader("Informasi dasar dataset")
n_num = df.select_dtypes(include="number").shape[1]
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah observasi", f"{df.shape[0]:,}")
c2.metric("Jumlah variabel", df.shape[1])
c3.metric("Total missing values", f"{int(df.isna().sum().sum()):,}")
c4, c5, c6 = st.columns(3)
c4.metric("Variabel numerik", n_num)
c5.metric("Variabel kategorik", df.shape[1] - n_num)
c6.metric("Baris duplikat", int(df.duplicated().sum()))

info = pd.DataFrame({
    "Variabel": df.columns,
    "Tipe": [str(t) for t in df.dtypes],
    "Missing": df.isna().sum().values,
    "% Missing": (df.isna().mean() * 100).round(2).values,
    "Nilai unik": df.nunique().values,
})

left, right = st.columns([3, 2])
left.markdown("**Detail per variabel**")
left.dataframe(info, hide_index=True)
right.markdown("**Missing values per variabel**")
missing = info[info["Missing"] > 0]
if missing.empty:
    right.success("Tidak ada missing values.")
else:
    right.bar_chart(missing.set_index("Variabel")["Missing"])

if n_num > 0:
    with st.expander("Statistik deskriptif (variabel numerik)"):
        st.dataframe(df.describe().T.round(3))

st.info("Dataset siap dipakai. Lanjut ke menu **Supervised** atau **Unsupervised** di sidebar.")


import streamlit as st

# HERO SECTION
st.markdown("""
<div style="
    background: linear-gradient(120deg, #183B56, #2878A5);
    padding: 40px;
    border-radius: 15px;
    color: white;
    margin-bottom: 30px;
">
    <p style="font-size: 14px; letter-spacing: 2px;">
        MACHINE LEARNING WEB APPLICATION
    </p>
    <h1 style="color: white; font-size: 38px;">
        Explore Your Data with Machine Learning
    </h1>
    <p style="font-size: 18px; color: #E0EAF2;">
        Platform analisis data menggunakan metode
        Supervised Learning dan Unsupervised Learning.
    </p>
</div>
""", unsafe_allow_html=True)

# FITUR APLIKASI
st.subheader("Apa yang Bisa Dilakukan?")

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("🧠 Supervised Learning")
        st.write(
            "Melakukan klasifikasi atau prediksi "
            "berdasarkan data yang memiliki label."
        )

with col2:
    with st.container(border=True):
        st.subheader("🔍 Unsupervised Learning")
        st.write(
            "Menemukan pola dan mengelompokkan data "
            "tanpa menggunakan label."
        )

# ALUR PENGGUNAAN
st.subheader("Alur Penggunaan Aplikasi")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("### 01")
    st.write("**Upload Data**")
    st.caption("Unggah dataset CSV.")

with col2:
    st.markdown("### 02")
    st.write("**Pilih Metode**")
    st.caption("Tentukan algoritma.")

with col3:
    st.markdown("### 03")
    st.write("**Analisis Data**")
    st.caption("Jalankan model.")

with col4:
    st.markdown("### 04")
    st.write("**Lihat Results**")
    st.caption("Evaluasi hasil analisis.")

# ANGGOTA KELOMPOK
with st.expander("Lihat Anggota Kelompok"):
    st.write("""
    1. Firnie Nazwa Salsabila (24031030036)
    2. Rizki Desta Maharani (24031030027)
    3. Riyadh Firdaus (24031030043)
    4. Hasna Dwi Khairunnisas (24031030048)
    5. Azarine Dzakia Isra (24031030050)
    """)

st.divider()

st.caption(
    "Machine Learning Application | Statistics Group Project"
)

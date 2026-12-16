
import streamlit as st

st.set_page_config(
    page_title="ML App Kelompok",
    layout="wide"
)

# PENGATURAN FONT SELURUH HALAMAN
st.markdown("""
<style>
/* Teks biasa */
p, li, label {
    font-size: 18px !important;
}

/* Judul */
h1 {
    font-size: 36px !important;
}

h2 {
    font-size: 28px !important;
}

h3 {
    font-size: 23px !important;
}

/* Sidebar */
[data-testid="stSidebarNav"] span {
    font-size: 20px !important;
    font-weight: 500 !important;
}

[data-testid="stSidebarNav"] a {
    padding-top: 10px !important;
    padding-bottom: 10px !important;
}

/* Tombol dan input */
button, input, textarea {
    font-size: 20px !important;
}
</style>
""", unsafe_allow_html=True)

menu = st.navigation([
    st.Page("home.py", title="Home", default=True),
    st.Page("pages/1_Upload_Data.py", title="Upload Data"),
    st.Page("pages/2_Supervised.py", title="Supervised Learning"),
    st.Page("pages/3_Unsupervised.py", title="Unsupervised Learning"),
    st.Page("pages/4_Results.py", title="Results"),
])

menu.run()

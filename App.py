
import streamlit as st

st.set_page_config(
    page_title="ML App Kelompok",
    layout="wide"
)

st.markdown("""
<style>

/* Background sidebar */
[data-testid="stSidebar"] {
    background-color: #171717;
}

/* Teks menu sidebar */
[data-testid="stSidebarNav"] a {
    color: #D1D5DB !important;
    border-radius: 10px;
    margin: 5px 8px;
    padding: 10px 12px;
    transition: 0.2s ease;
}

/* Hover menu */
[data-testid="stSidebarNav"] a:hover {
    background-color: #292929 !important;
    color: #FFFFFF !important;
}

/* Menu aktif */
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background-color: #292929 !important;
    color: #F59E0B !important;
    font-weight: 700;
}

/* Ikon menu */
[data-testid="stSidebarNav"] span {
    color: inherit !important;
}

/* Garis pemisah sidebar */
[data-testid="stSidebar"] hr {
    border-color: #333333;
}

/* Background area sidebar */
[data-testid="stSidebarContent"] {
    background-color: #171717;
}

</style>
""", unsafe_allow_html=True)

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
    st.Page(
        "home.py",
        title="Home",
        icon=":material/dashboard:",
        default=True
    ),

    st.Page(
        "pages/1_Upload_Data.py",
        title="Upload Data",
        icon=":material/cloud_upload:"
    ),

    st.Page(
        "pages/2_Supervised.py",
        title="Supervised Learning",
        icon=":material/psychology:"
    ),

    st.Page(
        "pages/3_Unsupervised.py",
        title="Unsupervised Learning",
        icon=":material/hub:"
    ),

    st.Page(
        "pages/4_Results.py",
        title="Results",
        icon=":material/analytics:"
    ),
])

menu.run()


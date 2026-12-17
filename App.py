import streamlit as st

st.set_page_config(
    page_title="PatternLab",
    layout="wide"
)

st.markdown("""
<style>

/* Background sidebar */
[data-testid="stSidebarContent"] {
    background-color: #171717;
    display: flex;
    flex-direction: column;
}

/* Ikon tutup sidebar (<<) */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapseButton"] svg {
    color: #D1D5DB !important;
    fill: #D1D5DB !important;
}

[data-testid="stSidebarCollapseButton"] button:hover {
    background-color: #292929 !important;
}

/* Menu ditaruh di bawah nama app */
[data-testid="stSidebarNav"] {
    order: 2;
}

/* Nama app ditaruh di atas menu */
[data-testid="stSidebarUserContent"] {
    order: auto;
    padding-top: 0;
    padding-bottom: 0;
}
[data-testid="stSidebarUserContent"] {
    order: 1;
    padding-top: 0 !important;
    padding-bottom: 14px !important;
    margin-top: -2.8rem;
}
[data-testid="stSidebarNav"] {
    order: 2;
    padding-top: 0;
}

/* Nama app */
.sidebar-brand {
    display: flex;
    flex-direction: column;
    padding: 0 12px 4px 12px;
}
.sidebar-brand .brand-name {
    color: #F59E0B;
    font-size: 28px;
    font-weight: 800;
    line-height: 1.1;
}
.sidebar-brand .brand-sub {
    color: #9CA3AF;
    font-size: 12px;
    letter-spacing: 1px;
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

/* TEAM DI BAGIAN BAWAH SIDEBAR */
.st-key-sidebar_team {
    position: fixed;
    bottom: 16px;
    left: 16px;
    width: calc(21rem - 32px);
    border-top: 1px solid #333333;
    padding-top: 12px;
}
.team-side-title {
    color: #F59E0B;
    font-size: 13px !important;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin: 0 0 4px 0;
}
.team-side-class {
    color: #D1D5DB;
    font-size: 13px !important;
    line-height: 1.4;
    margin: 0 0 8px 0;
}
.team-side-member {
    color: #9CA3AF;
    font-size: 12px !important;
    line-height: 1.6;
    margin: 0;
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

# NAMA APP DI SIDEBAR
st.sidebar.markdown("""
<div class="sidebar-brand">
    <span class="brand-name">PatternLab</span>
    <span class="brand-sub">MACHINE LEARNING APP</span>
</div>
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

    st.Page("about.py", title="Tentang Kami",
                icon=":material/group:"),
    ],
)

menu.run()
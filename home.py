
import streamlit as st
import textwrap

# ==========================================
# GLOBAL HOME STYLE
# ==========================================

st.markdown("""
<style>

/* BACKGROUND */
.stApp {
    background-color: #F5F6F8;
}

/* MAIN CONTENT */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* SECTION HEADINGS */
h2, h3 {
    color: #252525;
}

/* HERO */
.hero-section {
    background: linear-gradient(120deg, #171717, #292929);
    padding: 42px;
    border-radius: 16px;
    margin-bottom: 32px;
    border: 1px solid #383838;
}

.hero-label {
    color: #F59E0B;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title .hero-brand {
    color: #F59E0B;
    font-size: 54px;
    font-weight: 800;
    line-height: 1.1;
}

.hero-title .hero-tagline {
    color: #FFFFFF;
    font-size: 34px;
    font-weight: 500;
}

.hero-title .hero-brand {
    color: #F59E0B;
}

.hero-description {
    color: #D1D5DB;
    font-size: 17px;
    line-height: 1.6;
    margin-bottom: 0;
}

/* FEATURE CARDS */
.feature-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 22px;
    min-height: 145px;
    transition: 0.2s ease;
}

.feature-card:hover {
    border-color: #F59E0B;
    box-shadow: 0 5px 18px rgba(0,0,0,0.06);
    transform: translateY(-2px);
}

.feature-icon {
    width: 35px;
    height: 35px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 10px;
    overflow: visible;
}

.feature-icon svg {
    width: 30px;
    height: 30px;
    display: block;
    overflow: visible;
    flex-shrink: 0;
}

.feature-title {
    color: #252525;
    font-size: 18px;
    font-weight: 750;
    margin-bottom: 8px;
}

.feature-description {
    color: #737373;
    font-size: 14px;
    line-height: 1.5;
}

/* WORKFLOW */
.workflow-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 20px;
    min-height: 155px;
}

.workflow-number {
    color: #F59E0B;
    font-size: 27px;
    font-weight: 800;
}

.workflow-title {
    color: #252525;
    font-size: 16px;
    font-weight: 700;
    margin-top: 8px;
}

.workflow-description {
    color: #858585;
    font-size: 13px;
    min-height: 40px;
}

/* TEAM */
.team-heading {
    color: #252525;
    font-size: 28px;
    font-weight: 800;
    margin-bottom: 4px;
}

.team-description {
    color: #858585;
    font-size: 14px;
    margin-bottom: 18px;
}

.member-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 13px;
    padding: 17px 20px;
    margin-bottom: 11px;
    display: flex;
    align-items: center;
    gap: 17px;
    transition: 0.2s ease;
}

.member-card:hover {
    border-color: #F59E0B;
    box-shadow: 0 4px 14px rgba(0,0,0,0.05);
}

.member-number {
    background: #292929;
    color: #F59E0B;
    width: 42px;
    height: 42px;
    min-width: 42px;
    border-radius: 11px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 14px;
}

.member-name {
    color: #252525;
    font-size: 16px;
    font-weight: 700;
}

.member-nim {
    color: #858585;
    font-size: 13px;
    margin-top: 4px;
}

/* TEAM BUTTON */
div[data-testid="stButton"] > button {
    background: #202020;
    color: #F59E0B;
    border: 1px solid #383838;
    border-radius: 12px;
    min-height: 52px;
    font-weight: 700;
    font-size: 15px;
    transition: 0.2s ease;
}

div[data-testid="stButton"] > button:hover {
    background: #F59E0B;
    color: #171717;
    border: 1px solid #F59E0B;
    transform: translateY(-2px);
}

/* PAGE LINKS */
a[data-testid="stPageLink-NavLink"] {
    background: #FFFFFF;
    color: #292929;
    border: 1px solid #E5E7EB;
    border-radius: 9px;
    transition: 0.2s ease;
}

a[data-testid="stPageLink-NavLink"]:hover {
    border-color: #F59E0B;
    color: #B7791F;
    background: #FFFBEB;
}

/* KOTAK ALUR */
.st-key-card_1, .st-key-card_2, .st-key-card_3, .st-key-card_4 {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 14px;
    min-height: 270px;
}

/* TOMBOL BERWARNA (selector dibuat spesifik supaya mengalahkan CSS tombol lama) */
.st-key-btn_upload div[data-testid="stButton"] > button {
    background: #F59E0B !important;
    border: none !important;
}
.st-key-btn_upload div[data-testid="stButton"] > button p {color: #171717 !important;}

.st-key-btn_sup div[data-testid="stButton"] > button {
    background: #292929 !important;
    border: none !important;
}
.st-key-btn_sup div[data-testid="stButton"] > button p {color: #F59E0B !important;}

.st-key-btn_unsup div[data-testid="stButton"] > button {
    background: #D97706 !important;
    border: none !important;
}
.st-key-btn_unsup div[data-testid="stButton"] > button p {color: #FFFFFF !important;}

[class*="st-key-btn_"] div[data-testid="stButton"] > button {
    min-height: 44px;
    margin-top: 6px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero-section">
<div class="hero-label">MACHINE LEARNING WEB APPLICATION</div>
<div class="hero-title">
<span class="hero-brand">PatternLab</span><br>
<span class="hero-tagline">Explore Patterns in Your Data</span>
</div>
<div class="hero-description">
Platform analisis data menggunakan metode
Supervised Learning dan Unsupervised Learning.
</div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# FITUR APLIKASI
# ==========================================

st.subheader("Apa yang Bisa Dilakukan?")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">
            <svg width="28" height="28" viewBox="0 0 32 32"
                 fill="none" stroke="#F59E0B"
                 stroke-width="1.8" stroke-linecap="round"
                 stroke-linejoin="round">
                    <path d="M16 6 C13 3 8 5 8 9 C4 9 3 14 6 16 C3 20 6 24 10 23 C12 27 15 26 16 24"/>
                    <path d="M16 6 C19 3 24 5 24 9 C28 9 29 14 26 16 C29 20 26 24 22 23 C20 27 17 26 16 24"/>
                    <path d="M16 6 V24"/>
                    <path d="M8 11 C12 11 12 14 11 16"/>
                    <path d="M24 11 C20 11 20 14 21 16"/>
                    <path d="M7 19 C10 18 12 20 12 22"/>
                    <path d="M25 19 C22 18 20 20 20 22"/>
            </svg>
        </div>
        <div class="feature-title">Supervised Learning</div>
        <div class="feature-description">
            Klasifikasi dan prediksi.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">
            <svg width="25" height="25" viewBox="0 0 24 24"
                 fill="none" stroke="#F59E0B"
                 stroke-width="1.8" stroke-linecap="round"
                 stroke-linejoin="round">
                <path d="M9 3H5a2 2 0 0 0-2 2v4"/>
                <path d="M15 3h4a2 2 0 0 1 2 2v4"/>
                <path d="M3 15v4a2 2 0 0 0 2 2h4"/>
                <path d="M21 15v4a2 2 0 0 1-2 2h-4"/>
                <circle cx="10.5" cy="10.5" r="3.5"/>
                <path d="m13 13 3 3"/>
            </svg>
        </div>
        <div class="feature-title">Unsupervised Learning</div>
        <div class="feature-description">
            Menemukan pola data.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# ALUR PENGGUNAAN
# ==========================================

st.write("")
st.subheader("Alur Penggunaan Aplikasi")

col1, col2, col3, col4 = st.columns(4)

with col1:
    with st.container(border=True, key="card_1"):
        st.markdown("""
        <div class="workflow-number">01</div>
        <div class="workflow-title">Upload Data</div>
        <div class="workflow-description">Unggah dataset CSV.</div>
        """, unsafe_allow_html=True)
        with st.container(key="btn_upload"):
            if st.button("Upload CSV", key="go_upload", use_container_width=True):
                st.switch_page("pages/1_Upload_Data.py")

with col2:
    with st.container(key="card_2"):
        st.markdown("""
        <div class="workflow-number">02</div>
        <div class="workflow-title">Pilih Metode</div>
        <div class="workflow-description">Tentukan algoritma.</div>
        """, unsafe_allow_html=True)
        with st.container(key="btn_sup"):
            if st.button("Supervised Learning", key="go_sup", use_container_width=True):
                st.switch_page("pages/2_Supervised.py")
        with st.container(key="btn_unsup"):
            if st.button("Unsupervised Learning", key="go_unsup", use_container_width=True):
                st.switch_page("pages/3_Unsupervised.py")

with col3:
    with st.container(key="card_3"):
        st.markdown("""
        <div class="workflow-number">03</div>
        <div class="workflow-title">Analisis Data</div>
        <div class="workflow-description">Jalankan model.</div>
        """, unsafe_allow_html=True)

with col4:
    with st.container(key="card_4"):
        st.markdown("""
        <div class="workflow-number">04</div>
        <div class="workflow-title">Lihat Results</div>
        <div class="workflow-description">Evaluasi hasil analisis.</div>
        """, unsafe_allow_html=True)

# ==========================================
# MEET OUR TEAM
# ==========================================

st.write("")

st.markdown("""
<div class="team-heading">Meet Our Team</div>
""", unsafe_allow_html=True)

# Inisialisasi session state
if "show_team" not in st.session_state:
    st.session_state["show_team"] = False

# Tombol Meet Our Team
button_label = (
    "HIDE OUR TEAM  ↑"
    if st.session_state["show_team"]
    else "MEET OUR TEAM  ↓"
)

if st.button(
    button_label,
    key="team_button",
    icon=":material/group:",
    use_container_width=True
):
    st.session_state["show_team"] = not st.session_state["show_team"]
    st.rerun()

# Tampilkan anggota jika tombol aktif
if st.session_state["show_team"]:

    members = [
        ("01", "Rizki Desta Maharani", "24031030027"),
        ("02", "Firnie Nazwa Salsabila", "24031030036"),
        ("03", "Riyadh Firdaus", "24031030043"),
        ("04", "Hasna Dwi Khairunnisa", "24031030048"),
        ("05", "Azarine Dzakia Isra", "24031030050")
    ]

    st.write("")

    for number, name, nim in members:

        card = f"""
        <div class="member-card">
            <div class="member-number">{number}</div>
            <div>
                <div class="member-name">{name}</div>
                <div class="member-nim">{nim}</div>
            </div>
        </div>
        """

        st.markdown(
            textwrap.dedent(card),
            unsafe_allow_html=True
        )


# ==========================================
# FOOTER
# ==========================================

st.write("")

st.markdown("""
<div style="
    border-top: 1px solid #E5E7EB;
    padding-top: 16px;
    color: #929292;
    font-size: 12px;
    text-align: center;
">
    Machine Learning Application | Statistics Group Project
</div>
""", unsafe_allow_html=True)

import streamlit as st
import base64
from pathlib import Path

members = [
    {"no": "01", "name": "Rizki Desta Maharani", "nim": "24031030027",
     "tasks": ["Supervised Learning page", "Model training & prediction"]},
    {"no": "02", "name": "Firnie Nazwa Salsabila", "nim": "24031030036",
     "tasks": ["Home page", "Sidebar navigation", "About Us page"]},
    {"no": "03", "name": "Riyadh Firdaus", "nim": "24031030043",
     "tasks": ["Supervised model evaluation", "Evaluation visualization", "Results page"]},
    {"no": "04", "name": "Hasna Dwi Khairunnisa", "nim": "24031030048",
     "tasks": ["Unsupervised Learning page", "Clustering algorithms & evaluation"]},
    {"no": "05", "name": "Azarine Dzakia Isra", "nim": "24031030050",
     "tasks": ["Upload Data page", "Dataset preview & info", "Data preprocessing"]},
]

def logo_b64(nama_file):
    path = Path(__file__).parent / "assets" / nama_file
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode()
    return ""

LOGO_UNY = logo_b64("logo_uny.png")

st.markdown("""
<style>
.stApp {background-color: #F5F6F8;}

/* HERO */
.about-hero {
    background: linear-gradient(120deg, #171717, #292929);
    border: 1px solid #383838;
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 28px;
}
.about-hero .label {color: #F59E0B; font-size: 13px; font-weight: 700; letter-spacing: 2px; margin-bottom: 10px;}
.about-hero .title {color: #FFFFFF; font-size: 34px; font-weight: 800; margin-bottom: 8px;}
.about-hero .sub {color: #D1D5DB; font-size: 15px; line-height: 1.6;}

.about-hero .uny-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    color: #D1D5DB;
    font-size: 15px;
}
.about-hero .uny-logo {
    width: 32px;
    height: 32px;
    object-fit: contain;
}

/* KARTU ANGGOTA */
[class*="st-key-member_"] {
    position: relative;
    margin-bottom: 11px;
    gap: 0 !important;
}
.member-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 13px;
    padding: 17px 20px;
    display: flex;
    align-items: center;
    gap: 17px;
    transition: 0.2s ease;
}
[class*="st-key-member_"]:hover .member-card {
    border-color: #F59E0B;
    box-shadow: 0 4px 14px rgba(0,0,0,0.05);
}
.member-number {
    background: #292929; color: #F59E0B;
    width: 42px; height: 42px; min-width: 42px;
    border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 14px;
}
.member-name {color: #252525; font-size: 16px; font-weight: 700;}
.member-nim {color: #858585; font-size: 13px; margin-top: 4px;}

/* tombol transparan menutupi seluruh kartu */
[class*="st-key-member_"] [data-testid="stElementContainer"]:has(button) {
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    z-index: 2;
}
[class*="st-key-member_"] button {
    width: 100%;
    height: 100%;
    opacity: 0;
    cursor: pointer;
}

/* KARTU POP-UP */
/* KARTU POP-UP (potret, teks di tengah) */
div[data-testid="stDialog"] div[role="dialog"] {
    width: 340px !important;
    max-width: 92vw !important;
    border-radius: 22px;
}
.popup-card {
    text-align: center;
    padding: 18px 6px 26px 6px;
    min-height: 380px;
    display: flex;
    flex-direction: column;
    align-items: center;
}
.popup-badge {
    background: #292929;
    color: #F59E0B;
    width: 64px;
    height: 64px;
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 22px;
    margin-bottom: 18px;
}
.popup-name {color: #252525; font-size: 22px !important; font-weight: 800; margin: 0; line-height: 1.3;}
.popup-nim {color: #858585; font-size: 15px !important; margin: 4px 0 22px 0;}
.popup-label {
    color: #B45309;
    font-size: 13px !important;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin: 0 0 10px 0;
}
.popup-card ul {list-style: none; margin: 0; padding: 0;}
.popup-card li {
    color: #525252;
    font-size: 16px !important;
    line-height: 1.6;
    background: #FEF3C7;
    border-radius: 20px;
    padding: 5px 16px;
    margin: 6px 0;
}
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="about-hero">
    <div class="label">THE TEAM BEHIND PATTERNLAB</div>
    <div class="title">Meet Our Team</div>
    <div class="sub">Group project from <b>Statistika G 2024</b></div>
    <div class="uny-row">
        <img class="uny-logo" src="data:image/png;base64,{LOGO_UNY}">
        <span>Universitas Negeri Yogyakarta</span>
    </div>
</div>

""", unsafe_allow_html=True)

@st.dialog("Team Member")
def show_member(m):
    items = "".join(f"<li>{t}</li>" for t in m["tasks"])
    st.markdown(
        '<div class="popup-card">'
        f'<div class="popup-badge">{m["no"]}</div>'
        f'<p class="popup-name">{m["name"]}</p>'
        f'<p class="popup-nim">{m["nim"]}</p>'
        '<p class="popup-label">TASKS</p>'
        f'<ul>{items}</ul>'
        '</div>',
        unsafe_allow_html=True,
    )


for i, m in enumerate(members):
    with st.container(key=f"member_{i}"):
        st.markdown(
            '<div class="member-card">'
            f'<div class="member-number">{m["no"]}</div>'
            '<div>'
            f'<div class="member-name">{m["name"]}</div>'
            f'<div class="member-nim">{m["nim"]}</div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("open", key=f"open_{i}"):
            show_member(m)

# FOOTER
st.write("")
st.markdown("""
<div style="border-top: 1px solid #E5E7EB; padding-top: 16px; color: #929292;
font-size: 12px; text-align: center;">
    Machine Learning Application | Statistics Group Project
</div>
""", unsafe_allow_html=True)
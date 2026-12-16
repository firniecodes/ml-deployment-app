import streamlit as st

st.title("Unsupervised Learning")

if "df" not in st.session_state:
    st.warning("Upload data dulu di halaman Upload Data.")
    st.stop()

df = st.session_state["df"]
# TODO (Orang 4): pilih fitur, algoritma clustering, parameter, visualisasi, metrik
# Simpan hasil ke: st.session_state["cluster_result"]
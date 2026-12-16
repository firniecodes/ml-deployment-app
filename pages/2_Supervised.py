import streamlit as st

st.title("Supervised Learning")

if "df" not in st.session_state:
    st.warning("Upload data dulu di halaman Upload Data.")
    st.stop()

df = st.session_state["df"]
# TODO (Orang 2): pilih target/fitur, algoritma, parameter, split data, training
# TODO (Orang 3): metrik evaluasi + visualisasi
# Simpan hasil ke: st.session_state["pred_result"]
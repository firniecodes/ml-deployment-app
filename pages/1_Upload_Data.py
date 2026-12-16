import streamlit as st
import pandas as pd 

st.title("Upload Data")
# TODO (Orang 1): upload CSV, preview, info dataset
# Simpan dataset ke: st.session_state["df"]
uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state["df"] = df
    st.success("Dataset berhasil diunggah!") 
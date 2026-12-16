"""Halaman Results: ringkasan hasil, perbandingan model, dan unduhan CSV."""
import pandas as pd
import streamlit as st

from modules import supervised, unsupervised


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def page():
    st.header("📊 Results")
    sup, uns = st.session_state.get("sup_result"), st.session_state.get("uns_result")
    if sup is None and uns is None:
        st.info("Belum ada hasil analisis. Jalankan **Supervised** atau **Unsupervised Learning** terlebih dahulu.")
        st.stop()

    tab_s, tab_u = st.tabs(["Supervised Learning", "Unsupervised Learning"])

    with tab_s:
        if sup is None:
            st.info("Belum ada hasil supervised learning.")
        else:
            supervised.render_result(sup)
            st.download_button("⬇️ Download hasil prediksi (CSV)", _csv(sup["pred_df"]),
                               file_name="hasil_prediksi.csv", mime="text/csv", key="dl_sup")
        hist = st.session_state.get("sup_history")
        if hist:
            st.divider()
            st.subheader("Perbandingan model yang pernah dijalankan")
            st.dataframe(pd.DataFrame(hist), width="stretch")

    with tab_u:
        if uns is None:
            st.info("Belum ada hasil clustering.")
        else:
            unsupervised.render_result(uns)
            st.download_button("⬇️ Download hasil clustering (CSV)", _csv(uns["df_out"]),
                               file_name="hasil_clustering.csv", mime="text/csv", key="dl_uns")
        hist = st.session_state.get("uns_history")
        if hist:
            st.divider()
            st.subheader("Perbandingan algoritma yang pernah dijalankan")
            st.dataframe(pd.DataFrame(hist), width="stretch")

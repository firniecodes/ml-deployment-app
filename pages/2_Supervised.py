import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.supervised_models import (
    ALGORITHMS,
    TASKS,
    detect_task,
    split_columns,
    train_and_evaluate,
)


def require_data() -> pd.DataFrame:
    if "df" not in st.session_state:
        st.warning("Upload dataset dulu di halaman Upload Data.")
        st.stop()
    return st.session_state["df"]
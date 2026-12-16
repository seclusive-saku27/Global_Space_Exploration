# =====================================================================
# main.py : application entry point.
# Run with:   python main.py
# =====================================================================

import os
import sys


def running_inside_streamlit():
    """True when Streamlit is already running this file."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


# If the user typed "python main.py", start the Streamlit server for them.
if __name__ == "__main__" and not running_inside_streamlit():
    from streamlit.web import cli as streamlit_cli
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    sys.argv = ["streamlit", "run", os.path.abspath(__file__), "--browser.gatherUsageStats=false"]
    sys.exit(streamlit_cli.main())


import streamlit as st

from analysis_modules import data_loading, preprocessing, eda_statistics, business_analysis, prediction

st.set_page_config(page_title="Data Analysis Studio", page_icon="📊", layout="wide")
st.session_state["chart_counter"] = 0      # reset chart ids on every run

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,160,0.10); border-radius: 12px; padding: 12px 16px;}
h1 {background: linear-gradient(90deg,#6366f1,#06b6d4); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
</style>
""", unsafe_allow_html=True)

PAGES = {
    "📂 Upload & Understand": data_loading.show_page,
    "🧹 Preprocessing (Before vs After)": preprocessing.show_page,
    "📊 EDA Dashboard": eda_statistics.show_eda_page,
    "🧮 Statistics": eda_statistics.show_statistics_page,
    "💼 Business & Profit/Loss": business_analysis.show_page,
    "🤖 Prediction": prediction.show_prediction_page,
    "📈 Forecasting": prediction.show_forecast_page,
}

st.sidebar.title("📊 Data Analysis Studio")
page_name = st.sidebar.radio("Navigate", list(PAGES.keys()))
if data_loading.get_original() is not None:
    st.sidebar.success("Dataset: " + str(st.session_state.get("file_name")))
    st.sidebar.caption("Original: " + f"{len(data_loading.get_original()):,}" + " rows | Working copy: " + f"{len(data_loading.get_working()):,}" + " rows")

PAGES[page_name]()

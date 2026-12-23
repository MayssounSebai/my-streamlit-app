import streamlit as st

NAVY = "#070D24"
PANEL = "#0F1D45"
BLUE = "#3566D6"
ORANGE = "#8CC4FF"  # now light blue; name kept so your imports still work
TEXT = "#EAF0FF"

def apply_theme():
    st.markdown(f"""
<style>
.stApp, [data-testid="stHeader"] {{ background-color: {NAVY}; color: {TEXT}; }}
[data-testid="stSidebar"] {{ background-color: {PANEL}; border-right: 2px solid {BLUE}; }}
h1, h2, h3 {{ color: {ORANGE} !important; }}
[data-testid="stMetric"] {{
    background-color: {PANEL};
    padding: 18px;
    border-radius: 10px;
    border-left: 5px solid {BLUE};
}}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    background-color: {ORANGE};
    color: {NAVY};
    border: 1px solid {ORANGE};
}}
hr {{ border-color: {BLUE}; }}
</style>
""", unsafe_allow_html=True)

import streamlit as st

NAVY = "#0A1230"
PANEL = "#132050"
BLUE = "#4C7DFF"
ORANGE = "#FF8C1A"
TEXT = "#EAF0FF"


def apply_theme():
    st.markdown(f"""
<style>
.stApp, [data-testid="stHeader"] {{ background-color: {NAVY}; color: {TEXT}; }}
[data-testid="stSidebar"] {{
    background-color: {PANEL};
    border-right: 2px solid {ORANGE};
}}
h1, h2, h3 {{ color: {ORANGE} !important; }}
[data-testid="stMetric"] {{
    background-color: {PANEL};
    padding: 18px;
    border-radius: 10px;
    border-left: 5px solid {ORANGE};
}}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    background-color: {ORANGE};
    color: {NAVY};
    border: 1px solid {ORANGE};
    border-radius: 8px;
    font-weight: 600;
}}
.stButton > button:hover, .stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {{
    background-color: {BLUE};
    border-color: {BLUE};
    color: {NAVY};
}}
hr {{ border-color: {BLUE}; }}
</style>
""", unsafe_allow_html=True)

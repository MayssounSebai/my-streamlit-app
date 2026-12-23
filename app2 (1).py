import plotly.express as px
import streamlit as st
from supabase import create_client
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from streamlit_cookies_controller import CookieController
from theme import apply_theme, ORANGE, BLUE

# PAGE SETTINGS (must come before other Streamlit commands)
st.set_page_config(
    page_title="DDoS Security Monitor",
    page_icon="🛡️",
    layout="wide"
)
apply_theme()

cookies = CookieController()
COOKIE = "ddos_refresh_token"

supabase = create_client(
    st.secrets["supabase"]["url"],
    st.secrets["supabase"]["key"]
)
# SUPABASE ADMIN CLIENT
supabase_admin = create_client(
    st.secrets["supabase"]["url"],
    st.secrets["supabase"]["admin_key"]
)

# USER LOGIN
def start_session(result):
    profile = supabase.table("profiles").select("*").eq(
        "auth_user_id", str(result.user.id)
    ).single().execute().data

    if not profile or not profile["is_active"]:
        return False

    st.session_state["profile"] = profile
    st.session_state["new_token"] = result.session.refresh_token
    st.session_state.pop("logged_out", None)
    return True

def end_session():
    supabase.auth.sign_out()
    st.session_state.pop("profile", None)
    st.session_state.pop("new_token", None)
    st.session_state["logged_out"] = True

# Restore the login after a refresh
if "profile" not in st.session_state and not st.session_state.get("logged_out"):
    token = st.context.cookies.get(COOKIE)
    if token:
        try:
            start_session(supabase.auth.refresh_session(token))
        except Exception:
            pass  # expired or invalid token: show the login form

if "profile" not in st.session_state:

    if st.session_state.get("logged_out"):
        cookies.set(COOKIE, "", max_age=0)

    st.title("🛡️ DDoS Security Monitor")
    st.subheader("Login")

    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        login_button = st.form_submit_button("Login")

    if login_button:
        try:
            if not email or not password:
                st.warning("Please enter your email and password.")
                st.stop()

            # Authenticate with Supabase
            auth_response = supabase.auth.sign_in_with_password({
                "email": email.strip(),
                "password": password
            })

            # Verify authentication response
            if not auth_response.user:
                st.error("Authentication failed.")
                st.stop()

            user_id = str(auth_response.user.id)

            # Retrieve user profile
            profile_response = (
                supabase.table("profiles")
                .select("*")
                .eq("auth_user_id", user_id)
                .maybe_single()
                .execute()
            )

            profile = profile_response.data

            if not profile:
                supabase.auth.sign_out()
                st.error("No profile found for this account.")
                st.stop()

            if not profile.get("is_active", False):
                supabase.auth.sign_out()
                st.error("Your account is inactive.")
                st.stop()

            # Save authenticated profile
            st.session_state["profile"] = profile

            st.success("Login successful!")
            st.rerun()

        except Exception as e:
            st.error(f"Login error: {e}")

    st.stop()

# Save the newest token (Supabase replaces it after each use)
if "new_token" in st.session_state:
    cookies.set(COOKIE, st.session_state.pop("new_token"), max_age=7 * 24 * 3600)

# LOGGED-IN USER INFO
profile = st.session_state["profile"]

# CHECK ACCOUNT STATUS ON EVERY APP RUN
active_result = supabase_admin.table("profiles").select(
    "is_active"
).eq("auth_user_id", profile["auth_user_id"]).execute()

if not active_result.data or not active_result.data[0]["is_active"]:
    end_session()
    st.error("Your account is inactive. Please contact the Director.")
    st.stop()

user_role = (profile.get("role") or "Employee").strip().lower()

with st.sidebar:
    st.markdown("### 👤 Account")
    st.write(f"**Name:** {profile.get('full_name') or profile.get('username', 'User')}")
    st.write(f"**Role:** {profile.get('role', 'User')}")

    if st.button("Logout", use_container_width=True):
        end_session()
        st.rerun()

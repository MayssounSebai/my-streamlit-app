
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from supabase import create_client
from streamlit_cookies_controller import CookieController

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DDoS Security Monitor",
    page_icon="🛡️",
    layout="wide"
)

# =====================================================
# 2. CYBERSECURITY THEME
# =====================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #090514, #160b2e, #0b0618);
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #160b2e, #090514);
    border-right: 1px solid #9333ea;
}

h1, h2, h3 {
    color: #c084fc !important;
    text-shadow: 0 0 12px rgba(192,132,252,0.4);
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1a1033, #261447);
    border: 1px solid #9333ea;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #e9d5ff;
}

.stButton button {
    background: linear-gradient(90deg, #7e22ce, #a855f7);
    color: white;
    border-radius: 10px;
    border: 1px solid #c084fc;
}

[data-testid="stPlotlyChart"] {
    border: 1px solid #6b21a8;
    border-radius: 12px;
    padding: 8px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. PROJECT PATHS
# =====================================================

PROJECT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT / "models" / "random_forest_cicids2017.joblib"
DATA_PATH = PROJECT / "results" / "X_test_reduced.csv"
LABEL_PATH = PROJECT / "results" / "y_test.csv"

# =====================================================
# 4. SUPABASE CONFIGURATION
# =====================================================

supabase = create_client(
    st.secrets["supabase"]["url"],
    st.secrets["supabase"]["key"]
)

supabase_admin = create_client(
    st.secrets["supabase"]["url"],
    st.secrets["supabase"]["admin_key"]
)

# =====================================================
# 5. COOKIE CONFIGURATION
# =====================================================

cookies = CookieController()

COOKIE = "ddos_refresh_token"

# Wait until the browser cookie component is ready
if not cookies.ready():
    st.stop()

# =====================================================
# 6. AUTHENTICATION FUNCTIONS
# =====================================================

def start_session(auth_response):

    if (
        not auth_response
        or not auth_response.user
        or not auth_response.session
    ):
        return False

    user_id = str(auth_response.user.id)

    profile_response = (
        supabase.table("profiles")
        .select("*")
        .eq("auth_user_id", user_id)
        .maybe_single()
        .execute()
    )

    profile = profile_response.data

    if not profile:
        return False

    if not profile.get("is_active", False):
        return False

    st.session_state["profile"] = profile

    st.session_state["new_token"] = (
        auth_response.session.refresh_token
    )

    st.session_state.pop("logged_out", None)

    return True


def end_session():

    try:
        supabase.auth.sign_out()
    except Exception:
        pass

    st.session_state.pop("profile", None)
    st.session_state.pop("new_token", None)

    st.session_state["logged_out"] = True

    try:
        cookies.remove(COOKIE)
    except Exception:
        pass


# =====================================================
# 7. RESTORE LOGIN AFTER PAGE REFRESH
# =====================================================

if (
    "profile" not in st.session_state
    and not st.session_state.get("logged_out")
):

    token = cookies.get(COOKIE)

    if token:

        try:
            refresh_response = supabase.auth.refresh_session(token)

            if not start_session(refresh_response):
                supabase.auth.sign_out()
                cookies.remove(COOKIE)

        except Exception:
            try:
                cookies.remove(COOKIE)
            except Exception:
                pass


# =====================================================
# 8. LOGIN PAGE
# =====================================================

if "profile" not in st.session_state:

    st.title("🛡️ DDoS Security Monitor")
    st.subheader("Secure Login")

    st.write("Please authenticate to access the security dashboard.")

    with st.form("login_form"):

        email = st.text_input("Email")

        password = st.text_input(
            "Password",
            type="password"
        )

        login_button = st.form_submit_button(
            "Login",
            use_container_width=True
        )

    if login_button:

        if not email.strip() or not password:

            st.warning("Please enter your email and password.")

        else:

            try:

                auth_response = supabase.auth.sign_in_with_password({
                    "email": email.strip(),
                    "password": password
                })

                if start_session(auth_response):

                    st.success("Login successful!")

                    st.rerun()

                else:

                    supabase.auth.sign_out()

                    st.error(
                        "Your profile was not found or your account is inactive."
                    )

            except Exception as e:

                st.error(f"Login error: {e}")

    st.stop()


# =====================================================
# 9. SAVE REFRESH TOKEN
# =====================================================

if "new_token" in st.session_state:

    new_token = st.session_state.pop("new_token")

    cookies.set(
        COOKIE,
        new_token,
        max_age=7 * 24 * 60 * 60
    )


# =====================================================
# 10. CHECK USER ACCOUNT STATUS
# =====================================================

profile = st.session_state["profile"]

try:

    active_result = (
        supabase_admin.table("profiles")
        .select("is_active")
        .eq("auth_user_id", profile["auth_user_id"])
        .limit(1)
        .execute()
    )

    if (
        not active_result.data
        or not active_result.data[0].get("is_active", False)
    ):

        end_session()

        st.error(
            "Your account is inactive. Please contact the Director."
        )

        st.stop()

except Exception as e:

    st.error(f"Unable to verify account status: {e}")
    st.stop()


# =====================================================
# 11. USER INFORMATION
# =====================================================

user_role = (
    profile.get("role") or "Employee"
).strip().lower()

with st.sidebar:

    st.markdown("### 👤 Account")

    st.write(
        f"**Name:** {profile.get('full_name') or profile.get('username', 'User')}"
    )

    st.write(
        f"**Role:** {profile.get('role', 'User')}"
    )

    st.divider()

    if st.button("🚪 Logout", use_container_width=True):

        end_session()

        st.rerun()


# =====================================================
# 12. LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():

    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_labels():

    if LABEL_PATH.exists():

        df = pd.read_csv(LABEL_PATH)

        if "Label" not in df.columns:
            return None

        return df["Label"].astype(str).str.strip()

    return None


st.title("🛡️ DDoS Security Monitor")

st.caption(
    "Advanced Network Traffic Analysis | "
    "Random Forest | CIC-IDS2017"
)

if not MODEL_PATH.exists():

    st.error("Random Forest model not found.")

    st.stop()

if not DATA_PATH.exists():

    st.error("Test dataset not found.")

    st.stop()


# =====================================================
# 13. PREDICTION
# =====================================================

try:

    model = load_model()

    data = load_data()

    labels = load_labels()

    features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in features
        if feature not in data.columns
    ]

    if missing_features:

        st.error(
            f"Missing model features: {missing_features}"
        )

        st.stop()

    X = data[features]

    with st.spinner("Analyzing network traffic..."):

        predictions = model.predict(X)

        probabilities = model.predict_proba(X)

except Exception as e:

    st.error(f"Model execution error: {e}")

    st.stop()


# =====================================================
# 14. DDoS PROBABILITY
# =====================================================

classes = list(model.classes_)

ddos_index = next(
    (
        i for i, c in enumerate(classes)
        if "ddos" in str(c).lower()
    ),
    None
)

if ddos_index is None:

    st.error("DDoS class was not found in the model.")

    st.stop()


ddos_probability = probabilities[:, ddos_index]


results = pd.DataFrame({

    "Predicted Label": predictions,

    "DDoS Probability": ddos_probability

})


results["Traffic Status"] = np.where(

    results["Predicted Label"]
    .astype(str)
    .str.lower()
    .str.contains("ddos"),

    "DDoS Attack",

    "BENIGN"

)


# =====================================================
# 15. GENERAL STATISTICS
# =====================================================

total = len(results)

ddos = (
    results["Traffic Status"] == "DDoS Attack"
).sum()

benign = total - ddos

attack_rate = (
    ddos / total * 100 if total else 0
)


# =====================================================
# 16. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🛡️ Security Center")

st.sidebar.success("Random Forest model loaded")

st.sidebar.write("Dataset: CIC-IDS2017")

st.sidebar.write(f"Analyzed flows: {total:,}")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "SOC Dashboard",
        "Overview",
        "Attack Analysis",
        "Network Analysis",
        "Model Performance",
        "Export Reports"
    ]
)


# =====================================================
# 17. SOC DASHBOARD
# =====================================================

if page == "SOC Dashboard":

    st.header("🛡️ Security Operations Center")

    st.caption(
        "CIC-IDS2017 | Network Threat Monitoring"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Network Flows", f"{total:,}")

    col2.metric("Detected Threats", f"{ddos:,}")

    col3.metric("Normal Traffic", f"{benign:,}")

    col4.metric("Threat Rate", f"{attack_rate:.2f}%")

    st.divider()

    st.subheader("Threat Distribution")

    st.bar_chart(
        results["Traffic Status"].value_counts()
    )

    st.subheader("High-Risk Network Traffic")

    high_risk = results[
        results["DDoS Probability"] >= 0.90
    ].sort_values(
        "DDoS Probability",
        ascending=False
    )

    st.dataframe(
        high_risk.head(20),
        use_container_width=True
    )


# =====================================================
# 18. OVERVIEW
# =====================================================

elif page == "Overview":

    st.header("Security Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🌐 Total Flows", f"{total:,}")

    c2.metric("🚨 DDoS Attacks", f"{ddos:,}")

    c3.metric("🟢 BENIGN Traffic", f"{benign:,}")

    c4.metric("⚡ Attack Rate", f"{attack_rate:.2f}%")

    st.divider()

    st.subheader("Traffic Distribution")

    distribution = (
        results["Traffic Status"].value_counts()
    )

    st.bar_chart(distribution)

    st.subheader("⚡ DDoS Probability Distribution")

    probability_distribution = (
        results["DDoS Probability"]
        .round(1)
        .value_counts()
        .sort_index()
    )

    st.line_chart(probability_distribution)

    st.info(
        "This dashboard analyzes prepared CIC-IDS2017 test traffic."
    )


# =====================================================
# 19. ATTACK ANALYSIS
# =====================================================

elif page == "Attack Analysis":

    st.header("🚨 DDoS Attack Analysis")

    st.metric(
        "Detected DDoS Flows",
        f"{ddos:,}"
    )

    attacks = results[
        results["Traffic Status"] == "DDoS Attack"
    ].sort_values(
        "DDoS Probability",
        ascending=False
    )

    st.subheader("Highest DDoS Probability")

    st.dataframe(
        attacks.head(100),
        use_container_width=True
    )

    st.subheader("Attack Probability")

    st.bar_chart(
        attacks["DDoS Probability"].head(30)
    )


# =====================================================
# 20. NETWORK ANALYSIS
# =====================================================

elif page == "Network Analysis":

    st.header("🌐 Network Traffic Analysis")

    st.write("Selected network features:")

    st.write(", ".join(features))

    # Destination port analysis

    port_columns = [

        c for c in features

        if "destination port" in c.lower()
        or "dest port" in c.lower()

    ]

    if port_columns:

        port_col = port_columns[0]

        port_data = X.copy()

        port_data["Traffic Status"] = (
            results["Traffic Status"].values
        )

        st.subheader("1. Traffic by Destination Port")

        port_summary = (

            port_data.groupby(
                ["Traffic Status", port_col]
            )

            .size()

            .unstack(fill_value=0)

        )

        st.bar_chart(port_summary.head(20))

    else:

        st.info(
            "Destination Port is not among the selected model features."
        )

    # Flow duration analysis

    duration_columns = [

        c for c in features

        if c.lower() == "flow duration"

    ]

    if duration_columns:

        st.subheader("2. Flow Duration Analysis")

        duration_data = pd.DataFrame({

            "Flow Duration": X[duration_columns[0]],

            "Traffic Status": results["Traffic Status"].values

        })

        duration_summary = (
            duration_data.groupby("Traffic Status")
            ["Flow Duration"].mean()
        )

        st.bar_chart(duration_summary)

    # Packet analysis

    packet_columns = [

        c for c in features

        if c.lower() in [
            "total fwd packets",
            "total backward packets"
        ]

    ]

    if packet_columns:

        st.subheader("3. Packet Analysis")

        packet_data = X[packet_columns].copy()

        packet_data["Traffic Status"] = (
            results["Traffic Status"].values
        )

        packet_summary = (
            packet_data.groupby("Traffic Status").mean()
        )

        st.bar_chart(packet_summary)

    # Traffic rate analysis

    rate_columns = [

        c for c in features

        if c.lower() in [
            "flow bytes/s",
            "flow packets/s"
        ]

    ]

    if rate_columns:

        st.subheader("4. Traffic Rate Analysis")

        rate_data = X[rate_columns].copy()

        rate_data["Traffic Status"] = (
            results["Traffic Status"].values
        )

        rate_summary = (
            rate_data.groupby("Traffic Status").mean()
        )

        st.bar_chart(rate_summary)

    # Network preview

    st.subheader("📋 Network Data Preview")

    st.dataframe(
        X.head(50),
        use_container_width=True
    )


# =====================================================
# 21. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.header("🤖 Random Forest Model Performance")

    if (
        labels is not None
        and len(labels) == len(predictions)
    ):

        y_true = (
            pd.Series(labels).astype(str).str.strip()
        )

        y_pred = (
            pd.Series(predictions).astype(str).str.strip()
        )

        accuracy = accuracy_score(y_true, y_pred)

        precision = precision_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

        a, b, c, d = st.columns(4)

        a.metric("Accuracy", f"{accuracy * 100:.2f}%")

        b.metric("Precision", f"{precision * 100:.2f}%")

        c.metric("Recall", f"{recall * 100:.2f}%")

        d.metric("F1-Score", f"{f1 * 100:.2f}%")

        st.subheader("Confusion Matrix")

        class_names = [str(c) for c in classes]

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=class_names
        )

        st.dataframe(
            pd.DataFrame(
                cm,
                index=class_names,
                columns=class_names
            ),
            use_container_width=True
        )

    else:

        st.warning(
            "Test labels are unavailable or do not match the predictions."
        )

    if hasattr(model, "feature_importances_"):

        st.subheader("Most Important Features")

        importance = pd.DataFrame({

            "Feature": features,

            "Importance": model.feature_importances_

        }).sort_values(
            "Importance",
            ascending=False
        )

        st.bar_chart(
            importance.head(15).set_index("Feature")
        )

        st.dataframe(
            importance.head(15),
            use_container_width=True
        )


# =====================================================
# 22. EXPORT REPORTS
# =====================================================

elif page == "Export Reports":

    st.header("📥 Export Security Reports")

    st.write(
        "Download the complete prediction results."
    )

    csv = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        "⬇️ Download Predictions CSV",

        data=csv,

        file_name="ddos_security_predictions.csv",

        mime="text/csv"

    )

    st.subheader("Summary")

    summary = pd.DataFrame({

        "Metric": [
            "Total Flows",
            "DDoS Attacks",
            "BENIGN Traffic",
            "Attack Rate"
        ],

        "Value": [
            total,
            ddos,
            benign,
            f"{attack_rate:.2f}%"
        ]

    })

    st.dataframe(
        summary,
        use_container_width=True
    )


# =====================================================
# 23. FOOTER
# =====================================================

st.divider()

st.caption(
    "DDoS Security Monitor | University Project | CIC-IDS2017"
)

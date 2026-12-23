import plotly.express as px
import streamlit as st
from supabase import create_client
import streamlit_authenticator as stauth
import sqlite3
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

# PAGE SETTINGS
st.set_page_config(
    page_title="DDoS Security Monitor",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
    /* Main application background */
    .stApp {
        background-color: #F4EFEA;
        color: #1F3BC6;
    }

    /* Main headings */
    h1, h2, h3 {
        color: #1F3BC6 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1F3BC6;
    }

    [data-testid="stSidebar"] * {
        color: #F4EFEA;
    }

    /* Buttons */
    .stButton > button {
        background-color: #1F85C6;
        color: #F4EFEA;
        border: none;
        border-radius: 8px;
    }

    .stButton > button:hover {
        background-color: #C6601F;
        color: #F4EFEA;
        border: none;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        padding: 18px;
        border-radius: 12px;
        border-left: 5px solid #1F85C6;
    }

    /* Dividers */
    hr {
        border-color: #1F85C6;
    }
</style>
""", unsafe_allow_html=True)

supabase = create_client(
    st.secrets["supabase"]["url"],
    st.secrets["supabase"]["key"]
)
# SUPABASE ADMIN CLIENT
supabase_admin = create_client(
    st.secrets["supabase"]["url"],
    st.secrets["supabase"]["admin_key"]
)
st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"] {
background: linear-gradient(135deg, #090514, #160b2e, #0b0618) !important;
color: #e2e8f0 !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #160b2e, #090514) !important;
    border-right: 1px solid #9333ea;
}

h1, h2, h3 {
    color: #c084fc !important;
    text-shadow: 0 0 12px rgba(192, 132, 252, 0.6);
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1a1033, #261447);
    border: 1px solid #9333ea;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 0 15px rgba(147, 51, 234, 0.35);
}

div[data-testid="stMetric"] label {
    color: #c4b5fd !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #e9d5ff !important;
    font-weight: bold;
}

.stButton button {
    background: linear-gradient(90deg, #7e22ce, #a855f7);
    color: white;
    border-radius: 10px;
    border: 1px solid #c084fc;
    box-shadow: 0 0 12px rgba(168, 85, 247, 0.4);
}
[data-testid="stMetric"] {
    transition: all 0.3s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 0 25px rgba(168, 85, 247, 0.65);
}

[data-testid="stPlotlyChart"] {
    border: 1px solid #6b21a8;
    border-radius: 14px;
    padding: 10px;
    background-color: #160b2e;
}
</style>
""", unsafe_allow_html=True)
# USER LOGIN
if "profile" not in st.session_state:
    st.title("🛡️ DDoS Security Monitor")
    st.subheader("Login")

    with st.form("login_form"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        login_button = st.form_submit_button("Login")

    if login_button:
        try:
            result = supabase.auth.sign_in_with_password({
                "email": email,
                "password": password
            })

            profile_result = supabase.table("profiles").select(
                "*"
            ).eq("auth_user_id", str(result.user.id)).single().execute()

            profile = profile_result.data

            if profile and profile["is_active"]:
                st.session_state["profile"] = profile
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Your account is inactive.")

        except Exception as e:
            st.error(f"Login error: {e}")

    st.stop()
# LOGGED-IN USER INFO
profile = st.session_state["profile"]

# CHECK ACCOUNT STATUS ON EVERY APP RUN
active_result = supabase_admin.table("profiles").select(
    "is_active"
).eq(
    "auth_user_id", profile["auth_user_id"]
).execute()

if not active_result.data or not active_result.data[0]["is_active"]:
    supabase.auth.sign_out()
    st.session_state.pop("profile", None)
    st.error("Your account is inactive. Please contact the Director.")
    st.stop()

user_role = profile.get("role", "Employee").strip().lower()

with st.sidebar:
    st.markdown("### 👤 Account")
    st.write(f"**Name:** {profile.get('full_name') or profile.get('username', 'User')}")
    st.write(f"**Role:** {profile.get('role', 'User')}")

    if st.button("Logout", use_container_width=True):
        supabase.auth.sign_out()
        st.session_state.pop("profile", None)
        st.rerun()
# PROJECT FILES
PROJECT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT / "models" / "random_forest_cicids2017.joblib"
KNN_MODEL_PATH = PROJECT / "models" / "knn_cicids2017_small.joblib"

DATA_PATH = PROJECT / "results" / "X_test_reduced.csv"
LABEL_PATH = PROJECT / "results" / "y_test.csv"
# DARK CYBERSECURITY DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #e2e8f0;
}
section[data-testid="stSidebar"] {
    background-color: #111c30;
}
h1, h2, h3 {
    color: #38bdf8 !important;
}
div[data-testid="stMetric"] {
    background: #14243a;
    padding: 18px;
    border: 1px solid #23415e;
    border-radius: 12px;
}
div[data-testid="stMetricValue"] {
    color: #38bdf8;
}
.stButton button {
    background-color: #0284c7;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# LOAD DATA
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_knn_model():
    return joblib.load(KNN_MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_labels():
    if LABEL_PATH.exists():
        df = pd.read_csv(LABEL_PATH)
        return df["Label"].astype(str).str.strip()
    return None
st.title("🛡️ DDoS Security Monitor")
st.caption("Advanced Network Traffic Analysis | CIC-IDS2017")
if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Model or test dataset not found. Please check the project files.")
    st.stop()

model = load_model()

data = load_data()
labels = load_labels()

features = list(model.feature_names_in_)
X = data[features]

selected_model = st.sidebar.selectbox(
    "Choose Detection Model",
    ["Random Forest", "KNN"]
)

if selected_model == "Random Forest":
    active_model = model
else:
    knn_model = load_knn_model()
    knn_model.named_steps["knn"].n_jobs = 1
    active_model = knn_model
@st.cache_data
def run_detection(model_name):
    if model_name == "Random Forest":
        detection_model = load_model()
    else:
        detection_model = load_knn_model()
        detection_model.named_steps["knn"].n_jobs = 1

    if model_name == "KNN":
        prediction_batches = []
        probability_batches = []

        for start in range(0, len(X), 1000):
            batch = X.iloc[start:start + 1000]
            prediction_batches.append(detection_model.predict(batch))
            probability_batches.append(detection_model.predict_proba(batch))

        predictions = np.concatenate(prediction_batches)
        probabilities = np.vstack(probability_batches)
    else:
        predictions = detection_model.predict(X)
        probabilities = detection_model.predict_proba(X)

    return predictions, probabilities
    
with st.spinner(f"Analyzing network traffic using {selected_model}..."):
    predictions, probabilities = run_detection(selected_model)

classes = list(active_model.classes_)
ddos_index = next(
    (i for i, c in enumerate(classes)
     if "ddos" in str(c).lower()),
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
    results["Predicted Label"].astype(str).str.lower().str.contains("ddos"),
    "DDoS Attack",
    "BENIGN"
)

total = len(results)
ddos = (results["Traffic Status"] == "DDoS Attack").sum()
benign = total - ddos
attack_rate = ddos / total * 100 if total else 0

# SIDEBAR
st.sidebar.title("🛡️ Security Center")

# ROLE-BASED NAVIGATION
if user_role == "director":
    allowed_pages = [
        "SOC Dashboard",
        "Overview",
        "Attack Analysis",
        "Network Analysis",
        "Model Performance",
        "Export Reports",
        "User Management"
    ]

elif user_role == "admin":
    allowed_pages = [
        "SOC Dashboard",
        "Overview",
        "Attack Analysis",
        "Network Analysis",
        "Model Performance",
        "Export Reports"
    ]

elif user_role == "employee":
    allowed_pages = [
        "Overview",
        "Attack Analysis",
        "Network Analysis"
    ]

else:
    st.error("Your account does not have an authorized role.")
    st.stop()

page = st.sidebar.radio("Navigation", allowed_pages)

st.sidebar.divider()
st.sidebar.success(f"{selected_model} model selected")
st.sidebar.write("Dataset: CIC-IDS2017")
st.sidebar.write(f"Analyzed flows: {total:,}")

# SOC DASHBOARD
if page == "SOC Dashboard" and user_role in ["director", "admin"]:
    st.header("🛡️ Security Operations Center")
    st.write(results.columns.tolist())
    st.caption("CIC-IDS2017 | Network Threat Monitoring")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Network Flows", f"{total:,}")
    col2.metric("Detected Threats", f"{ddos:,}")
    col3.metric("Normal Traffic", f"{benign:,}")
    col4.metric("Threat Rate", f"{attack_rate:.2f}%")

    st.divider()

    st.subheader("Traffic Distribution")

    traffic_counts = (
        results["Traffic Status"]
        .value_counts()
        .rename_axis("Traffic Status")
        .reset_index(name="Count")
    )

    fig_donut = px.pie(
        traffic_counts,
        names="Traffic Status",
        values="Count",
        hole=0.55,
        title="Normal vs Malicious Traffic"
    )

    fig_donut.update_layout(
        template="plotly_dark",
        legend_title="Traffic Type"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(fig_donut, use_container_width=True)

    with col2:
        st.subheader("Attack Distribution")

        attack_counts = results[
            results["Traffic Status"] != "BENIGN"
        ]["Traffic Status"].value_counts().reset_index()

        attack_counts.columns = ["Attack Type", "Count"]

        fig_bar = px.bar(
            attack_counts,
            x="Attack Type",
            y="Count",
            color="Attack Type",
            title="Detected Attack Types"
        )

        fig_bar.update_layout(template="plotly_dark")

        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    st.subheader("High-Risk Network Traffic")

    high_risk = results[
        results["DDoS Probability"] >= 0.90
    ].sort_values("DDoS Probability", ascending=False)

    st.dataframe(high_risk.head(20), use_container_width=True)

# OVERVIEW
if page == "Overview":
    st.header("Security Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("🌐 Total Flows", f"{total:,}")

    with c2:
        st.metric("🚨 DDoS Attacks", f"{ddos:,}")

    with c3:
        st.metric("🟢 BENIGN Traffic", f"{benign:,}")

    with c4:
        st.metric("⚡ Attack Rate", f"{attack_rate:.2f}%")

    st.divider()
    st.subheader("Traffic Distribution")

    distribution = results["Traffic Status"].value_counts()

    st.bar_chart(
        distribution,
        color="#a855f7",
        use_container_width=True
    )

    st.subheader("⚡ DDoS Probability Distribution")

    probability_distribution = (
        results["DDoS Probability"]
        .round(1)
        .value_counts()
        .sort_index()
    )

    st.line_chart(
        probability_distribution,
        color="#a855f7",
        use_container_width=True
    )

    st.info("This dashboard analyzes prepared CIC-IDS2017 test traffic.")

# ATTACK ANALYSIS
elif page == "Attack Analysis":
    st.header("🚨 DDoS Attack Analysis")

    st.metric("Detected DDoS Flows", f"{ddos:,}")

    attacks = results[
        results["Traffic Status"] == "DDoS Attack"
    ].sort_values("DDoS Probability", ascending=False)

    st.subheader("Highest DDoS Probability")
    st.dataframe(attacks.head(100), use_container_width=True)

    st.subheader("Attack Probability")
    st.bar_chart(attacks["DDoS Probability"].head(30))


# NETWORK ANALYSIS
elif page == "Network Analysis":
    st.header("🌐 Network Traffic Analysis")

    st.write("Selected network features:")
    st.write(", ".join(features))

    # 1. Traffic by Destination Port
    port_columns = [
        c for c in features
        if "destination port" in c.lower()
        or "dest port" in c.lower()
    ]

    if port_columns:
        port_col = port_columns[0]
        port_data = X.copy()
        port_data["Traffic Status"] = results["Traffic Status"].values

        st.subheader("1. Traffic by Destination Port")

        port_summary = (
            port_data.groupby(["Traffic Status", port_col])
            .size()
            .unstack(fill_value=0)
        )

        st.bar_chart(port_summary.head(20))
    else:
        st.info("Destination Port is not among the selected model features.")

    # 2. Flow Duration Analysis
    duration_columns = [
        c for c in features if c.lower() == "flow duration"
    ]

    if duration_columns:
        st.subheader("2. Flow Duration Analysis")

        duration_data = pd.DataFrame({
            "Flow Duration": X[duration_columns[0]],
            "Traffic Status": results["Traffic Status"].values
        })

        st.line_chart(
            duration_data.groupby("Traffic Status")["Flow Duration"].mean()
        )

    # 3. Packet Analysis
    packet_columns = [
        c for c in features
        if c.lower() in ["total fwd packets", "total backward packets"]
    ]

    if packet_columns:
        st.subheader("3. Packet Analysis")

        packet_data = X[packet_columns].copy()
        packet_data["Traffic Status"] = results["Traffic Status"].values

        packet_summary = packet_data.groupby("Traffic Status").mean()
        st.bar_chart(packet_summary)

    # 4. Traffic Rate Analysis
    rate_columns = [
        c for c in features
        if c.lower() in ["flow bytes/s", "flow packets/s"]
    ]

    if rate_columns:
        st.subheader("4. Traffic Rate Analysis")

        rate_data = X[rate_columns].copy()
        rate_data["Traffic Status"] = results["Traffic Status"].values

        rate_summary = rate_data.groupby("Traffic Status").mean()
        st.bar_chart(rate_summary)

    # Network Data Preview
    st.subheader("📋 Network Data Preview")
    st.dataframe(X.head(50), use_container_width=True)



# MODEL PERFORMANCE
elif page == "Model Performance" and user_role in ["director", "admin"]:
    st.header(f"🤖 {selected_model} Model Performance")
    if labels is not None and len(labels) == len(predictions):
        y_true = pd.Series(labels).astype(str).str.strip()
        y_pred = pd.Series(predictions).astype(str).str.strip()

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{accuracy * 100:.2f}%")
        b.metric("Precision", f"{precision * 100:.2f}%")
        c.metric("Recall", f"{recall * 100:.2f}%")
        d.metric("F1-Score", f"{f1 * 100:.2f}%")

        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        st.dataframe(
            pd.DataFrame(cm, index=classes, columns=classes),
            use_container_width=True
        )
    else:
        st.warning("Test labels are unavailable or do not match the predictions.")
    if hasattr(active_model, "feature_importances_"):
        st.subheader("Most Important Features")
        importance = pd.DataFrame({
            "Feature": features,
            "Importance": active_model.feature_importances_
        }).sort_values("Importance", ascending=False)

        st.bar_chart(importance.head(15).set_index("Feature"))
        st.dataframe(importance.head(15), use_container_width=True)

# EXPORT REPORTS
elif page == "Export Reports" and user_role in ["director", "admin"]:
    st.header("📥 Export Security Reports")
    st.write("Download the complete prediction results.")

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Predictions CSV",
        data=csv,
        file_name="ddos_security_predictions.csv",
        mime="text/csv"
    )

    st.subheader("Summary")
    summary = pd.DataFrame({
        "Metric": ["Total Flows", "DDoS Attacks", "BENIGN Traffic", "Attack Rate"],
        "Value": [total, ddos, benign, f"{attack_rate:.2f}%"]
    })
    st.dataframe(summary, use_container_width=True)
    # USER MANAGEMENT - DIRECTOR ONLY
elif page == "User Management" and user_role == "director":

    st.header("👥 User Management")
    st.write("Manage registered user accounts.")

    users_result = supabase_admin.table("profiles").select(
        "auth_user_id, username, full_name, email, role, is_active"
    ).execute()

    users = users_result.data

    if users:
        st.dataframe(
            users,
            use_container_width=True
        )

        selected_user = st.selectbox(
            "Select a user",
            users,
            format_func=lambda u: f"{u['full_name']} ({u['email']})"
        )
        st.subheader("Account Status")

        new_status = st.selectbox(
            "Choose account status",
            ["Active", "Inactive"],
            index=0 if selected_user["is_active"] else 1
        )
        if st.button("Update Account Status"):
            if selected_user["auth_user_id"] == profile["auth_user_id"]:
                st.error("You cannot change your own account status.")
            else:
                try:
                    supabase_admin.table("profiles").update(
                        {"is_active": new_status == "Active"}
                    ).eq(
                        "auth_user_id",
                        selected_user["auth_user_id"]
                    ).execute()

                    st.success("Account status updated successfully!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Status update failed: {e}")
                    
        st.subheader("User Role")
        new_role = st.selectbox(
            "Choose user role",
            ["Admin", "Employee"],
            index=0 if selected_user["role"] == "Admin" else 1
        )

        if st.button("Update Role"):
            if selected_user["auth_user_id"] == profile["auth_user_id"]:
                st.error("You cannot change your own role.")
            else:
                try:
                    supabase_admin.table("profiles").update(
                        {"role": new_role}
                    ).eq(
                        "auth_user_id",
                        selected_user["auth_user_id"]
                    ).execute()

                    st.success("User role updated successfully!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Role update failed: {e}")          
        new_email = st.text_input(
            "New login email",
            value=selected_user["email"]
        )

        if st.button("Update Login Email"):
            try:
                supabase_admin.auth.admin.update_user_by_id(
                    selected_user["auth_user_id"],
                    {"email": new_email}
                )

                st.success("Email update submitted successfully.")
                st.info("The user may need to confirm the new email.")
            except Exception as e:
                st.error(f"Email update failed: {e}")
   
    else:
        st.info("No users found.")

    st.divider()
    st.subheader("Create New User")
    new_full_name = st.text_input("Full Name", key="new_full_name")
    new_username = st.text_input("Username", key="new_username")
    new_user_email = st.text_input("Email Address", key="new_user_email")
    new_user_password = st.text_input(
        "Password",
        type="password",
        key="new_user_password"
    )

    new_user_role = st.selectbox(
        "Assign Role",
        ["Admin", "Employee"],
        key="new_user_role"
    )
    if st.button("Create User Account"):
        if not new_full_name or not new_username or not new_user_email or not new_user_password:
            st.error("Please fill in all fields.")
        else:
            try:
                st.info("Creating user account...")
                new_auth_user = supabase_admin.auth.admin.create_user({
                    "email": new_user_email,
                    "password": new_user_password,
                    "email_confirm": True
                })

                new_auth_user_id = new_auth_user.user.id

                supabase_admin.table("profiles").insert({
                    "auth_user_id": new_auth_user_id,
                    "username": new_username,
                    "full_name": new_full_name,
                    "email": new_user_email,
                    "role": new_user_role,
                    "is_active": True
                }).execute()

                st.success("User account created successfully!")
                st.rerun()

            except Exception as e:
                st.error(f"Account creation failed: {e}")
                
st.divider()
st.caption("DDoS Security Monitor | University Project | CIC-IDS2017")

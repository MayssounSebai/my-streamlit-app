import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from streamlit_cookies_controller import CookieController
from supabase import create_client

st.set_page_config(page_title="DDoS Security Monitor", page_icon="🛡️", layout="wide")

# Colors live in .streamlit/config.toml; this only adds the metric cards.
st.markdown("""
<style>
[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 12px 14px;
    border-radius: 12px;
    border-left: 5px solid #1F85C6;
    box-shadow: 0 2px 10px rgba(31, 59, 198, 0.08);
}
[data-testid="stMetricValue"] { font-size: 1.6rem; }
</style>
""", unsafe_allow_html=True)

PROJECT = Path(__file__).resolve().parent
MODEL_PATHS = {
    "Random Forest": PROJECT / "models" / "random_forest_cicids2017.joblib",
    "KNN": PROJECT / "models" / "knn_cicids2017_small.joblib",
}
DATA_PATH = PROJECT / "results" / "X_test_reduced.csv"
LABEL_PATH = PROJECT / "results" / "y_test.csv"
STATUS_COLORS = {"BENIGN": "#1F85C6", "DDoS Attack": "#C6601F"}
COOKIE = "ddos_refresh_token"  # keeps the login across a browser refresh


# ---------- Accounts ----------
def supabase_client(key="key"):
    return create_client(st.secrets["supabase"]["url"], st.secrets["supabase"][key])


def start_session(client, result):
    """Log in from a Supabase auth result. False if the account is inactive."""
    profile = client.table("profiles").select("*").eq(
        "auth_user_id", str(result.user.id)
    ).single().execute().data
    if not profile or not profile["is_active"]:
        return False
    token = result.session.refresh_token
    st.session_state.update(profile=profile, token=token, new_token=token)
    st.session_state.pop("logged_out", None)
    return True


def restore_session():
    """After a refresh, log back in with the token saved in the cookie."""
    token = st.context.cookies.get(COOKIE)
    if "profile" in st.session_state or st.session_state.get("logged_out") or not token:
        return
    try:
        client = supabase_client()
        start_session(client, client.auth.refresh_session(token))
    except Exception:
        pass  # expired or invalid token: show the login form


def login_page():
    st.title("🛡️ DDoS Security Monitor")
    if "notice" in st.session_state:
        st.error(st.session_state.pop("notice"))
    _, middle, _ = st.columns([1, 2, 1])
    with middle, st.form("login_form"):
        st.subheader("Login")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login", type="primary", width="stretch")

    if submitted:
        try:
            client = supabase_client()
            result = client.auth.sign_in_with_password({"email": email, "password": password})
            if start_session(client, result):
                st.rerun()
            middle.error("Your account is inactive.")
        except Exception as e:
            middle.error(f"Login error: {e}")


def logout():
    token = st.session_state.get("token")
    st.session_state.clear()
    st.session_state["logged_out"] = True  # do not restore from the old cookie
    if token:
        try:  # revoke this browser's token on the server too
            client = supabase_client()
            client.auth.refresh_session(token)
            client.auth.sign_out({"scope": "local"})
        except Exception:
            pass


# ---------- Models and predictions ----------
@st.cache_resource
def load_model(name):
    model = joblib.load(MODEL_PATHS[name])
    if name == "KNN":
        # Same neighbours, stored as float32: about 7x faster than the saved float64 search.
        knn = model.named_steps["knn"]
        model.steps[-1] = ("knn", KNeighborsClassifier(
            n_neighbors=knn.n_neighbors, weights=knn.weights, p=knn.p, algorithm="brute",
        ).fit(knn._fit_X.astype(np.float32), knn.classes_[knn._y]))
    return model


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_labels():
    if not LABEL_PATH.exists():
        return None
    return pd.read_csv(LABEL_PATH)["Label"].astype(str).str.strip()


def predict_in_batches(model, X, size=1000):
    """One predict_proba pass, in batches so KNN does not run out of memory."""
    X = X.astype(np.float32)
    proba = np.vstack([model.predict_proba(X.iloc[i:i + size]) for i in range(0, len(X), size)])
    return model.classes_[proba.argmax(axis=1)], proba


@st.cache_data(show_spinner="Analyzing network traffic...")
def run_detection(name):
    model = load_model(name)
    predictions, proba = predict_in_batches(model, load_data()[list(model.feature_names_in_)])
    ddos_column = list(model.classes_).index("DDoS")
    results = pd.DataFrame({
        "Predicted Label": predictions,
        "DDoS Probability": proba[:, ddos_column],
    })
    results["Traffic Status"] = np.where(predictions == "DDoS", "DDoS Attack", "BENIGN")
    return results


def current_results():
    """Results of the model chosen in the sidebar, plus the headline counts."""
    results = run_detection(st.session_state["model_name"])
    total = len(results)
    ddos = int((results["Traffic Status"] == "DDoS Attack").sum())
    return results, total, ddos, total - ddos, (ddos / total * 100 if total else 0)


def metric_row(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def headline_metrics(total, ddos, benign, rate):
    metric_row([("Total Flows", f"{total:,}"), ("DDoS Attacks", f"{ddos:,}"),
                ("BENIGN Traffic", f"{benign:,}"), ("Attack Rate", f"{rate:.2f}%")])


def scores(y_true, y_pred):
    weighted = {"average": "weighted", "zero_division": 0}
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, **weighted),
        "Recall": recall_score(y_true, y_pred, **weighted),
        "F1-Score": f1_score(y_true, y_pred, **weighted),
    }


def show_evaluation(y_true, y_pred, classes):
    metric_row([(name, f"{value * 100:.2f}%") for name, value in scores(y_true, y_pred).items()])
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    names = [str(c) for c in classes]
    figure = px.imshow(matrix, x=names, y=names, text_auto=True, aspect="auto",
                       color_continuous_scale=["#FFFFFF", "#1F3BC6"],
                       labels={"x": "Predicted", "y": "Actual", "color": "Flows"},
                       title="Confusion Matrix")
    st.plotly_chart(figure, width="stretch")


def show_importance(model, features):
    if not hasattr(model, "feature_importances_"):
        return
    st.subheader("Most Important Features")
    top = pd.DataFrame({"Feature": features, "Importance": model.feature_importances_})
    top = top.nlargest(15, "Importance")
    figure = px.bar(top, x="Importance", y="Feature", orientation="h")
    figure.update_yaxes(autorange="reversed")
    st.plotly_chart(figure, width="stretch")


def status_donut(results):
    counts = results["Traffic Status"].value_counts().rename_axis("Traffic Status").reset_index(name="Count")
    return px.pie(counts, names="Traffic Status", values="Count", hole=0.55, color="Traffic Status",
                  color_discrete_map=STATUS_COLORS, title="Normal vs Malicious Traffic")


# ---------- Pages ----------
def overview_page():
    st.header("Security Overview")
    results, total, ddos, benign, rate = current_results()
    headline_metrics(total, ddos, benign, rate)

    left, right = st.columns(2)
    left.plotly_chart(status_donut(results), width="stretch")
    histogram = px.histogram(results, x="DDoS Probability", nbins=20, log_y=True,
                             title="DDoS Probability (log scale)")
    right.plotly_chart(histogram, width="stretch")
    st.info("This dashboard analyzes prepared CIC-IDS2017 test traffic.")


def soc_page():
    st.header("Security Operations Center")
    results, total, ddos, benign, rate = current_results()
    headline_metrics(total, ddos, benign, rate)

    st.plotly_chart(status_donut(results), width="stretch")
    st.subheader("High-Risk Network Traffic")
    high_risk = results[results["DDoS Probability"] >= 0.90].sort_values("DDoS Probability", ascending=False)
    st.caption(f"{len(high_risk):,} flows with DDoS probability of 90% or more (first 100 shown).")
    st.dataframe(high_risk.head(100), width="stretch")


def attack_page():
    st.header("DDoS Attack Analysis")
    results, _, ddos, _, _ = current_results()
    st.metric("Detected DDoS Flows", f"{ddos:,}")
    attacks = results[results["Traffic Status"] == "DDoS Attack"]
    st.subheader("Highest DDoS Probability")
    st.dataframe(attacks.sort_values("DDoS Probability", ascending=False).head(100), width="stretch")


def network_page():
    st.header("Network Traffic Analysis")
    results = current_results()[0]
    data = load_data()
    status = results["Traffic Status"].values

    if "Destination Port" in data:
        ports = data["Destination Port"]
        top = ports[ports.isin(ports.value_counts().head(10).index)]
        counts = pd.DataFrame({"Destination Port": top.astype(str), "Traffic Status": status[top.index]})
        counts = counts.value_counts().reset_index(name="Flows")
        figure = px.bar(counts, x="Destination Port", y="Flows", color="Traffic Status",
                        color_discrete_map=STATUS_COLORS, title="Top 10 Destination Ports")
        figure.update_xaxes(type="category", categoryorder="total descending")
        st.plotly_chart(figure, width="stretch")

    # One small chart per measure: their units and scales are too different to share an axis.
    measures = [c for c in ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                            "Flow Bytes/s", "Flow Packets/s"] if c in data]
    means = data[measures].replace([np.inf, -np.inf], np.nan).groupby(status).mean()
    st.subheader("Average per Flow")
    columns = st.columns(2)
    for i, measure in enumerate(measures):
        figure = px.bar(x=means.index, y=means[measure], color=means.index,
                        color_discrete_map=STATUS_COLORS, title=measure,
                        labels={"x": "", "y": "", "color": "Traffic Status"})
        columns[i % 2].plotly_chart(figure, width="stretch")

    st.subheader("Network Data Preview")
    st.dataframe(data.head(50), width="stretch")


def performance_page():
    name = st.session_state["model_name"]
    st.header("Model Performance")
    labels = load_labels()
    if labels is None or len(labels) != len(load_data()):
        st.warning("Test labels are unavailable or do not match the test data.")
        return

    st.subheader(f"{name} on the saved test set")
    model = load_model(name)
    show_evaluation(labels, run_detection(name)["Predicted Label"], list(model.classes_))
    show_importance(model, list(model.feature_names_in_))

    st.subheader("Random Forest vs KNN")
    if st.toggle("Compare both models (KNN can take a minute the first time)"):
        table = pd.DataFrame({
            model_name: scores(labels, run_detection(model_name)["Predicted Label"])
            for model_name in MODEL_PATHS
        })
        st.dataframe((table * 100).round(3), width="stretch")
        long = (table * 100).rename_axis("Metric").reset_index().melt("Metric", var_name="Model", value_name="Score")
        figure = px.bar(long, x="Metric", y="Score", color="Model", barmode="group")
        figure.update_yaxes(range=[max(0, long["Score"].min() - 1), 100])
        st.plotly_chart(figure, width="stretch")


def read_upload(file):
    """Read a CSV, or every CSV inside a ZIP, into one DataFrame."""
    if not file.name.lower().endswith(".zip"):
        return pd.read_csv(file)
    with zipfile.ZipFile(file) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError("The ZIP file has no CSV inside.")
        return pd.concat([pd.read_csv(archive.open(n)) for n in names], ignore_index=True)


def prepare(data, max_rows):
    """Clean a labelled traffic table and split it into features and labels."""
    data.columns = data.columns.str.strip()
    if "Label" not in data:
        raise ValueError("The data needs a 'Label' column.")
    labels = data.pop("Label").astype(str).str.strip()
    X = data.select_dtypes("number").replace([np.inf, -np.inf], np.nan).dropna()
    y = labels.loc[X.index]
    y = y[y.map(y.value_counts()) >= 5]  # too few examples to split
    if y.nunique() < 2:
        raise ValueError("Training needs at least two labels with 5 or more rows each.")
    if len(y) > max_rows:
        y, _ = train_test_split(y, train_size=max_rows, stratify=y, random_state=42)
    return X.loc[y.index].astype(np.float32), y


def train_page():
    st.header("Upload & Train")
    st.write("Upload labelled network traffic (CSV, or a ZIP of CSV files) with a `Label` column. "
             "Random Forest and KNN are trained on it and compared. The saved models are not changed.")

    file = st.file_uploader("Dataset", type=["csv", "zip"])
    left, middle, right = st.columns(3)
    max_rows = left.number_input("Maximum rows to use", 1000, 500000, 50000, step=1000)
    test_share = middle.slider("Test share (%)", 10, 40, 20)
    neighbors = right.slider("KNN neighbours", 1, 15, 5)

    if file and st.button("Train both models", type="primary"):
        try:
            with st.status("Training...", expanded=True) as status:
                st.write("Reading and cleaning the data")
                X, y = prepare(read_upload(file), max_rows)
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_share / 100, stratify=y, random_state=42)
                models = {
                    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
                    "KNN": Pipeline([("scaler", StandardScaler()),
                                     ("knn", KNeighborsClassifier(n_neighbors=neighbors))]),
                }
                runs = {}
                for name, model in models.items():
                    st.write(f"Training {name}")
                    model.fit(X_train, y_train)
                    runs[name] = predict_in_batches(model, X_test)[0]
                status.update(label="Training finished", state="complete", expanded=False)
            forest = models["Random Forest"]
            st.session_state["training"] = {
                "file": file.name, "rows": len(y), "features": list(X.columns), "forest": forest,
                "y_test": y_test, "runs": runs, "classes": list(forest.classes_),
            }
        except Exception as e:
            st.error(f"Training failed: {e}")

    training = st.session_state.get("training")
    if not training:
        return
    st.divider()
    st.subheader(f"Results for {training['file']}")
    st.caption(f"{training['rows']:,} rows, {len(training['features'])} features, "
               f"{len(training['y_test']):,} rows held out for testing.")
    for tab, (name, predictions) in zip(st.tabs(list(training["runs"])), training["runs"].items()):
        with tab:
            show_evaluation(training["y_test"], predictions, training["classes"])
            if name == "Random Forest":
                show_importance(training["forest"], training["features"])


def export_page():
    st.header("Export Security Reports")
    results, total, ddos, benign, rate = current_results()
    st.download_button("⬇️ Download Predictions CSV", data=results.to_csv(index=False).encode("utf-8"),
                       file_name="ddos_security_predictions.csv", mime="text/csv", type="primary")
    st.subheader("Summary")
    st.dataframe(pd.DataFrame({
        "Metric": ["Model", "Total Flows", "DDoS Attacks", "BENIGN Traffic", "Attack Rate"],
        "Value": [st.session_state["model_name"], f"{total:,}", f"{ddos:,}", f"{benign:,}", f"{rate:.2f}%"],
    }), width="stretch", hide_index=True)


def users_page():
    st.header("User Management")
    admin = supabase_client("admin_key")
    profile = st.session_state["profile"]
    users = admin.table("profiles").select(
        "auth_user_id, username, full_name, email, role, is_active"
    ).execute().data

    def update_user(user, changes):
        if user["auth_user_id"] == profile["auth_user_id"]:
            st.error("You cannot change your own role or status.")
            return
        try:
            admin.table("profiles").update(changes).eq("auth_user_id", user["auth_user_id"]).execute()
            st.rerun()
        except Exception as e:
            st.error(f"Update failed: {e}")

    if users:
        st.dataframe(users, width="stretch")
        user = st.selectbox("Select a user", users, format_func=lambda u: f"{u['full_name']} ({u['email']})")

        status = st.selectbox("Account status", ["Active", "Inactive"], index=0 if user["is_active"] else 1)
        if st.button("Update Account Status"):
            update_user(user, {"is_active": status == "Active"})

        role = st.selectbox("User role", ["Admin", "Employee"], index=0 if user["role"] == "Admin" else 1)
        if st.button("Update Role"):
            update_user(user, {"role": role})

        new_email = st.text_input("New login email", value=user["email"])
        if st.button("Update Login Email"):
            try:
                admin.auth.admin.update_user_by_id(user["auth_user_id"], {"email": new_email})
                st.success("Email update submitted. The user may need to confirm the new email.")
            except Exception as e:
                st.error(f"Email update failed: {e}")
    else:
        st.info("No users found.")

    st.divider()
    st.subheader("Create New User")
    with st.form("create_user"):
        full_name = st.text_input("Full Name")
        username = st.text_input("Username")
        email = st.text_input("Email Address")
        password = st.text_input("Password", type="password")
        role = st.selectbox("Assign Role", ["Admin", "Employee"])
        create = st.form_submit_button("Create User Account")

    if create:
        if not (full_name and username and email and password):
            st.error("Please fill in all fields.")
            return
        try:
            new_id = admin.auth.admin.create_user(
                {"email": email, "password": password, "email_confirm": True}
            ).user.id
            admin.table("profiles").insert({
                "auth_user_id": new_id, "username": username, "full_name": full_name,
                "email": email, "role": role, "is_active": True,
            }).execute()
            st.success("User account created successfully!")
        except Exception as e:
            st.error(f"Account creation failed: {e}")


# ---------- Routing ----------
# Every page has its own URL. A role only gets the pages listed for it.
PAGES = [
    ("Dashboard", overview_page, "overview", ":material/dashboard:", "Overview", {"director", "admin", "employee"}),
    ("Dashboard", soc_page, "soc", ":material/shield:", "SOC Dashboard", {"director", "admin"}),
    ("Analysis", attack_page, "attacks", ":material/warning:", "Attack Analysis", {"director", "admin", "employee"}),
    ("Analysis", network_page, "network", ":material/lan:", "Network Analysis", {"director", "admin", "employee"}),
    ("Machine Learning", train_page, "train", ":material/upload_file:", "Upload & Train", {"director", "admin"}),
    ("Machine Learning", performance_page, "performance", ":material/model_training:", "Model Performance", {"director", "admin"}),
    ("Reports & Admin", export_page, "reports", ":material/download:", "Export Reports", {"director", "admin"}),
    ("Reports & Admin", users_page, "users", ":material/group:", "User Management", {"director"}),
]


def main():
    cookies = CookieController()
    restore_session()
    if "profile" not in st.session_state:
        if st.session_state.get("logged_out"):
            cookies.set(COOKIE, "", max_age=0)
        # Every page address shows the login form, so the requested page opens after login.
        st.navigation([st.Page(login_page, title="Login", url_path=path, default=function is overview_page)
                       for _, function, path, *_ in PAGES], position="hidden").run()
        return

    # Supabase replaces the token after each use, so save the newest one.
    if "new_token" in st.session_state:
        cookies.set(COOKIE, st.session_state.pop("new_token"), max_age=7 * 24 * 3600)

    # Re-read status and role on every run so changes apply immediately.
    profile = st.session_state["profile"]
    current = supabase_client("admin_key").table("profiles").select("is_active, role").eq(
        "auth_user_id", profile["auth_user_id"]).execute().data
    if not current or not current[0]["is_active"]:
        logout()
        st.session_state["notice"] = "Your account is inactive. Please contact the Director."
        st.rerun()
    role = (current[0].get("role") or "Employee").strip().lower()

    sections = {}
    for section, function, path, icon, title, roles in PAGES:
        if role in roles:
            sections.setdefault(section, []).append(st.Page(
                function, title=title, icon=icon, url_path=path, default=function is overview_page))
    if not sections:
        st.error("Your account does not have an authorized role.")
        st.button("Logout", on_click=logout)
        st.stop()
    page = st.navigation(sections)

    with st.sidebar:
        # Re-assigning keeps the choice when a page that hides the selector is open.
        st.session_state["model_name"] = st.session_state.get("model_name", "Random Forest")
        st.selectbox("Detection model", list(MODEL_PATHS), key="model_name")
        st.divider()
        st.write(f"**{profile.get('full_name') or profile.get('username', 'User')}**")
        st.caption(role.title())
        st.button("Logout", on_click=logout, width="stretch")

    missing = [p.name for p in [*MODEL_PATHS.values(), DATA_PATH] if not p.exists()]
    if missing:
        st.error(f"Missing project files: {', '.join(missing)}")
        st.stop()

    page.run()
    st.divider()
    st.caption("DDoS Security Monitor | University Project | CIC-IDS2017")


main()

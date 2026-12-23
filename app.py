import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

from theme import apply_theme, ORANGE

st.set_page_config(
    page_title="DDoS Detection System",
    page_icon="🛡️",
    layout="wide"
)
apply_theme()

st.title("🛡️ DDoS Detection System")
st.subheader("Random Forest - CIC-IDS2017")

project_path = Path(__file__).resolve().parent

model_path = project_path / "models" / "random_forest_cicids2017.joblib"
data_path = project_path / "results" / "X_test_reduced.csv"

@st.cache_resource
def load_model():
    return joblib.load(model_path)

@st.cache_data
def load_data():
    return pd.read_csv(data_path)

model = load_model()
data = load_data()

st.success("Random Forest model loaded successfully!")

st.write("### Network Traffic Analysis")

if st.button("Run DDoS Detection", type="primary"):

    features = list(model.feature_names_in_)
    X = data[features]

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    ddos_index = list(model.classes_).index("DDoS")

    results = pd.DataFrame({
        "Predicted Label": predictions,
        "DDoS Probability": probabilities[:, ddos_index]
    })

    total = len(results)
    ddos = (results["Predicted Label"] == "DDoS").sum()
    benign = (results["Predicted Label"] == "BENIGN").sum()

    st.success("Analysis completed!")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Flows", f"{total:,}")
    col2.metric("DDoS Detected", f"{ddos:,}")
    col3.metric("BENIGN Traffic", f"{benign:,}")

    st.write("### Traffic Distribution")

    st.bar_chart(
        results["Predicted Label"].value_counts(),
        color=ORANGE
    )

    st.write("### Detection Results")

    st.dataframe(results.head(100), use_container_width=True)

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Predictions",
        data=csv,
        file_name="ddos_predictions.csv",
        mime="text/csv"
    )

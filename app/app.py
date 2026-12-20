
from pathlib import Path
import json

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

st.set_page_config(
    page_title="WearSense AI",
    page_icon="⌚",
    layout="wide"
)


def load_json(filename):
    path = RESULTS_DIR / filename

    if path.exists():
        with open(path) as f:
            return json.load(f)

    return {}


rf = load_json("random_forest_metrics.json")
cnn = load_json("cnn_metrics.json")

st.title("⌚ WearSense AI")
st.caption(
    "Explainable Human Activity Recognition "
    "Using Wearable Sensor Data"
)

st.divider()

# Sidebar
st.sidebar.title("WearSense AI")
page = st.sidebar.radio(
    "Navigation",
    [
        "Research Overview",
        "Model Comparison",
        "Dataset Explorer",
        "Model Results"
    ]
)

if page == "Research Overview":

    st.header("Research Overview")

    st.write(
        "WearSense AI explores human activity recognition "
        "using smartphone inertial sensor data and machine learning."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Samples", "7,352")
    col2.metric("Testing Samples", "2,947")
    col3.metric("Sensor Channels", "9")

    st.subheader("Research Models")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Random Forest")
        st.metric(
            "Test Accuracy",
            f"{rf.get('accuracy', 0) * 100:.2f}%"
        )
        st.write("561 engineered sensor features")

    with col2:
        st.markdown("### 1D CNN")
        st.metric(
            "Test Accuracy",
            f"{cnn.get('accuracy', 0) * 100:.2f}%"
        )
        st.write("9 raw sensor channels × 128 time steps")

    st.subheader("Research Scope")

    st.write(
        "- Smartphone inertial sensor analysis\n"
        "- Six human activity classes\n"
        "- Subject-independent validation\n"
        "- Machine learning and deep learning comparison"
    )


elif page == "Model Comparison":

    st.header("Model Performance Comparison")

    comparison = pd.DataFrame([
        {
            "Model": "Random Forest",
            "Accuracy": rf.get("accuracy", 0),
            "Precision": rf.get("precision_weighted", 0),
            "Recall": rf.get("recall_weighted", 0),
            "F1-score": rf.get("f1_weighted", 0)
        },
        {
            "Model": "1D CNN",
            "Accuracy": cnn.get("accuracy", 0),
            "Precision": cnn.get("precision_weighted", 0),
            "Recall": cnn.get("recall_weighted", 0),
            "F1-score": cnn.get("f1_weighted", 0)
        }
    ])

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Accuracy Comparison")

    chart_data = comparison.set_index("Model")[["Accuracy"]]
    st.bar_chart(chart_data)


elif page == "Dataset Explorer":

    st.header("Dataset Explorer")

    st.write(
        "UCI Human Activity Recognition Using Smartphones Dataset"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Activities", "6")
    col2.metric("Training Subjects", "21")
    col3.metric("Testing Subjects", "9")

    activities = pd.DataFrame({
        "Activity": [
            "WALKING",
            "WALKING_UPSTAIRS",
            "WALKING_DOWNSTAIRS",
            "SITTING",
            "STANDING",
            "LAYING"
        ]
    })

    st.subheader("Recognized Activities")
    st.dataframe(
        activities,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Each raw sensor sample contains 9 channels "
        "with 128 time steps."
    )


elif page == "Model Results":

    st.header("Model Results")

    selected_model = st.selectbox(
        "Select Model",
        ["Random Forest", "1D CNN"]
    )

    if selected_model == "Random Forest":
        image_path = RESULTS_DIR / "random_forest_confusion_matrix.png"
        metrics = rf
    else:
        image_path = RESULTS_DIR / "cnn_confusion_matrix.png"
        metrics = cnn

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy",
        f"{metrics.get('accuracy', 0) * 100:.2f}%"
    )

    col2.metric(
        "Weighted F1-score",
        f"{metrics.get('f1_weighted', 0) * 100:.2f}%"
    )

    st.subheader("Confusion Matrix")

    if image_path.exists():
        st.image(
            str(image_path),
            use_container_width=True
        )
    else:
        st.warning("Confusion matrix image not found.")

    if selected_model == "1D CNN":

        history_path = RESULTS_DIR / "cnn_training_curves.png"

        if history_path.exists():
            st.subheader("CNN Training Curves")
            st.image(
                str(history_path),
                use_container_width=True
            )

st.divider()

st.caption(
    "WearSense AI | Research Prototype | "
    "UCI HAR Dataset"
)

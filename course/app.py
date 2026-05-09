import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from data_utils import load_clean_cardio_data
from visualizations import (
    plot_age_line,
    plot_blood_pressure_multiline,
    plot_cardio_pie,
    plot_cholesterol_bar,
    plot_model_confusion_matrix,
    plot_outlier_histograms,
)


TOP_FEATURES = ["age_years", "ap_hi", "ap_lo", "cholesterol", "weight"]
FEATURE_LABELS = {
    "age_years": "Age",
    "ap_hi": "Systolic BP",
    "ap_lo": "Diastolic BP",
    "cholesterol": "Cholesterol",
    "weight": "Weight",
}


st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="heart",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }

        .stApp {
            background: #0d1117;
        }

        [data-testid="stSidebar"] {
            background: #f3f6fa;
            border-right: 1px solid #d9e1ea;
        }

        [data-testid="stSidebar"],
        [data-testid="stSidebar"] * {
            color: #172033;
        }

        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] .stMarkdown {
            color: #172033 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] * {
            color: #f8fafc !important;
        }

        [data-testid="stSidebar"] [data-testid="stDataFrame"] * {
            color: #172033 !important;
        }

        .app-header {
            padding: 1.35rem 1.5rem;
            border: 1px solid #2b3340;
            border-radius: 8px;
            background: linear-gradient(135deg, #181f2a 0%, #121923 58%, #221719 100%);
            margin-bottom: 1rem;
        }

        .app-header h1 {
            margin: 0 0 0.35rem 0;
            color: #f8fafc;
            font-size: 2rem;
            line-height: 1.15;
            letter-spacing: 0;
        }

        .app-header p {
            margin: 0;
            color: #c7d0dd;
            font-size: 1rem;
        }

        .metric-card {
            height: 100%;
            padding: 1rem 1.1rem;
            border: 1px solid #2b3340;
            border-radius: 8px;
            background: #151b24;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.18);
        }

        .metric-card .label {
            margin: 0 0 0.3rem 0;
            color: #9aa7b7;
            font-size: 0.83rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        .metric-card .value {
            margin: 0;
            color: #f8fafc;
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }

        .metric-card .value.warning {
            color: #ff6b6b;
        }

        .metric-card .value.ok {
            color: #3ddc97;
        }

        .section-note {
            color: #b8c2cf;
            font-size: 0.95rem;
            margin-top: -0.2rem;
        }

        .stProgress > div > div > div > div {
            background-color: #ff5252;
        }

        button[data-baseweb="tab"] {
            font-size: 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_assets():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


@st.cache_data
def load_data():
    return load_clean_cardio_data()


model, scaler = load_model_assets()
df = load_data()


def user_input():
    st.sidebar.title("Patient Profile")
    st.sidebar.caption("Adjust the values below to generate a prediction.")

    age_years = st.sidebar.slider(
        "Age (years)",
        int(df["age_years"].min()),
        int(df["age_years"].max()),
        int(df["age_years"].mean()),
    )
    ap_hi = st.sidebar.slider(
        "Systolic Blood Pressure",
        int(df["ap_hi"].min()),
        int(df["ap_hi"].max()),
        int(df["ap_hi"].mean()),
    )
    ap_lo = st.sidebar.slider(
        "Diastolic Blood Pressure",
        int(df["ap_lo"].min()),
        int(df["ap_lo"].max()),
        int(df["ap_lo"].mean()),
    )
    cholesterol = st.sidebar.selectbox(
        "Cholesterol Level",
        sorted(df["cholesterol"].unique()),
        format_func=lambda value: {
            1: "1 - Normal",
            2: "2 - Above normal",
            3: "3 - Well above normal",
        }.get(value, str(value)),
    )
    weight = st.sidebar.slider(
        "Weight (kg)",
        float(df["weight"].min()),
        float(df["weight"].max()),
        float(df["weight"].mean()),
    )

    input_data = pd.DataFrame(
        [[age_years, ap_hi, ap_lo, cholesterol, weight]],
        columns=TOP_FEATURES,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Current Inputs")
    st.sidebar.dataframe(
        input_data.rename(columns=FEATURE_LABELS),
        hide_index=True,
        use_container_width=True,
    )
    return input_data


input_df = user_input()
scaled_input = scaler.transform(input_df)
prediction = model.predict(scaled_input)[0]
prediction_proba = model.predict_proba(scaled_input)[0][1]
probability_percent = int(round(prediction_proba * 100))
prediction_label = "Disease Detected" if prediction == 1 else "No Disease"
prediction_class = "warning" if prediction == 1 else "ok"

st.markdown(
    """
    <div class="app-header">
        <h1>❤️Heart Disease Prediction Dashboard</h1>
        <p>Explore patient risk, feature distributions, and model evaluation in one place🩺.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

result_col, probability_col, records_col = st.columns([1.2, 1, 1])

with result_col:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="label">Prediction</p>
            <p class="value {prediction_class}">{prediction_label}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with probability_col:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="label">Disease Probability</p>
            <p class="value">{probability_percent}%</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(probability_percent)

with records_col:
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="label">Cleaned Records</p>
            <p class="value">{len(df):,}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

overview_tab, distributions_tab, insights_tab, performance_tab = st.tabs(
    ["Overview", "Feature Distributions", "Data Insights", "Model Performance"]
)

with overview_tab:
    left_col, right_col = st.columns([1, 1])
    with left_col:
        st.subheader("Patient Inputs")
        st.dataframe(
            input_df.rename(columns=FEATURE_LABELS),
            hide_index=True,
            use_container_width=True,
        )
    with right_col:
        st.subheader("Feature Correlation")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        corr = df[TOP_FEATURES + ["cardio"]].corr()
        sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, ax=ax)
        ax.set_title("")
        st.pyplot(fig, use_container_width=True)

with distributions_tab:
    st.subheader("Feature Distributions")
    st.markdown(
        '<p class="section-note">The red dashed line shows where the current patient value falls in the dataset.</p>',
        unsafe_allow_html=True,
    )
    dist_columns = st.columns(2)
    for index, feature in enumerate(TOP_FEATURES):
        with dist_columns[index % 2]:
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            sns.histplot(df[feature], kde=True, bins=30, color="#4f8cc9", ax=ax)
            ax.axvline(
                float(input_df[feature].iloc[0]),
                color="#dc2626",
                linestyle="--",
                linewidth=2,
                label="Patient value",
            )
            ax.set_title(FEATURE_LABELS[feature])
            ax.set_xlabel(FEATURE_LABELS[feature])
            ax.set_ylabel("Count")
            ax.legend()
            st.pyplot(fig, use_container_width=True)

with insights_tab:
    st.subheader("Dataset Insights")
    insight_col_1, insight_col_2 = st.columns(2)
    with insight_col_1:
        st.pyplot(plot_cardio_pie(df), use_container_width=True)
        st.pyplot(plot_age_line(df), use_container_width=True)
    with insight_col_2:
        st.pyplot(plot_cholesterol_bar(df), use_container_width=True)
        st.pyplot(plot_blood_pressure_multiline(df), use_container_width=True)

    with st.expander("Show outlier histograms"):
        st.pyplot(plot_outlier_histograms(df), use_container_width=True)

with performance_tab:
    st.subheader("Model Evaluation")
    perf_col_1, perf_col_2 = st.columns([1, 1.1])
    with perf_col_1:
        st.pyplot(
            plot_model_confusion_matrix(model, scaler, df, TOP_FEATURES),
            use_container_width=True,
        )
    with perf_col_2:
        roc_files = [
            ("PCA Dataset", "roc_curve_PCA_Dataset.png"),
            ("Feature-Selected Dataset", "roc_curve_Feature-Selected_Dataset.png"),
        ]

        for label, file in roc_files:
            try:
                st.image(file, caption=f"ROC Curve - {label}", use_container_width=True)
            except Exception:
                st.warning(
                    f"ROC curve for {label} is not available. Run 04_supervised_learning.py first."
                )

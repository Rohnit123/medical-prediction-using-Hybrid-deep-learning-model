import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from src.tabular import list_tabular_models, load_tabular_model

st.set_page_config(
    page_title="AI Disease Prediction System",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --navy: #071c2c;
        --deep-blue: #0f3d5e;
        --teal: #1282a2;
        --sky: #8ed1e8;
        --gold: #f2b860;
        --mist: rgba(248, 252, 255, 0.98);
        --glass: rgba(255, 255, 255, 0.2);
        --panel: rgba(255, 255, 255, 0.97);
        --text: #102738;
        --muted: #365368;
        --shadow-xl: 0 30px 80px rgba(7, 28, 44, 0.28);
        --shadow-lg: 0 18px 45px rgba(7, 28, 44, 0.18);
    }

    .stApp {
        background:
            linear-gradient(120deg, rgba(4, 18, 29, 0.9), rgba(9, 53, 81, 0.72)),
            url("https://images.unsplash.com/photo-1586773860418-d37222d8fce3?auto=format&fit=crop&w=1800&q=80");
        background-size: cover;
        background-position: center center;
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1240px;
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(4, 18, 29, 0.99), rgba(10, 53, 78, 0.95));
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    [data-testid="stSidebar"] * {
        color: #f5fbff;
    }

    .hero-wrap {
        position: relative;
        overflow: hidden;
        border-radius: 34px;
        padding: 2.2rem;
        background:
            radial-gradient(circle at top right, rgba(242,184,96,0.22), transparent 28%),
            linear-gradient(135deg, rgba(255,255,255,0.99), rgba(241,248,252,0.96));
        border: 1px solid rgba(210, 225, 235, 0.95);
        box-shadow: var(--shadow-xl);
        backdrop-filter: blur(16px);
        margin-bottom: 1.2rem;
    }

    .hero-grid {
        display: grid;
        grid-template-columns: 1.25fr 0.95fr;
        gap: 1.4rem;
        align-items: center;
    }

    .eyebrow {
        display: inline-block;
        padding: 0.45rem 0.85rem;
        border-radius: 999px;
        background: rgba(7, 28, 44, 0.08);
        color: var(--deep-blue);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .hero-title {
        margin: 0.9rem 0 0.9rem 0;
        color: var(--navy);
        font-size: clamp(2.3rem, 5vw, 4.4rem);
        line-height: 0.98;
        font-weight: 900;
        max-width: 720px;
    }

    .hero-copy {
        color: var(--text);
        font-size: 1.02rem;
        line-height: 1.75;
        max-width: 690px;
        margin-bottom: 1.2rem;
    }

    .hero-actions {
        display: flex;
        flex-wrap: wrap;
        gap: 0.8rem;
        margin-bottom: 1.2rem;
    }

    .cta-primary,
    .cta-secondary {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.8rem 1.15rem;
        border-radius: 999px;
        font-weight: 700;
        text-decoration: none;
    }

    .cta-primary {
        background: linear-gradient(135deg, var(--navy), var(--deep-blue));
        color: #ffffff;
        box-shadow: 0 14px 32px rgba(10, 47, 75, 0.24);
    }

    .cta-secondary {
        background: rgba(7, 28, 44, 0.07);
        color: var(--deep-blue);
        border: 1px solid rgba(7, 28, 44, 0.08);
    }

    .hero-metrics {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.8rem;
    }

    .metric-chip {
        background: rgba(241, 247, 251, 0.96);
        border: 1px solid rgba(197, 216, 228, 0.95);
        border-radius: 22px;
        padding: 0.95rem 1rem;
    }

    .metric-chip strong {
        display: block;
        color: var(--navy);
        font-size: 1rem;
        margin-bottom: 0.15rem;
    }

    .metric-chip span {
        color: var(--text);
        font-size: 0.86rem;
    }

    .hero-visual {
        position: relative;
        min-height: 420px;
        border-radius: 28px;
        overflow: hidden;
        background:
            linear-gradient(180deg, rgba(6, 23, 36, 0.2), rgba(6, 23, 36, 0.62)),
            url("https://images.unsplash.com/photo-1538108149393-fbbd81895907?auto=format&fit=crop&w=1200&q=80");
        background-size: cover;
        background-position: center;
        box-shadow: var(--shadow-lg);
    }

    .hero-card-float {
        position: absolute;
        left: 22px;
        right: 22px;
        bottom: 22px;
        padding: 1rem 1.1rem;
        border-radius: 22px;
        background: rgba(255,255,255,0.96);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(215, 228, 236, 0.95);
        box-shadow: 0 12px 30px rgba(7, 28, 44, 0.18);
    }

    .hero-card-float strong {
        color: var(--navy);
        display: block;
        font-size: 1.02rem;
        margin-bottom: 0.2rem;
    }

    .hero-card-float span {
        color: var(--text);
        font-size: 0.9rem;
        line-height: 1.5;
    }

    .strip-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin: 1rem 0 1.25rem 0;
    }

    .strip-card {
        border-radius: 24px;
        padding: 1.15rem;
        background: rgba(255,255,255,0.97);
        border: 1px solid rgba(210, 225, 235, 0.95);
        box-shadow: var(--shadow-lg);
        backdrop-filter: blur(12px);
    }

    .strip-card h4 {
        margin: 0 0 0.35rem 0;
        color: var(--navy);
        font-size: 1.06rem;
    }

    .strip-card p {
        margin: 0;
        color: var(--text);
        line-height: 1.65;
        font-size: 0.93rem;
    }

    .section-shell {
        margin-top: 0.75rem;
        margin-bottom: 0.55rem;
        padding: 1.15rem 1.2rem;
        border-radius: 24px;
        background: rgba(255,255,255,0.97);
        border: 1px solid rgba(210, 225, 235, 0.95);
        box-shadow: var(--shadow-lg);
    }

    .section-shell h3 {
        margin: 0 0 0.35rem 0;
        color: var(--navy);
        font-size: 1.28rem;
    }

    .section-shell p {
        margin: 0;
        color: var(--text);
        line-height: 1.7;
    }

    [data-baseweb="tab-list"] {
        gap: 0.75rem;
        margin: 0.75rem 0 0.8rem 0;
    }

    [data-baseweb="tab"] {
        border-radius: 999px;
        padding: 0.62rem 1.18rem;
        background: rgba(255,255,255,0.96);
        border: 1px solid rgba(201, 220, 231, 0.95);
        color: var(--deep-blue) !important;
        box-shadow: 0 8px 18px rgba(7, 28, 44, 0.08);
        font-weight: 800;
        border-bottom: 4px solid #2d8ec4;
    }

    [data-baseweb="tab"][aria-selected="true"] {
        background: #ffffff;
        color: #0f3d5e !important;
        border: 1px solid rgba(156, 198, 220, 0.98);
        border-bottom: 4px solid #0f6ea8;
        box-shadow: 0 10px 22px rgba(15, 61, 94, 0.16);
    }

    [data-baseweb="tab-highlight"] {
        background: transparent !important;
    }

    .stButton > button {
        border-radius: 999px;
        border: none;
        padding: 0.82rem 1.35rem;
        background: linear-gradient(135deg, var(--navy), var(--deep-blue));
        color: #fff;
        font-weight: 800;
        box-shadow: 0 14px 30px rgba(15, 61, 94, 0.25);
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #0b2740, #14587f);
    }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.98);
        border: 1px solid rgba(205, 223, 234, 0.95);
        border-radius: 22px;
        padding: 1rem;
        box-shadow: 0 12px 28px rgba(7, 28, 44, 0.12);
    }

    div[data-testid="stMetricLabel"] {
        color: var(--navy);
        font-weight: 700;
    }

    div[data-testid="stMetricValue"] {
        color: var(--text);
    }

    div[data-testid="stAlert"] {
        border-radius: 18px;
        box-shadow: 0 10px 24px rgba(0,0,0,0.12);
    }

    [data-testid="stMarkdownContainer"],
    [data-testid="stText"],
    label,
    p,
    li,
    h1,
    h2,
    h3,
    h4,
    h5,
    h6 {
        color: var(--text);
    }

    .stCaption {
        color: #46657b;
    }

    [data-testid="stFileUploader"],
    [data-testid="stNumberInput"],
    [data-testid="stTextInput"],
    [data-testid="stSelectbox"] {
        background: rgba(255,255,255,0.98);
        border: 1px solid rgba(201, 220, 231, 0.95);
        border-radius: 18px;
        padding: 0.35rem;
    }

    [data-testid="stFileUploader"] label,
    [data-testid="stNumberInput"] label,
    [data-testid="stTextInput"] label,
    [data-testid="stSelectbox"] label {
        color: var(--navy);
        font-weight: 700;
    }

    .stTextInput input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] > div {
        color: var(--text);
        background: #ffffff;
    }

    div[data-testid="stDataFrame"] {
        background: rgba(255,255,255,0.98);
        border: 1px solid rgba(205, 223, 234, 0.95);
        border-radius: 18px;
        padding: 0.35rem;
    }

    @media (max-width: 900px) {
        .hero-grid,
        .strip-grid,
        .hero-metrics {
            grid-template-columns: 1fr;
        }

        .hero-wrap {
            padding: 1.3rem;
            border-radius: 24px;
        }

        .hero-visual {
            min-height: 280px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "hybrid_model.h5"
IMAGE_METADATA_PATH = BASE_DIR / "model" / "image_model_metadata.json"


@st.cache_resource
def load_image_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_clinical_model(model_key):
    return load_tabular_model(model_key)


def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((128, 128))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image


def get_image_class_names():
    if IMAGE_METADATA_PATH.exists():
        metadata = json.loads(IMAGE_METADATA_PATH.read_text())
        return metadata.get("class_names", [])

    train_dir = BASE_DIR / "datasets" / "images" / "train"
    if train_dir.exists():
        return sorted([path.name for path in train_dir.iterdir() if path.is_dir()])
    return []


def predict_image_label(model, processed):
    raw_prediction = model.predict(processed, verbose=0)[0]
    raw_prediction = np.asarray(raw_prediction)
    class_names = get_image_class_names()

    if raw_prediction.ndim == 0 or raw_prediction.shape == () or raw_prediction.shape[0] == 1:
        score = float(raw_prediction.reshape(-1)[0])
        negative_label = class_names[0] if len(class_names) >= 1 else "normal"
        positive_label = class_names[1] if len(class_names) >= 2 else "disease"
        if score > 0.5:
            return positive_label, score
        return negative_label, 1 - score

    predicted_index = int(np.argmax(raw_prediction))
    predicted_label = (
        class_names[predicted_index]
        if predicted_index < len(class_names)
        else f"class_{predicted_index}"
    )
    confidence = float(raw_prediction[predicted_index])
    return predicted_label, confidence


def build_manual_inputs(metadata):
    inputs = {}
    features = metadata["feature_columns"]
    cols_per_row = 3
    for i in range(0, len(features), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col_index in enumerate(range(i, min(i + cols_per_row, len(features)))):
            column = features[col_index]
            with cols[j]:
                if column in metadata.get("numeric_features", []):
                    default = 30.0 if "age" in column.lower() else 0.0
                    inputs[column] = st.number_input(
                        column.replace("_", " ").title(),
                        value=float(default),
                        key=f"input_{column}",
                    )
                elif column in metadata.get("categorical_options", {}):
                    options = metadata["categorical_options"][column]
                    inputs[column] = st.selectbox(
                        column.replace("_", " ").title(),
                        options,
                        key=f"input_{column}",
                    )
                else:
                    inputs[column] = st.text_input(
                        column.replace("_", " ").title(),
                        key=f"input_{column}",
                    )
    return inputs


with st.sidebar:
    st.markdown("## Hospital Intelligence")
    st.caption("Enterprise-style diagnostic workspace")
    st.info(
        "**Capabilities**\n\n"
        "- Image-based disease screening\n"
        "- Clinical-data risk analysis\n"
        "- Modern, presentation-ready interface"
    )
    st.markdown("### Why It Feels Premium")
    st.write(
        "Sharper hierarchy, stronger visuals, calmer spacing, and richer storytelling "
        "around the AI workflow."
    )
    st.divider()
    st.caption("Built for final year project demos and portfolio showcases")

st.markdown(
    """
    <section class="hero-wrap">
        <div class="hero-grid">
            <div>
                <span class="eyebrow">Enterprise Healthcare AI</span>
                <h1 class="hero-title">A premium clinical intelligence dashboard for modern disease prediction</h1>
                <p class="hero-copy">
                    Designed to feel closer to a big-company medical platform than a student prototype, this interface blends hospital-grade visual language with a guided diagnostic workflow for medical scans and clinical data.
                </p>
                <div class="hero-actions">
                    <a class="cta-primary" href="#image-prediction">Explore Image Analysis</a>
                    <a class="cta-secondary" href="#clinical-prediction">Open Clinical Models</a>
                </div>
                <div class="hero-metrics">
                    <div class="metric-chip">
                        <strong>2 Prediction Modes</strong>
                        <span>Images and structured clinical inputs</span>
                    </div>
                    <div class="metric-chip">
                        <strong>Pretrained Models</strong>
                        <span>Ready for instant live demos</span>
                    </div>
                    <div class="metric-chip">
                        <strong>Polished Delivery</strong>
                        <span>Made to impress project evaluators</span>
                    </div>
                </div>
            </div>
            <div class="hero-visual">
                <div class="hero-card-float">
                    <strong>Hospital-ready visual storytelling</strong>
                    <span>Large-scale imagery, glass panels, and cleaner content grouping create a more confident and credible first impression.</span>
                </div>
            </div>
        </div>
    </section>
    <section class="strip-grid">
        <div class="strip-card">
            <h4>Medical Image Workflow</h4>
            <p>Upload radiology-style scans and surface the AI result with strong, presentation-friendly confidence visuals.</p>
        </div>
        <div class="strip-card">
            <h4>Clinical Intelligence</h4>
            <p>Choose a disease dataset, switch algorithms, and generate predictions from structured patient information.</p>
        </div>
        <div class="strip-card">
            <h4>Big-Company Aesthetic</h4>
            <p>Intentional spacing, elevated surfaces, premium gradients, and brand-like composition make the app feel more mature.</p>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

image_tab, clinical_tab = st.tabs(["Image Prediction", "Clinical Data Prediction"])

with image_tab:
    st.markdown(
        """
        <div class="section-shell" id="image-prediction">
            <h3>Medical Scan Intelligence</h3>
            <p>Upload a hospital scan such as an X-ray or MRI and let the neural network evaluate the most likely class with confidence scoring.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error("Image model not found. Train it first with: `python -m src.train`")
    else:
        left, right = st.columns([1.05, 0.95])

        with left:
            st.markdown("#### Upload Medical Image")
            uploaded_file = st.file_uploader(
                "Choose a medical image file",
                type=["jpg", "jpeg", "png"],
                key="image_upload",
            )
            st.caption("Recommended: chest X-rays, grayscale scans, or clean diagnostic image samples.")

            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Scan", use_container_width=True)

        with right:
            st.markdown("#### AI Analysis Panel")
            if uploaded_file is None:
                st.info("Upload a scan to unlock the live diagnostic preview.")
                st.image(
                    "https://images.unsplash.com/photo-1579684385127-1ef15d508118?auto=format&fit=crop&w=1200&q=80",
                    use_container_width=True,
                    caption="Hospital imaging environment",
                )
            else:
                if st.button("Run Premium AI Analysis", use_container_width=True, type="primary"):
                    with st.spinner("Analyzing scan features and computing model confidence..."):
                        image_model = load_image_model()
                        processed = preprocess_image(image)
                        label, confidence = predict_image_label(image_model, processed)
                        st.success("Analysis complete")
                        m1, m2 = st.columns(2)
                        m1.metric("Predicted Class", label.replace("_", " ").title())
                        m2.metric("Confidence", f"{confidence * 100:.2f}%")
                        st.progress(confidence, text="Neural confidence index")

with clinical_tab:
    st.markdown(
        """
        <div class="section-shell" id="clinical-prediction">
            <h3>Structured Clinical Prediction</h3>
            <p>Use patient measurements, symptoms, and clinical indicators to generate risk predictions with pretrained machine learning models.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_models = list_tabular_models()
    if not available_models:
        st.error("Clinical-data models not trained yet. Run: `python -m src.train_tabular`")
    else:
        cfg1, cfg2 = st.columns(2)

        with cfg1:
            dataset_options = sorted(
                {
                    metadata.get("dataset_display_name", metadata["display_name"])
                    for metadata in available_models
                }
            )
            selected_dataset = st.selectbox("Select Clinical Dataset", dataset_options)

        dataset_models = [
            metadata
            for metadata in available_models
            if metadata.get("dataset_display_name", metadata["display_name"]) == selected_dataset
        ]

        algorithm_order = [
            "random_forest",
            "gradient_boosting",
            "xgboost",
            "decision_tree",
            "logistic_regression",
        ]
        dataset_models = sorted(
            dataset_models,
            key=lambda metadata: algorithm_order.index(metadata.get("algorithm_key"))
            if metadata.get("algorithm_key") in algorithm_order
            else 999,
        )

        with cfg2:
            selected_algorithm_label = st.selectbox(
                "Select Prediction Algorithm",
                [metadata.get("algorithm_display_name", metadata["display_name"]) for metadata in dataset_models],
            )

        selected_metadata = next(
            metadata
            for metadata in dataset_models
            if metadata.get("algorithm_display_name", metadata["display_name"])
            == selected_algorithm_label
        )

        clinical_model, metadata = load_clinical_model(selected_metadata["model_key"])
        model_score = selected_metadata.get("score", 0)

        top1, top2, top3 = st.columns(3)
        top1.metric("Selected Dataset", selected_dataset)
        top2.metric("Algorithm", selected_algorithm_label)
        top3.metric("Test Accuracy", f"{model_score * 100:.2f}%")

        st.markdown("#### Patient Data Entry")
        with st.container(border=True):
            manual_inputs = build_manual_inputs(metadata)

            if st.button("Generate Clinical Prediction", use_container_width=True, type="primary"):
                with st.spinner("Processing patient inputs through the selected model..."):
                    input_frame = pd.DataFrame([manual_inputs])
                    predicted_label = clinical_model.predict(input_frame)[0]
                    st.success("Prediction generated")
                    st.metric("Primary Diagnosis", predicted_label.replace("_", " ").title())

                    if hasattr(clinical_model, "predict_proba"):
                        st.markdown("##### Probability Breakdown")
                        probabilities = clinical_model.predict_proba(input_frame)[0]
                        class_names = clinical_model.named_steps["classifier"].classes_
                        prob_df = pd.DataFrame(
                            {
                                "Class": [name.replace("_", " ").title() for name in class_names],
                                "Probability": probabilities,
                            }
                        ).sort_values("Probability", ascending=False)
                        st.dataframe(
                            prob_df.style.format({"Probability": "{:.2%}"}).background_gradient(
                                cmap="Blues", subset=["Probability"]
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )

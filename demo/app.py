import io
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from utils.config import CHECKPOINT_PATH, EXAMPLE_IMAGES, LABELS_PATH, MODEL_CONFIG
from utils.inference import load_model, predict
from utils.labels import load_labels

st.set_page_config(
    page_title="EuroSAT Vision Mamba Classifier",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .prediction-card {
        background: linear-gradient(135deg, #1b2845 0%, #274060 100%);
        border-radius: 12px;
        padding: 1.5rem;
        color: white;
        margin-bottom: 1rem;
    }
    .prediction-label {
        font-size: 0.9rem;
        opacity: 0.85;
        margin-bottom: 0.25rem;
    }
    .prediction-value {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .confidence-value {
        font-size: 1.25rem;
        font-weight: 600;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading Vision Mamba classifier...")
def get_model():
    return load_model(CHECKPOINT_PATH)


@st.cache_data(show_spinner=False)
def get_labels():
    return load_labels(LABELS_PATH)


def load_image_from_upload(uploaded_file) -> Image.Image:
    data = uploaded_file.getvalue()
    if not data:
        raise ValueError("Uploaded file is empty.")
    return Image.open(io.BytesIO(data))


def load_image_from_path(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Example image not found: {path.name}")
    return Image.open(path)


def probability_chart(top_k: list[tuple[str, float]]) -> alt.Chart:
    df = pd.DataFrame(top_k, columns=["Class", "Probability"])
    df["Percent"] = df["Probability"] * 100

    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Percent:Q", title="Confidence (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Class:N", sort="-x", title=None),
            color=alt.Color(
                "Percent:Q",
                scale=alt.Scale(scheme="tealblues"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Class:N", title="Class"),
                alt.Tooltip("Percent:Q", title="Confidence", format=".2f"),
            ],
        )
        .properties(height=280)
    )


def render_sidebar() -> tuple[Image.Image | None, str | None]:
    st.sidebar.title("Input")
    st.sidebar.caption("Upload a satellite image or pick an example.")

    uploaded_file = st.sidebar.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png", "webp"],
        help="RGB satellite patch for land-cover classification.",
    )

    example_choice = st.sidebar.selectbox(
        "Example image",
        options=["None"] + list(EXAMPLE_IMAGES.keys()),
        index=2,
        help="Quick-start samples from all 10 EuroSAT classes.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Model")
    st.sidebar.markdown(
        f"""
        - **Architecture:** Vision Mamba MAE (`Vim` / `SatMamba`)
        - **Backbone:** {MODEL_CONFIG['depth']}-layer 4-way cross-scan SSM
        - **Input size:** {MODEL_CONFIG['img_size']} × {MODEL_CONFIG['img_size']} RGB
        - **Classes:** {MODEL_CONFIG['num_classes']} EuroSAT land-cover types
        - **Val / Test Acc:** `98.22%` / `97.56%`
        - **Device:** CPU inference
        """
    )

    st.sidebar.divider()
    st.sidebar.subheader("Dataset")
    st.sidebar.markdown(
        """
        **EuroSAT** (RGB subset, Kaggle `apollo2506/eurosat-dataset`) — Sentinel-2
        satellite imagery across 10 land-use / land-cover classes.
        """
    )

    image = None
    source = None

    if uploaded_file is not None:
        try:
            image = load_image_from_upload(uploaded_file)
            source = f"Upload: {uploaded_file.name}"
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.sidebar.error(f"Could not read uploaded image: {exc}")
    elif example_choice != "None":
        try:
            image = load_image_from_path(EXAMPLE_IMAGES[example_choice])
            source = f"Example: {example_choice}"
        except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
            st.sidebar.error(str(exc))

    return image, source


def main():
    st.title("EuroSAT Land Cover Classification (Vision Mamba MAE)")
    st.markdown(
        "Classify satellite imagery with a self-supervised **Vision Mamba Masked Autoencoder (Vim-MAE)** "
        "using 4-way spatial cross-scan blocks, fine-tuned on EuroSAT RGB (`97.56%` test accuracy)."
    )

    try:
        labels = get_labels()
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Failed to load labels.json: {exc}")
        st.stop()

    try:
        model = get_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Place `model_best.pth` in the `checkpoints/` folder before running inference.")
        st.stop()
    except Exception as exc:
        st.error(f"Failed to load model checkpoint: {exc}")
        st.stop()

    image, source = render_sidebar()

    col_image, col_results = st.columns([1, 1], gap="large")

    with col_image:
        st.subheader("Image Preview")
        if image is None:
            st.info("Upload an image or select an example from the sidebar to run inference.")
        else:
            st.image(image, caption=source, use_container_width=True)
            st.caption(
                f"Model input is resized to {MODEL_CONFIG['img_size']}×{MODEL_CONFIG['img_size']} "
                "with EuroSAT RGB normalization."
            )

    with col_results:
        st.subheader("Prediction")
        if image is None:
            st.empty()
        else:
            try:
                result = predict(model, image, labels, top_k=5)

                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <div class="prediction-label">Predicted class</div>
                        <p class="prediction-value">{result.predicted_class}</p>
                        <div class="prediction-label">Confidence</div>
                        <p class="confidence-value">{result.confidence * 100:.2f}%</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Top-5 predictions**")
                st.altair_chart(probability_chart(result.top_k), use_container_width=True)

                with st.expander("Raw probabilities"):
                    prob_df = pd.DataFrame(result.top_k, columns=["Class", "Probability"])
                    prob_df["Confidence (%)"] = prob_df["Probability"] * 100
                    st.dataframe(
                        prob_df[["Class", "Confidence (%)"]].style.format({"Confidence (%)": "{:.2f}"}),
                        use_container_width=True,
                        hide_index=True,
                    )

            except Exception as exc:
                st.error(f"Inference failed: {exc}")


if __name__ == "__main__":
    main()

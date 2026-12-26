"""Streamlit interface for the HAM10000 custom CNN experiments."""

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from lesionlab.config import CLASSES, CLASS_CODES, DATASET_URL, EXPERIMENTS, PAPER_URL
from lesionlab.images import model_pixels, read_upload

ROOT = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("LESIONLAB_ARTIFACTS", ROOT / "artifacts")).resolve()

st.set_page_config(page_title="Skin Lesion Image Classification", layout="wide")


def read_results():
    results_path = ARTIFACTS / "results.json"
    if not results_path.is_file():
        return None
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
        if results["schema_version"] != 1 or tuple(results["classes"]) != CLASS_CODES:
            raise ValueError("Incompatible result schema or class order.")
        if results["selected_model"] not in EXPERIMENTS:
            raise ValueError("Unrecognized model configuration.")
        return results
    except (OSError, ValueError, KeyError, TypeError):
        st.error("The training results could not be read. Check the experiment artifacts.")
        return None


@st.cache_resource
def load_model(path: str, modified_ns: int):
    import tensorflow as tf

    return tf.keras.models.load_model(path, compile=False)


def score_chart(scores):
    ranking = pd.DataFrame({
        "Class": list(CLASS_CODES),
        "Lesion type": list(CLASSES.values()),
        "Score": scores,
    }).sort_values("Score", ascending=False)
    return (
        alt.Chart(ranking)
        .mark_bar(cornerRadiusEnd=4, size=13, color="#26856D")
        .encode(
            y=alt.Y("Class:N", sort=ranking["Class"].tolist(), title=None,
                    axis=alt.Axis(labelOverlap=False)),
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            tooltip=["Lesion type:N", alt.Tooltip("Score:Q", format=".1%")],
        )
        .properties(height=205)
    )


def show_classifier(results):
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Choose a dermoscopic image")
        examples = [
            code for code in CLASS_CODES
            if results and code in results.get("demo_images", {})
            and (ARTIFACTS / "examples" / f"{code}.jpg").is_file()
        ]
        image = None
        source = "Upload an image"
        if examples:
            source = st.radio("Image source", [source, "Try a dataset example"], horizontal=True)
        if source == "Try a dataset example":
            code = st.selectbox("Example reference label", examples, format_func=lambda code: CLASSES[code])
            try:
                image = read_upload((ARTIFACTS / "examples" / f"{code}.jpg").read_bytes())
            except (OSError, ValueError):
                st.error("This dataset example could not be read.")
            caption = f"HAM10000 · {results['demo_images'][code]}"
        else:
            st.caption("JPEG or PNG up to 12 MB. Choose an image you have permission to use.")
            uploaded = st.file_uploader("Dermoscopic image", type=["jpg", "jpeg", "png"],
                                        label_visibility="collapsed")
            caption = "Uploaded image"
            if uploaded is not None:
                try:
                    image = read_upload(uploaded.getvalue())
                except ValueError as error:
                    st.error(str(error))
        if image is not None:
            preview = image.copy()
            preview.thumbnail((620, 340))
            st.image(preview, caption=caption)
    with right:
        st.subheader("Model prediction")
        if results is None:
            st.info("Predictions will be available after training produces a model checkpoint.")
            return
        variant = results["selected_model"]
        path = ARTIFACTS / variant / "model.keras"
        if not path.is_file():
            st.error("The selected model checkpoint is missing.")
            return
        st.caption(f"{EXPERIMENTS[variant][0]} · selected using validation macro F1")
        if image is None:
            st.info("Upload an image to see its predicted class and all seven model scores.")
            return
        try:
            with st.spinner("Classifying image…"):
                model = load_model(str(path), path.stat().st_mtime_ns)
                pixels = model_pixels(image, results["image_size"])
                scores = np.asarray(model(pixels[None, ...], training=False))[0]
                if scores.shape != (len(CLASS_CODES),) or not np.isfinite(scores).all():
                    raise ValueError("Unexpected model scores.")
        except (ValueError, RuntimeError, OSError, ImportError):
            st.error("The model could not process this image. Check the model checkpoint and runtime.")
            return
        top = int(np.argmax(scores))
        st.markdown(f"#### {CLASSES[CLASS_CODES[top]]}")
        st.metric("Top model score", f"{scores[top]:.1%}")
        st.altair_chart(score_chart(scores))
        st.caption("Scores are model outputs for this dataset and are uncalibrated.")


def show_evaluation(results):
    st.subheader("Held-out test performance")
    if results is None:
        st.info("The comparison table, learning curves, and confusion matrices will appear after training.")
        return
    models = results["models"]
    selected = next(model for model in models if model["key"] == results["selected_model"])
    accuracy, f1, images = st.columns(3)
    accuracy.metric("Selected model accuracy", f"{selected['accuracy']:.1%}")
    f1.metric("Selected model macro F1", f"{selected['macro_f1']:.3f}")
    images.metric("Test images", f"{results['split']['test']['images']:,}")
    st.caption("Macro metrics give every class equal weight. Training time includes validation and checkpointing.")
    frame = pd.DataFrame([
        {
            "Model": model["name"],
            "Test loss": model["test_loss"],
            "Train time (s)": model["training_seconds"],
            "Accuracy": model["accuracy"],
            "Macro precision": model["macro_precision"],
            "Macro recall": model["macro_recall"],
            "Macro F1": model["macro_f1"],
        }
        for model in models
    ])
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%.3f") for column in frame.columns[1:]
        },
    )
    choice = st.selectbox(
        "Inspect a model", [model["key"] for model in models],
        index=[model["key"] for model in models].index(selected["key"]),
        format_func=lambda key: EXPERIMENTS[key][0],
    )
    model = next(model for model in models if model["key"] == choice)
    st.caption(f"Best checkpoint · epoch {model['best_epoch']} · validation macro F1 {model['validation_macro_f1']:.3f}")
    curves, matrix = st.columns([1.55, 1], gap="medium")
    for column, filename, caption in [
        (curves, "learning_curves.png", "Training and validation learning curves"),
        (matrix, "confusion_matrix.png", "Test confusion matrix"),
    ]:
        path = ARTIFACTS / choice / filename
        if path.is_file():
            column.image(str(path), caption=caption, width="stretch")
    with st.expander("Per-class test metrics"):
        frame = pd.DataFrame.from_dict(model["per_class"], orient="index").rename_axis("Class")
        frame["support"] = frame["support"].astype(int)
        st.dataframe(frame.round(3))


def show_method(results):
    st.subheader("Dataset and experiment design")
    st.markdown(
        f"[HAM10000]({DATASET_URL}) contains 10,015 dermoscopic images across seven lesion types. "
        "The experiment uses the image as input and the metadata diagnosis code as the target. "
        f"[Dataset paper]({PAPER_URL})"
    )
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### Lesion classes")
        st.dataframe(
            pd.DataFrame(CLASSES.items(), columns=["Code", "Lesion type"]), hide_index=True
        )
    with right:
        st.markdown("#### Three custom CNNs")
        st.markdown(
            "Each model learns from randomly initialized weights. The shared architecture has four "
            "convolutional blocks, global average pooling, a dense layer, and seven softmax outputs.\n\n"
            "1. Baseline CNN\n2. CNN with flips, rotation, and zoom\n"
            "3. CNN with the same augmentation and 35% dropout"
        )
        st.markdown(
            "The split assigns each lesion to one partition, targeting 70% training, "
            "15% validation, and 15% testing at the lesion level. "
            "Training uses class weights to account for imbalanced labels."
        )
    if results:
        st.markdown("#### Split sizes")
        frame = pd.DataFrame({
            name.title(): {"Images": item["images"], "Lesions": item["lesions"]}
            for name, item in results["split"].items()
        }).T
        st.dataframe(frame)
        counts = pd.DataFrame([
            {"Class": code, "Partition": name.title(), "Images": item["classes"][code]}
            for name, item in results["split"].items()
            for code in CLASS_CODES
        ])
        st.markdown("#### Image counts by class")
        st.altair_chart(
            alt.Chart(counts).mark_bar().encode(
                x=alt.X("Class:N", sort=list(CLASS_CODES)),
                y="Images:Q",
                color=alt.Color(
                    "Partition:N", scale=alt.Scale(
                        domain=["Train", "Validation", "Test"],
                        range=["#176D57", "#7EB09C", "#CE9964"],
                    ),
                ),
                tooltip=["Class", "Partition", "Images"],
            ).properties(height=245),
        )


style = (ROOT / "lesionlab/style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
st.markdown(
    """
    <section class="project-hero">
      <p>CSC-342(L) · Custom CNN</p>
      <h1>Skin Lesion Image Classification</h1>
      <p class="project-description">Explore seven lesion classes with a convolutional neural network
      trained from scratch on HAM10000.</p>
    </section>
    """,
    unsafe_allow_html=True,
)
st.caption("Educational demonstration only. Do not use model predictions for medical decisions.")
results = read_results()
classifier, evaluation, method = st.tabs(["Classify image", "Model comparison", "Dataset & method"])
with classifier:
    show_classifier(results)
with evaluation:
    show_evaluation(results)
with method:
    show_method(results)
st.markdown(
    '<footer class="project-footer">Rahid · 15336 · City University of Science &amp; Information Technology</footer>',
    unsafe_allow_html=True,
)

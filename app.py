"""Streamlit interface for the HAM10000 skin lesion classification demo.

The demo compares three custom CNNs trained from scratch with a production
EfficientNetV2B0 transfer-learning model (ImageNet-pretrained backbone,
fine-tuned on HAM10000). The checkpoint used for prediction is the one
selected by validation macro F1 in artifacts/results.json.
"""

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from lesionlab.config import CLASSES, CLASS_CODES, DATASET_URL, MODEL_INFO, PAPER_URL
from lesionlab.images import model_pixels, read_upload

ROOT = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("LESIONLAB_ARTIFACTS", ROOT / "artifacts")).resolve()
GREEN = "#176D57"
GREEN_LIGHT = "#7EB09C"
AMBER = "#CE9964"

st.set_page_config(
    page_title="Skin Lesion Image Classification",
    page_icon="🔬",
    layout="wide",
)


def read_results():
    results_path = ARTIFACTS / "results.json"
    if not results_path.is_file():
        return None
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
        if results["schema_version"] != 1 or tuple(results["classes"]) != CLASS_CODES:
            raise ValueError("Incompatible result schema or class order.")
        if results["selected_model"] not in MODEL_INFO:
            raise ValueError("Unrecognized model configuration.")
        if any(model["key"] not in MODEL_INFO for model in results["models"]):
            raise ValueError("Unrecognized model configuration.")
        return results
    except (OSError, ValueError, KeyError, TypeError):
        st.error("The training results could not be read. Check the experiment artifacts.")
        return None


@st.cache_resource
def load_model(path: str, modified_ns: int):
    import tensorflow as tf

    return tf.keras.models.load_model(path, compile=False)


def selected_entry(results):
    return next(m for m in results["models"] if m["key"] == results["selected_model"])


def entry_image_size(results, entry):
    return int(entry.get("image_size", results["image_size"]))


def score_chart(scores):
    ranking = pd.DataFrame({
        "Class": list(CLASS_CODES),
        "Lesion type": list(CLASSES.values()),
        "Score": scores,
    }).sort_values("Score", ascending=False)
    return (
        alt.Chart(ranking)
        .mark_bar(cornerRadiusEnd=4, size=14, color=GREEN)
        .encode(
            y=alt.Y("Class:N", sort=ranking["Class"].tolist(), title=None,
                    axis=alt.Axis(labelOverlap=False)),
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Model score",
                    axis=alt.Axis(format="%")),
            tooltip=["Lesion type:N", alt.Tooltip("Score:Q", format=".1%")],
        )
        .properties(height=215)
    )


def top_three_html(scores):
    order = np.argsort(scores)[::-1][:3]
    rows = []
    for rank, index in enumerate(order, start=1):
        code = CLASS_CODES[index]
        rows.append(
            f'<div class="top-row"><span class="top-rank">{rank}</span>'
            f'<span class="top-name">{CLASSES[code]} <small>({code})</small></span>'
            f'<span class="top-bar"><span style="width:{scores[index] * 100:.1f}%"></span></span>'
            f'<span class="top-score">{scores[index]:.1%}</span></div>'
        )
    return '<div class="top-three">' + "".join(rows) + "</div>"


def show_classifier(results):
    left, right = st.columns([1, 1], gap="large")
    image = None
    reference_code = None
    with left:
        st.subheader("Choose a dermoscopic image")
        examples = [
            code for code in CLASS_CODES
            if results and code in results.get("demo_images", {})
            and (ARTIFACTS / "examples" / f"{code}.jpg").is_file()
        ]
        source = "Upload an image"
        if examples:
            source = st.radio("Image source", [source, "Try a dataset example"], horizontal=True)
        if source == "Try a dataset example":
            reference_code = st.selectbox(
                "Example reference label", examples,
                format_func=lambda code: f"{CLASSES[code]} ({code})",
            )
            try:
                image = read_upload((ARTIFACTS / "examples" / f"{reference_code}.jpg").read_bytes())
            except (OSError, ValueError):
                st.error("This dataset example could not be read.")
            caption = f"HAM10000 held-out example · {results['demo_images'][reference_code]}"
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
            preview.thumbnail((640, 420))
            st.image(preview, caption=caption)
    with right:
        st.subheader("Model prediction")
        if results is None:
            st.info("Predictions will be available after training produces a model checkpoint.")
            return
        entry = selected_entry(results)
        variant = entry["key"]
        path = ARTIFACTS / variant / "model.keras"
        if not path.is_file():
            st.error("The selected model checkpoint is missing.")
            return
        st.caption(
            f"{entry['name']} · {MODEL_INFO[variant]['kind']} · "
            "selected using validation macro F1"
        )
        if image is None:
            st.info("Upload an image, or try a dataset example, to see the predicted "
                    "class and all seven model scores.")
            return
        try:
            with st.spinner("Classifying image…"):
                model = load_model(str(path), path.stat().st_mtime_ns)
                pixels = model_pixels(image, entry_image_size(results, entry))
                if entry.get("training", {}).get("tta"):
                    # Flip-averaged test-time augmentation, exactly as evaluated.
                    batch = np.stack([pixels, pixels[:, ::-1], pixels[::-1]])
                    scores = np.asarray(model(batch, training=False)).mean(axis=0)
                else:
                    scores = np.asarray(model(pixels[None, ...], training=False))[0]
                if scores.shape != (len(CLASS_CODES),) or not np.isfinite(scores).all():
                    raise ValueError("Unexpected model scores.")
        except (ValueError, RuntimeError, OSError, ImportError):
            st.error("The model could not process this image. Check the model checkpoint and runtime.")
            return
        top = int(np.argmax(scores))
        st.markdown(
            f'<div class="prediction-card"><p class="prediction-label">Predicted lesion type</p>'
            f'<p class="prediction-name">{CLASSES[CLASS_CODES[top]]}</p>'
            f'<p class="prediction-score">Top model score {scores[top]:.1%} · class code {CLASS_CODES[top]}</p></div>',
            unsafe_allow_html=True,
        )
        if reference_code is not None:
            if CLASS_CODES[top] == reference_code:
                st.success(f"Matches the example's reference label ({reference_code}).")
            else:
                st.warning(
                    f"Differs from the example's reference label ({reference_code}: "
                    f"{CLASSES[reference_code]}). One example is not a performance measure; "
                    "see Model comparison for held-out results."
                )
        st.markdown("**Top 3 model scores**")
        st.markdown(top_three_html(scores), unsafe_allow_html=True)
        st.markdown("**All seven class scores**")
        st.altair_chart(score_chart(scores))
        st.caption(
            "Scores are uncalibrated model outputs for the HAM10000 classes. "
            "They are not probabilities of disease and must not guide medical decisions."
        )


def comparison_chart(models, metric, title, selected_key):
    frame = pd.DataFrame([
        {"Model": model["name"], "Value": model[metric],
         "Selected": model["key"] == selected_key}
        for model in models
    ])
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, size=26)
        .encode(
            x=alt.X("Value:Q", scale=alt.Scale(domain=[0, 1]), title=title,
                    axis=alt.Axis(format="%" if metric == "accuracy" else ".2f")),
            y=alt.Y("Model:N", sort=frame.sort_values("Value", ascending=False)["Model"].tolist(),
                    title=None),
            color=alt.Color(
                "Selected:N",
                scale=alt.Scale(domain=[True, False], range=[GREEN, GREEN_LIGHT]),
                legend=None,
            ),
            tooltip=["Model", alt.Tooltip("Value:Q", format=".3f")],
        )
        .properties(height=170)
    )




def show_evaluation(results):
    st.subheader("Held-out test performance")
    if results is None:
        st.info("The comparison table, learning curves, and confusion matrices will appear after training.")
        return
    models = results["models"]
    selected = selected_entry(results)
    st.caption(
        "All models share the same lesion-level split (seed 342). Checkpoints were selected "
        "on validation macro F1; the test set below was evaluated once per model after selection. "
        "Macro metrics give every class equal weight."
    )
    accuracy, f1, recall, images = st.columns(4)
    accuracy.metric("Selected model accuracy", f"{selected['accuracy']:.1%}",
                    help=f"{selected['name']} on the held-out test set")
    f1.metric("Selected model macro F1", f"{selected['macro_f1']:.3f}")
    recall.metric("Selected model macro recall", f"{selected['macro_recall']:.3f}")
    images.metric("Test images", f"{results['split']['test']['images']:,}",
                  help=f"{results['split']['test']['lesions']:,} distinct lesions")

    frame = pd.DataFrame([
        {
            "Model": model["name"] + (" ★" if model["key"] == selected["key"] else ""),
            "Type": MODEL_INFO[model["key"]]["kind"],
            "Input": f"{entry_image_size(results, model)}×{entry_image_size(results, model)}",
            "Accuracy": model["accuracy"],
            "Macro precision": model["macro_precision"],
            "Macro recall": model["macro_recall"],
            "Macro F1": model["macro_f1"],
            "Validation macro F1": model["validation_macro_f1"],
            "Test loss": model["test_loss"],
            "Best epoch": model["best_epoch"],
            "Parameters": model["parameters"],
        }
        for model in models
    ])
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            **{column: st.column_config.NumberColumn(format="%.3f")
               for column in ["Macro precision", "Macro recall", "Macro F1",
                              "Validation macro F1", "Test loss"]},
            "Accuracy": st.column_config.NumberColumn(format="percent"),
            "Parameters": st.column_config.NumberColumn(format="localized"),
        },
    )
    st.caption("★ = checkpoint used for prediction in this demo, chosen by validation macro F1 "
               "before test evaluation. Training times and full histories are in artifacts/results.json.")

    chart_left, chart_right = st.columns(2, gap="medium")
    with chart_left:
        st.markdown("**Test accuracy by model**")
        st.altair_chart(comparison_chart(models, "accuracy", "Accuracy", selected["key"]))
    with chart_right:
        st.markdown("**Test macro F1 by model**")
        st.altair_chart(comparison_chart(models, "macro_f1", "Macro F1", selected["key"]))

    choice = st.selectbox(
        "Inspect a model", [model["key"] for model in models],
        index=[model["key"] for model in models].index(selected["key"]),
        format_func=lambda key: MODEL_INFO[key]["name"],
    )
    model = next(model for model in models if model["key"] == choice)
    st.caption(
        f"{MODEL_INFO[choice]['kind']} · best checkpoint at epoch {model['best_epoch']} · "
        f"validation macro F1 {model['validation_macro_f1']:.3f} · "
        f"test accuracy {model['accuracy']:.1%} · test macro F1 {model['macro_f1']:.3f}"
    )
    curves, matrix = st.columns([1.55, 1], gap="medium")
    for column, filename, caption in [
        (curves, "learning_curves.png", "Training and validation learning curves"),
        (matrix, "confusion_matrix.png", "Test confusion matrix (image counts)"),
    ]:
        path = ARTIFACTS / choice / filename
        if path.is_file():
            column.image(str(path), caption=caption, width="stretch")
    with st.expander("Per-class test metrics"):
        per_class = pd.DataFrame.from_dict(model["per_class"], orient="index").rename_axis("Class")
        per_class.insert(0, "Lesion type", [CLASSES[code] for code in per_class.index])
        per_class["support"] = per_class["support"].astype(int)
        st.dataframe(per_class.round(3))


def show_method(results):
    st.subheader("Dataset and experiment design")
    st.markdown(
        f"[HAM10000]({DATASET_URL}) contains 10,015 dermoscopic images across seven lesion "
        "types. The input is the image; the target is the metadata diagnosis code. "
        f"[Dataset paper]({PAPER_URL}) · Educational use under CC BY-NC 4.0."
    )
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("#### Lesion classes")
        st.dataframe(
            pd.DataFrame(CLASSES.items(), columns=["Code", "Lesion type"]), hide_index=True
        )
        st.markdown("#### Split design")
        st.markdown(
            "The split is stratified by class at the **lesion level**, targeting 70% training, "
            "15% validation, and 15% testing (seed 342). Every image of a lesion stays in one "
            "partition, so near-duplicate views cannot leak between training and evaluation. "
            "The same recorded split (`artifacts/splits.csv`) is used for every model, and "
            "checkpoints are selected by validation macro F1 before the single test evaluation."
        )
    with right:
        st.markdown("#### Three custom CNNs (from scratch)")
        st.markdown(
            "Each custom model learns from randomly initialized weights at 96×96 input. The "
            "shared architecture has four convolutional blocks (24/48/96/128 filters), batch "
            "normalization, global average pooling, a 96-unit dense layer, and seven softmax "
            "outputs.\n\n"
            "1. **Baseline CNN** — reference configuration\n"
            "2. **CNN + augmentation** — flips, rotation, and zoom\n"
            "3. **CNN + augmentation + dropout** — same augmentation plus 35% dropout"
        )
        st.markdown("#### Production model (transfer learning)")
        st.markdown(
            "The demo's production model is **not** trained from scratch. It uses an "
            "**EfficientNetV2B0 backbone pretrained on ImageNet**, fine-tuned on HAM10000 at "
            "192×192 input: first the new classification head is trained with the backbone "
            "frozen, then the top backbone blocks are fine-tuned at a low learning rate with "
            "batch normalization kept frozen. Training uses stronger augmentation (flips, "
            "rotation, zoom, translation, contrast, brightness), square-root inverse-frequency "
            "class weights for the imbalanced labels, label smoothing, and early stopping on "
            "validation macro F1. Inference averages the image with its horizontal and "
            "vertical flips (test-time augmentation); the reported production-model metrics "
            "use exactly the same flip-averaged inference. See `train_production.py` for "
            "the reproducible recipe."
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
                        range=[GREEN, GREEN_LIGHT, AMBER],
                    ),
                ),
                tooltip=["Class", "Partition", "Images"],
            ).properties(height=245),
        )
    st.markdown("#### Limitations")
    st.markdown(
        "HAM10000 is heavily imbalanced (melanocytic nevi dominate) and comes from specific "
        "acquisition settings, so performance may not transfer to other cameras, clinics, or "
        "skin tones. Scores are uncalibrated, results describe one split and seed, and no model "
        "here has been clinically validated. This is an educational demonstration only."
    )


style = (ROOT / "lesionlab/style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
results = read_results()
if results:
    entry = selected_entry(results)
    hero_stats = (
        f'<div class="hero-stats">'
        f'<span><strong>{entry["accuracy"]:.1%}</strong> test accuracy</span>'
        f'<span><strong>{entry["macro_f1"]:.3f}</strong> test macro F1</span>'
        f'<span><strong>{results["split"]["test"]["images"]:,}</strong> held-out test images</span>'
        f'<span><strong>{len(results["models"])}</strong> models compared</span>'
        f"</div>"
    )
    hero_model = (
        f'<p class="hero-model">Demo model: {entry["name"]} — '
        f'{MODEL_INFO[entry["key"]]["kind"]}</p>'
    )
else:
    hero_stats = ""
    hero_model = ""
st.markdown(
    f"""
    <section class="project-hero">
      <p class="hero-kicker">CSC-342(L) · Artificial Neural Networks &amp; Deep Learning</p>
      <h1>Skin Lesion Image Classification</h1>
      <p class="project-description">Classify dermoscopic images into seven HAM10000 lesion
      types, compare three custom CNNs trained from scratch with a fine-tuned
      EfficientNetV2B0 transfer-learning model, and inspect the measured held-out results.</p>
      {hero_model}
      {hero_stats}
    </section>
    <div class="disclaimer"><strong>Educational demonstration only.</strong>
    Do not use model predictions for medical decisions. If you are concerned about a skin
    lesion, consult a qualified clinician.</div>
    """,
    unsafe_allow_html=True,
)
classifier, evaluation, method = st.tabs(
    ["Classify image", "Model comparison", "Dataset & method"]
)
with classifier:
    show_classifier(results)
with evaluation:
    show_evaluation(results)
with method:
    show_method(results)
st.markdown(
    '<footer class="project-footer">Rahid · 15336 · City University of Science &amp; '
    'Information Technology · Dataset: HAM10000 (Tschandl et al., 2018), CC BY-NC 4.0</footer>',
    unsafe_allow_html=True,
)

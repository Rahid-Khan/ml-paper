"""Skin Lesion Image Classification — TL-02 Streamlit app.

Three-way comparison on HAM10000: a custom CNN trained from scratch,
VGG16 frozen feature extraction, and VGG16 fine-tuning (block 5, low
learning rate). The deployed prediction model is the fine-tuned VGG16,
shipped as a dynamic-range-quantized TFLite artifact and evaluated with
the same flip test-time augmentation used here.

Educational demonstration only — not for medical decisions.
"""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import threading

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from lesionlab.architecture import architecture_html
from lesionlab.config import (
    CLASSES, CLASS_CODES, DATASET_URL, DEPLOYED_MODEL, GITHUB_URL, LIVE_URL,
    MODEL_INFO, PAPER_URL,
)
from lesionlab.images import read_upload, resize_square, vgg16_preprocess

ROOT = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("LESIONLAB_ARTIFACTS", ROOT / "artifacts")).resolve()
MODEL_PATH = ARTIFACTS / MODEL_INFO[DEPLOYED_MODEL]["artifact"]
IMAGE_SIZE = MODEL_INFO[DEPLOYED_MODEL]["image_size"]
_LOCK = threading.Lock()

st.set_page_config(
    page_title="Skin Lesion Image Classification · TL-02",
    layout="wide",
)


# --------------------------------------------------------------------------
# Results + model
# --------------------------------------------------------------------------

def read_results():
    path = ARTIFACTS / "results.json"
    if not path.is_file():
        return None
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if tuple(results["classes"]) != CLASS_CODES:
            raise ValueError("Incompatible class order.")
        if [m["key"] for m in results["models"]] != list(MODEL_INFO):
            raise ValueError("Expected the TL-02 three-model comparison.")
        return results
    except (OSError, ValueError, KeyError, TypeError):
        st.error("The training results could not be read. Check the experiment artifacts.")
        return None


@st.cache_resource
def load_interpreter(path: str, modified_ns: int):
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(
        model_path=path, num_threads=4, experimental_preserve_all_tensors=True
    )
    interpreter.allocate_tensors()
    return interpreter


def _invoke(interpreter, batch_float32):
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    interpreter.resize_tensor_input(input_detail["index"], batch_float32.shape)
    interpreter.allocate_tensors()
    interpreter.set_tensor(input_detail["index"], batch_float32)
    interpreter.invoke()
    return interpreter.get_tensor(output_detail["index"]).copy()


def _feature_map_images(interpreter):
    """Top-4 real feature maps per VGG16 block from the last single invoke."""
    wanted = {
        "block1": (80, 80, 64), "block2": (40, 40, 128), "block3": (20, 20, 256),
        "block4": (10, 10, 512), "block5": (5, 5, 512),
    }
    details = interpreter.get_tensor_details()
    maps = {}
    for block, shape in wanted.items():
        candidates = [
            d for d in details
            if tuple(d["shape"][1:]) == shape and "pool" in d["name"].lower()
        ] or [d for d in details if tuple(d["shape"][1:]) == shape]
        if not candidates:
            continue
        try:
            tensor = interpreter.get_tensor(candidates[-1]["index"])[0]
        except (ValueError, RuntimeError):
            continue
        if tensor.ndim != 3 or not np.isfinite(tensor).all():
            continue
        strength = tensor.reshape(-1, tensor.shape[2]).mean(axis=0)
        top_channels = np.argsort(strength)[::-1][:4]
        images = []
        for channel in top_channels:
            plane = tensor[:, :, channel].astype(np.float32)
            low, high = np.percentile(plane, [2, 98])
            scaled = np.clip((plane - low) / max(high - low, 1e-6), 0, 1)
            # White -> grey -> black with a green tint at the strongest response.
            rgb = np.stack([
                255 - 200 * scaled,
                255 - 150 * scaled,
                255 - 200 * scaled,
            ], axis=-1).astype(np.uint8)
            buffer = BytesIO()
            Image.fromarray(rgb).resize((112, 112), Image.NEAREST).save(buffer, "PNG")
            images.append("data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
        if images:
            maps[block] = images
    return maps


@st.cache_data(show_spinner=False)
def classify(image_bytes: bytes):
    """Flip-TTA prediction + real feature maps for one image (cached)."""
    image = read_upload(image_bytes)
    pixels = resize_square(image, IMAGE_SIZE)
    views = np.stack([pixels, pixels[:, ::-1], pixels[::-1], pixels[::-1, ::-1]])
    interpreter = load_interpreter(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    with _LOCK:
        scores = _invoke(interpreter, vgg16_preprocess(views)).mean(axis=0)
        # Single-image invoke so intermediate tensors hold this image's maps.
        _invoke(interpreter, vgg16_preprocess(pixels[None, ...]))
        maps = _feature_map_images(interpreter)
    if scores.shape != (len(CLASS_CODES),) or not np.isfinite(scores).all():
        raise ValueError("Unexpected model scores.")
    return scores, maps


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------

def section_header(kicker, title, description=""):
    st.markdown(
        f'<div class="section"><p class="section-kicker">{kicker}</p>'
        f"<h2>{title}</h2>"
        + (f'<p class="section-desc">{description}</p>' if description else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def score_rows_html(scores):
    order = np.argsort(scores)[::-1]
    rows = []
    for rank, index in enumerate(order):
        code = CLASS_CODES[index]
        rows.append(
            f'<div class="score-row{" top" if rank == 0 else ""}">'
            f'<span class="name">{CLASSES[code]} <small>({code})</small></span>'
            f'<span class="score-bar"><span style="width:{scores[index] * 100:.1f}%"></span></span>'
            f'<span class="score-val">{scores[index]:.1%}</span></div>'
        )
    return '<div class="score-rows">' + "".join(rows) + "</div>"


def show_classifier(results):
    section_header(
        "01 · Classify",
        "Classify a dermoscopic image",
        "Prediction by the fine-tuned VGG16 model (block 5 fine-tuned on HAM10000), "
        "averaged over the image and its flips. Upload your own JPEG/PNG or try a "
        "held-out dataset example.",
    )
    left, right = st.columns([1, 1], gap="large")
    image_bytes = None
    reference_code = None
    with left:
        examples = [
            code for code in CLASS_CODES
            if results and code in results.get("demo_images", {})
            and (ARTIFACTS / "examples" / f"{code}.jpg").is_file()
        ]
        source = st.radio(
            "Image source",
            ["Try a dataset example", "Upload an image"] if examples else ["Upload an image"],
            horizontal=True,
        )
        if source == "Try a dataset example":
            reference_code = st.selectbox(
                "Example reference label", examples,
                index=examples.index("nv") if "nv" in examples else 0,
                format_func=lambda code: f"{CLASSES[code]} ({code})",
            )
            try:
                image_bytes = (ARTIFACTS / "examples" / f"{reference_code}.jpg").read_bytes()
                caption = f"HAM10000 held-out example · {results['demo_images'][reference_code]}"
            except OSError:
                st.error("This dataset example could not be read.")
                caption = ""
        else:
            st.caption("JPEG or PNG up to 12 MB. Choose an image you have permission to use.")
            uploaded = st.file_uploader(
                "Dermoscopic image", type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
            )
            caption = "Uploaded image"
            if uploaded is not None:
                image_bytes = uploaded.getvalue()
        image = None
        if image_bytes is not None:
            try:
                image = read_upload(image_bytes)
            except ValueError as error:
                st.error(str(error))
                image_bytes = None
        if image is not None:
            preview = image.copy()
            preview.thumbnail((640, 460))
            st.image(preview, caption=caption)
    scores, maps = None, {}
    with right:
        if results is None or not MODEL_PATH.is_file():
            st.info("The deployed model artifact is missing. Check artifacts/vgg16_finetuned/.")
            return maps
        if image_bytes is None:
            st.info("Choose an image to see its predicted class and all seven model scores.")
            return maps
        try:
            with st.spinner("Classifying image…"):
                scores, maps = classify(image_bytes)
        except (ValueError, RuntimeError, OSError, ImportError):
            st.error("The model could not process this image. Check the model artifact and runtime.")
            return maps
        top = int(np.argmax(scores))
        st.markdown(
            '<div class="prediction-card"><p class="prediction-label">Predicted lesion type</p>'
            f'<p class="prediction-name">{CLASSES[CLASS_CODES[top]]}</p>'
            f'<p class="prediction-score">Top model score <strong>{scores[top]:.1%}</strong>'
            f' · class code {CLASS_CODES[top]} · fine-tuned VGG16</p></div>',
            unsafe_allow_html=True,
        )
        if reference_code is not None:
            if CLASS_CODES[top] == reference_code:
                st.markdown(
                    f'<p class="match-note"><span class="ok">Matches</span> the example\'s '
                    f"reference label ({reference_code}).</p>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<p class="match-note">Differs from the example\'s reference label '
                    f"({reference_code}: {CLASSES[reference_code]}). One example is not a "
                    "performance measure — see the held-out comparison below.</p>",
                    unsafe_allow_html=True,
                )
        st.markdown("**All seven class scores**")
        st.markdown(score_rows_html(scores), unsafe_allow_html=True)
        st.markdown(
            '<p class="caption-note">Scores are uncalibrated model outputs for the '
            "HAM10000 classes, not probabilities of disease.</p>",
            unsafe_allow_html=True,
        )
    return maps


def show_architecture(maps):
    section_header(
        "02 · Architecture",
        "Inside the fine-tuned VGG16",
        "Animated forward propagation through the deployed model. Blocks 1–4 keep "
        "their ImageNet weights; block 5 (★) was fine-tuned on HAM10000 at a low "
        "learning rate. Click any block to expand how it works.",
    )
    components.html(architecture_html(maps, maps_are_real=bool(maps)), height=690)


def _fmt_time(seconds):
    if seconds < 120:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.1f} min"


def show_comparison(results):
    section_header(
        "03 · Results",
        "Three-way comparison",
        "Same lesion-level split for every model (70% train / 15% validation / 15% test, "
        "seed 342). Checkpoints selected on validation macro F1; the test set was "
        "evaluated once per final model. Macro metrics give every class equal weight.",
    )
    if results is None:
        st.info("Results will appear after training produces artifacts/results.json.")
        return
    models = results["models"]
    best = {
        metric: max(m[metric] for m in models)
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    }
    lowest_loss = min(m["test_loss"] for m in models)

    def cell(model, metric, text):
        cls = ' class="best"' if model[metric] == best[metric] else ""
        return f"<td{cls}>{text}</td>"

    rows = []
    for model in models:
        deployed = model["key"] == DEPLOYED_MODEL
        loss_cls = ' class="best"' if model["test_loss"] == lowest_loss else ""
        rows.append(
            f'<tr class="{"deployed" if deployed else ""}">'
            f"<td>{model['name']}{' · deployed' if deployed else ''}"
            f"<small>{MODEL_INFO[model['key']]['kind']} · "
            f"{MODEL_INFO[model['key']]['image_size']}×{MODEL_INFO[model['key']]['image_size']} input</small></td>"
            f"<td{loss_cls}>{model['test_loss']:.3f}</td>"
            f"<td>{_fmt_time(model['training_seconds'])}</td>"
            + cell(model, "accuracy", f"{model['accuracy']:.1%}")
            + cell(model, "macro_precision", f"{model['macro_precision']:.3f}")
            + cell(model, "macro_recall", f"{model['macro_recall']:.3f}")
            + cell(model, "macro_f1", f"{model['macro_f1']:.3f}")
            + "</tr>"
        )
    st.markdown(
        '<div class="table-wrap"><table class="compare-table"><thead><tr>'
        "<th>Model</th><th>Test loss</th><th>Training time</th><th>Accuracy</th>"
        "<th>Macro precision</th><th>Macro recall</th><th>Macro F1</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        '<p class="caption-note">Held-out test set: 1,482 images. Green marks the best '
        "value in each column. VGG16 training times cover head training (frozen) and "
        "block-5 fine-tuning; they exclude ImageNet pretraining and the one-time "
        "cached feature extraction shared by both VGG16 models. VGG16 test metrics are "
        "measured on the shipped quantized TFLite artifacts with flip test-time "
        "augmentation, exactly as this app predicts.</p>",
        unsafe_allow_html=True,
    )

    bar_groups = []
    for metric, title, fmt in (
        ("accuracy", "Test accuracy", "{:.1%}"),
        ("macro_f1", "Test macro F1", "{:.3f}"),
    ):
        bar_rows = "".join(
            f'<div class="bar-row"><span>{m["name"]}</span>'
            f'<span class="bar-track"><span class="bar-fill'
            f'{" deployed" if m["key"] == DEPLOYED_MODEL else ""}" '
            f'style="width:{m[metric] * 100:.1f}%"></span></span>'
            f'<span class="bar-val">{fmt.format(m[metric])}</span></div>'
            for m in models
        )
        bar_groups.append(f'<div class="bar-group"><h4>{title}</h4>{bar_rows}</div>')
    st.markdown('<div class="bar-compare">' + "".join(bar_groups) + "</div>",
                unsafe_allow_html=True)

    choice = st.selectbox(
        "Inspect a model", [m["key"] for m in models],
        index=[m["key"] for m in models].index(DEPLOYED_MODEL),
        format_func=lambda key: MODEL_INFO[key]["name"],
    )
    model = next(m for m in models if m["key"] == choice)
    st.caption(
        f"Best checkpoint · epoch {model['best_epoch']} · validation macro F1 "
        f"{model['validation_macro_f1']:.3f} · test accuracy {model['accuracy']:.1%} · "
        f"test macro F1 {model['macro_f1']:.3f} · {model['parameters']:,} parameters"
    )
    curves, matrix = st.columns([1.55, 1], gap="medium")
    for column, filename, caption in (
        (curves, "learning_curves.png", "Training and validation learning curves"),
        (matrix, "confusion_matrix.png", "Test confusion matrix (image counts)"),
    ):
        path = ARTIFACTS / choice / filename
        if path.is_file():
            column.image(str(path), caption=caption, width="stretch")
    with st.expander("Per-class test metrics"):
        per_class = pd.DataFrame.from_dict(model["per_class"], orient="index").rename_axis("Class")
        per_class.insert(0, "Lesion type", [CLASSES[code] for code in per_class.index])
        per_class["support"] = per_class["support"].astype(int)
        st.dataframe(per_class.round(3))


def show_method(results):
    section_header(
        "04 · Dataset & method",
        "Dataset and method",
        f"HAM10000: 10,015 dermoscopic images, seven lesion types "
        f"([Kaggle]({DATASET_URL}) · [dataset paper]({PAPER_URL}), CC BY-NC 4.0). "
        "Input is the image; target is the diagnosis code.",
    )
    cards = [
        ("Lesion-level split",
         "70% train (7,036) / 15% validation (1,497) / 15% test (1,482), stratified "
         "by class at the lesion level (seed 342), so repeated views of one lesion "
         "never leak across partitions. The test set stayed untouched during tuning."),
        ("Preprocessing & augmentation",
         "VGG16 models resize to 160 × 160 with standard VGG16 preprocessing "
         "(BGR + ImageNet means). Training adds one augmented copy per image — "
         "flips, ±30° rotation, zoom crop, brightness/contrast/colour jitter — "
         "plus class weights and label smoothing for the imbalanced labels."),
        ("Frozen vs fine-tuned",
         "Frozen: the full ImageNet VGG16 backbone is fixed and only a new head "
         "(global pooling → dense → dropout → softmax) learns. Fine-tuned: block 5 "
         "is unfrozen and trained at a low learning rate (2 × 10⁻⁵) so high-level "
         "features adapt to lesions while early features are preserved."),
        ("Custom CNN baseline",
         "A four-block CNN (24/48/96/128 filters, batch normalization, global "
         "pooling, 96-unit head) trained from random weights at 96 × 96 — the "
         "from-scratch reference the transfer-learning models must beat."),
    ]
    st.markdown(
        '<div class="method-grid">'
        + "".join(
            f'<div class="method-card"><h4>{title}</h4><p>{body}</p></div>'
            for title, body in cards
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="class-chips">'
        + "".join(
            f"<span><strong>{code}</strong> · {name}</span>" for code, name in CLASSES.items()
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    if results:
        split = results["split"]
        st.markdown(
            '<p class="caption-note" style="margin-top:1rem">Split sizes — '
            + " · ".join(
                f"{name}: {split[name]['images']:,} images / {split[name]['lesions']:,} lesions"
                for name in ("train", "validation", "test")
            )
            + ". HAM10000 is heavily imbalanced (melanocytic nevi dominate) and comes "
            "from specific acquisition settings, so performance may not transfer to "
            "other cameras, clinics, or skin tones. No model here is clinically "
            "validated.</p>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

style = (ROOT / "lesionlab/style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
results = read_results()
deployed = None
if results:
    deployed = next(m for m in results["models"] if m["key"] == DEPLOYED_MODEL)
hero_stats = ""
if deployed:
    hero_stats = (
        '<div class="hero-meta">'
        f"<span><strong>{deployed['accuracy']:.1%}</strong> test accuracy</span>"
        f"<span><strong>{deployed['macro_f1']:.3f}</strong> test macro F1</span>"
        f"<span><strong>{results['split']['test']['images']:,}</strong> held-out test images</span>"
        "<span><strong>3</strong> models compared</span>"
        '<span><span class="live-dot"></span>Live demo</span>'
        "</div>"
    )
st.markdown(
    f"""
    <section class="hero">
      <p class="hero-kicker">CSC-342(L) · Artificial Neural Networks &amp; Deep Learning · TL-02</p>
      <h1>Skin Lesion Image Classification</h1>
      <p class="hero-desc">Transfer learning with VGG16 on HAM10000: frozen feature
      extraction and low-learning-rate fine-tuning, compared against a custom CNN
      trained from scratch. The live prediction model is the fine-tuned VGG16.</p>
      {hero_stats}
    </section>
    <div class="disclaimer"><strong>Educational demonstration only.</strong>
    Do not use model predictions for medical decisions. If you are concerned about a
    skin lesion, consult a qualified clinician.</div>
    """,
    unsafe_allow_html=True,
)
maps = show_classifier(results)
show_architecture(maps)
show_comparison(results)
show_method(results)
st.markdown(
    '<footer class="project-footer">Rahid · 15336 · City University of Science &amp; '
    'Information Technology · CSC-342(L) Final Term Project TL-02<br>'
    f'<a href="{GITHUB_URL}">GitHub repository</a> · '
    f'<a href="{LIVE_URL}">Live app</a> · '
    'Dataset: HAM10000 (Tschandl et al., 2018), CC BY-NC 4.0</footer>',
    unsafe_allow_html=True,
)

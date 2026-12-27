"""Skin Lesion Image Classification — TL-02 Streamlit app.

Single-model product UI: the live prediction model is the fine-tuned
VGG16 (block 5 fine-tuned at a low learning rate on HAM10000), shipped
as a dynamic-range-quantized TFLite artifact and evaluated with the
same flip test-time augmentation used here.

Educational demonstration only — not for medical decisions.
"""

import base64
from io import BytesIO
import json
import os
from pathlib import Path
import threading

import numpy as np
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
    """Load experiment results and return (results, deployed model entry)."""
    path = ARTIFACTS / "results.json"
    if not path.is_file():
        return None, None
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if tuple(results["classes"]) != CLASS_CODES:
            raise ValueError("Incompatible class order.")
        deployed = next(m for m in results["models"] if m["key"] == DEPLOYED_MODEL)
        return results, deployed
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        st.error("The training results could not be read. Check the experiment artifacts.")
        return None, None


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
    """Flip-TTA prediction + per-view scores + real feature maps (cached).

    Four views are averaged: the original image, its horizontal flip,
    its vertical flip, and both flips — the same test-time augmentation
    the held-out test metrics were measured with.
    """
    image = read_upload(image_bytes)
    pixels = resize_square(image, IMAGE_SIZE)
    views = np.stack([pixels, pixels[:, ::-1], pixels[::-1], pixels[::-1, ::-1]])
    interpreter = load_interpreter(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    with _LOCK:
        view_scores = _invoke(interpreter, vgg16_preprocess(views))
        scores = view_scores.mean(axis=0)
        # Single-image invoke so intermediate tensors hold this image's maps.
        _invoke(interpreter, vgg16_preprocess(pixels[None, ...]))
        maps = _feature_map_images(interpreter)
    if scores.shape != (len(CLASS_CODES),) or not np.isfinite(scores).all():
        raise ValueError("Unexpected model scores.")
    return scores, view_scores, maps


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


def score_rows_html(scores, limit=None):
    order = np.argsort(scores)[::-1]
    if limit:
        order = order[:limit]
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
        "01 · Try the model",
        "Try the model",
        "Choose a held-out dataset example or upload a dermoscopic image. "
        "The fine-tuned VGG16 predicts one of seven lesion types; the score "
        "shown is the average of the image and its flipped views.",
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
        options = ["Dataset example", "Upload image"] if examples else ["Upload image"]
        source = st.segmented_control(
            "Image source", options, default=options[0],
            label_visibility="collapsed",
        ) or options[0]
        if source == "Dataset example":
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
            st.caption(
                "One held-out example per class. Two of the seven are "
                "misclassified — they are kept as honest failure cases."
            )
        else:
            uploaded = st.file_uploader(
                "Dermoscopic image", type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
            )
            st.caption(
                "JPEG or PNG up to 12 MB. Use a dermoscopic close-up with the "
                "lesion centred; avoid screenshots, text and rulers. Your image "
                "is processed for this prediction only."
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
    maps = {}
    with right:
        if results is None or not MODEL_PATH.is_file():
            st.info("The deployed model artifact is missing. Check artifacts/vgg16_finetuned/.")
            return maps
        if image_bytes is None:
            st.info("Choose an image to see its predicted class and all seven model scores.")
            return maps
        try:
            with st.spinner("Classifying image…"):
                scores, view_scores, maps = classify(image_bytes)
        except (ValueError, RuntimeError, OSError, ImportError):
            st.error("The model could not process this image. Check the model artifact and runtime.")
            return maps
        order = np.argsort(scores)[::-1]
        top, second = int(order[0]), int(order[1])
        st.markdown(
            '<div class="prediction-card"><p class="prediction-label">Predicted lesion type</p>'
            f'<p class="prediction-name">{CLASSES[CLASS_CODES[top]]}</p>'
            f'<p class="prediction-score">Top model score <strong>{scores[top]:.1%}</strong>'
            f' · class code {CLASS_CODES[top]} · fine-tuned VGG16</p></div>',
            unsafe_allow_html=True,
        )
        if scores[top] < 0.50 or scores[top] - scores[second] < 0.10:
            st.markdown(
                '<div class="uncertain-note"><strong>Uncertain result</strong> — '
                "the model is not confident. Do not rely on this prediction.</div>",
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
                    f'<p class="match-note"><span class="bad">Differs</span> from the '
                    f"example's reference label ({reference_code}: "
                    f"{CLASSES[reference_code]}). This is a known failure case — "
                    "see “Where it fails” below.</p>",
                    unsafe_allow_html=True,
                )
        st.markdown("**Top 3 scores**")
        st.markdown(score_rows_html(scores, limit=3), unsafe_allow_html=True)
        with st.expander("All seven scores"):
            st.markdown(score_rows_html(scores), unsafe_allow_html=True)
        flipped = view_scores[1:].mean(axis=0)
        st.markdown(
            '<p class="caption-note">Flip test-time augmentation, top class — '
            f"original {view_scores[0][top]:.1%} · flipped views "
            f"{flipped[top]:.1%} · averaged {scores[top]:.1%}.</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="result-disclaimer"><strong>Educational demonstration '
            "only — not a diagnosis.</strong> Scores are uncalibrated model "
            "outputs for the HAM10000 classes, not probabilities of disease.</div>",
            unsafe_allow_html=True,
        )
    return maps


def show_how_it_works():
    section_header(
        "02 · How the prediction is made",
        "How the prediction is made",
        "One forward pass through the fine-tuned VGG16. The image and its "
        "flipped views are scored and averaged (flip test-time augmentation) "
        "before the seven class scores are shown.",
    )
    steps = [
        ("1", "Image", "Dermoscopic image, lesion centred"),
        ("2", "Resize + preprocess", "160 × 160, BGR + ImageNet means"),
        ("3", "VGG16 blocks 1–4", "ImageNet features, weights frozen"),
        ("4", "Block 5 fine-tuned", "Adapted to HAM10000 lesions"),
        ("5", "Pooling + dense head", "512 → 256 → 7 class scores"),
    ]
    st.markdown(
        '<div class="steps">'
        + "".join(
            f'<div class="step-card"><span class="step-num">{num}</span>'
            f"<h4>{title}</h4><p>{body}</p></div>"
            for num, title, body in steps
        )
        + "</div>"
        '<p class="caption-note" style="margin-top:0.8rem">Flip test-time '
        "augmentation: the original image and its flipped views each run "
        "through steps 2–5, and their scores are averaged.</p>",
        unsafe_allow_html=True,
    )


def show_architecture(maps):
    section_header(
        "03 · Inside VGG16",
        "Inside the fine-tuned VGG16",
        "Animated forward propagation through the deployed model. Blocks 1–4 keep "
        "their ImageNet weights; block 5 (★) was fine-tuned on HAM10000 at a low "
        "learning rate. Click any block to expand how it works. Feature maps are "
        "activations, not proof of the decision.",
    )
    components.html(architecture_html(maps, maps_are_real=bool(maps)), height=560)


def show_performance(results, deployed):
    section_header(
        "04 · Performance",
        "Model performance",
        "Held-out test set: 1,482 images, lesion-level split (seed 342), "
        "checkpoint selected by validation macro F1. Accuracy is dominated by "
        "melanocytic nevi (988 test images), so macro F1 and per-class recall "
        "are the fairer summary.",
    )
    if results is None or deployed is None:
        st.info("Results will appear after training produces artifacts/results.json.")
        return
    stats = [
        ("Macro F1", f"{deployed['macro_f1']:.3f}"),
        ("Accuracy", f"{deployed['accuracy']:.1%}"),
        ("Test loss", f"{deployed['test_loss']:.3f}"),
        ("Test images", f"{results['split']['test']['images']:,}"),
        ("Best checkpoint", f"Epoch {deployed['best_epoch']}"),
        ("Parameters", f"{deployed['parameters']:,}"),
    ]
    st.markdown(
        '<div class="stat-grid">'
        + "".join(
            f'<div class="stat-card"><span>{label}</span><strong>{value}</strong></div>'
            for label, value in stats
        )
        + "</div>"
        '<p class="caption-note" style="margin:0.8rem 0 1.2rem">Metrics are '
        "measured on the shipped quantized TFLite artifact with flip test-time "
        "augmentation, exactly as this app predicts. Validation macro F1 "
        f"{deployed['validation_macro_f1']:.3f} selected the checkpoint; the "
        "test set was evaluated once.</p>",
        unsafe_allow_html=True,
    )
    curves, matrix = st.columns([1.55, 1], gap="medium")
    for column, filename, caption in (
        (curves, "learning_curves.png", "Training and validation learning curves"),
        (matrix, "confusion_matrix.png", "Test confusion matrix (image counts)"),
    ):
        path = ARTIFACTS / DEPLOYED_MODEL / filename
        if path.is_file():
            column.image(str(path), caption=caption, width="stretch")

    rows = []
    for code in CLASS_CODES:
        metrics = deployed["per_class"][code]
        rows.append(
            f"<tr><td><strong>{code}</strong><small>{CLASSES[code]}</small></td>"
            f"<td>{metrics['precision']:.3f}</td>"
            f"<td>{metrics['recall']:.3f}</td>"
            f"<td>{metrics['f1-score']:.3f}</td>"
            f"<td>{int(metrics['support']):,}</td></tr>"
        )
    st.markdown(
        "<h4>Per-class test metrics</h4>"
        '<div class="table-wrap"><table class="data-table"><thead><tr>'
        "<th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>",
        unsafe_allow_html=True,
    )
    per_class = deployed["per_class"]
    st.markdown(
        '<div class="fails-panel"><h4>Where it fails</h4><p>'
        f"Weakest recall: actinic keratoses {per_class['akiec']['recall']:.3f}, "
        f"dermatofibroma {per_class['df']['recall']:.3f} and melanoma "
        f"{per_class['mel']['recall']:.3f} — over half of test melanomas are "
        "missed, mostly confused with benign keratosis-like lesions and nevi. "
        "Two of the seven built-in examples (melanoma, actinic keratoses) are "
        "misclassified and kept as honest failure cases. Melanocytic nevi are "
        "988 of the 1,482 test images, so headline accuracy flatters the model."
        "</p></div>",
        unsafe_allow_html=True,
    )


def show_method(results):
    section_header(
        "05 · Dataset & method",
        "Dataset and method",
        "HAM10000: 10,015 dermoscopic images, seven lesion types "
        f'(<a href="{DATASET_URL}">Kaggle dataset</a> · '
        f'<a href="{PAPER_URL}">dataset paper</a>, CC BY-NC 4.0). '
        "Input is the image; target is the diagnosis code.",
    )
    cards = [
        ("Lesion-level split",
         "70% train (7,036) / 15% validation (1,497) / 15% test (1,482), "
         "stratified by class at the lesion level (seed 342), so repeated "
         "views of one lesion never leak across partitions. The test set "
         "stayed untouched during tuning."),
        ("Preprocessing & augmentation",
         "Images resize to 160 × 160 with standard VGG16 preprocessing "
         "(BGR + ImageNet means). Training adds one augmented copy per "
         "image — flips, ±30° rotation, zoom crop, brightness/contrast/"
         "colour jitter — plus class weights and label smoothing for the "
         "imbalanced labels."),
        ("Transfer learning: how VGG16 was adapted",
         "Blocks 1–4 keep their ImageNet weights. Block 5 and a new head "
         "(global pooling → dense 256 → dropout → softmax 7) were trained "
         "on HAM10000 at a low learning rate (2 × 10⁻⁵, cosine decay), so "
         "high-level features adapt to lesions while early features are "
         "preserved."),
        ("Limitations",
         "HAM10000 is imbalanced and acquisition-specific, so performance "
         "may not transfer to other cameras, clinics or skin tones. "
         "Melanoma recall is the main weakness and scores are "
         "uncalibrated. Results describe one split and seed; the model is "
         "not clinically validated."),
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
            + ".</p>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------

style = (ROOT / "lesionlab/style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
results, deployed = read_results()
hero_stats = ""
if deployed and results:
    hero_stats = (
        '<div class="hero-meta">'
        f"<span><strong>{deployed['macro_f1']:.3f}</strong> macro F1</span>"
        f"<span><strong>{deployed['accuracy']:.1%}</strong> accuracy</span>"
        f"<span><strong>{results['split']['test']['images']:,}</strong> test images</span>"
        "</div>"
    )
st.markdown(
    f"""
    <section class="hero">
      <p class="hero-kicker">CSC-342(L) · Artificial Neural Networks &amp; Deep Learning · TL-02</p>
      <h1>Skin Lesion Image Classification</h1>
      <p class="hero-desc">A fine-tuned VGG16 transfer-learning model that
      classifies dermoscopic images into seven HAM10000 lesion types.</p>
      <div class="hero-badges">
        <span class="badge badge-strong">VGG16 · fine-tuned</span>
        <span class="badge">HAM10000</span>
        <span class="badge">Educational demo</span>
      </div>
      {hero_stats}
    </section>
    """,
    unsafe_allow_html=True,
)
maps = show_classifier(results)
show_how_it_works()
show_architecture(maps)
show_performance(results, deployed)
show_method(results)
st.markdown(
    '<footer class="project-footer">'
    "<strong>Educational demonstration only — not a diagnosis.</strong> "
    "Do not use model predictions for medical decisions; consult a qualified "
    "clinician about any skin lesion.<br>"
    "Rahid · 15336 · City University of Science &amp; Information Technology · "
    "CSC-342(L) Final Term Project TL-02 · Fine-tuned VGG16 on HAM10000<br>"
    "Classes: " + " · ".join(f"{code} {name}" for code, name in CLASSES.items())
    + "<br>Lesion-level split (seed 342): train 7,036 · validation 1,497 · "
    f'test 1,482<br><a href="{GITHUB_URL}">GitHub repository</a> · '
    f'<a href="{LIVE_URL}">Live app</a> · '
    f'<a href="{DATASET_URL}">HAM10000 on Kaggle</a> · '
    f'<a href="{PAPER_URL}">Dataset paper</a> (Tschandl et al., 2018), '
    "CC BY-NC 4.0</footer>",
    unsafe_allow_html=True,
)

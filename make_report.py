"""Build the CSC-342(L) TL-02 submission PDF (20 required sections)."""

import argparse
from html import escape
import json
from pathlib import Path
from urllib.parse import urlparse

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from lesionlab.config import CLASS_CODES, CLASSES, DATASET_URL, GITHUB_URL, LIVE_URL, PAPER_URL

INK = colors.HexColor("#18181B")
SURFACE = colors.HexColor("#F4F4F5")
BORDER = colors.HexColor("#E4E4E7")
SUCCESS = colors.HexColor("#16A34A")
MUTED = colors.HexColor("#52525B")
WIDTH = 170 * mm


def build_report(args):
    data = json.loads((args.artifacts / "results.json").read_text(encoding="utf-8"))
    models = {m["key"]: m for m in data["models"]}
    custom, frozen, finetuned = models["baseline"], models["vgg16_frozen"], models["vgg16_finetuned"]
    ordered = [custom, frozen, finetuned]
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", fontSize=34,
                              leading=37, textColor=INK, spaceAfter=16))
    styles.add(ParagraphStyle("ReportKicker", fontName="Helvetica-Bold", fontSize=10,
                              leading=14, textColor=MUTED, spaceAfter=10))
    styles.add(ParagraphStyle("ReportHeading", fontName="Helvetica-Bold", fontSize=14.5,
                              leading=18, textColor=INK, spaceBefore=13, spaceAfter=5,
                              keepWithNext=True))
    styles.add(ParagraphStyle("ReportBody", fontName="Helvetica", fontSize=10.5,
                              leading=15.5, textColor=INK, spaceAfter=7))
    styles.add(ParagraphStyle("ReportCaption", fontName="Helvetica", fontSize=8.5,
                              leading=12, textColor=MUTED, spaceAfter=8))
    styles.add(ParagraphStyle("ReportCell", fontName="Helvetica", fontSize=8.5,
                              leading=11, textColor=INK))
    styles.add(ParagraphStyle("ReportTableHeading", parent=styles["ReportCell"],
                              fontName="Helvetica-Bold"))
    story = []
    section_no = [0]

    def paragraph(text, style="ReportBody"):
        story.append(Paragraph(text, styles[style]))

    def heading(text):
        section_no[0] += 1
        paragraph(f"{section_no[0]}. {text}", "ReportHeading")

    def table(rows, widths, header=True):
        formatted = [
            [Paragraph(escape(str(cell)),
                       styles["ReportTableHeading" if header and index == 0 else "ReportCell"])
             for cell in row]
            for index, row in enumerate(rows)
        ]
        item = Table(formatted, colWidths=[WIDTH * w for w in widths],
                     repeatRows=1 if header else 0, hAlign="LEFT")
        style = [
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, 0), (-1, 0), 1, INK),
            ("LINEBELOW", (0, 1), (-1, -2), 0.5, BORDER),
        ]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), SURFACE))
        item.setStyle(TableStyle(style))
        story.extend([item, Spacer(1, 8)])

    def picture(path, width, max_height, caption):
        if not Path(path).is_file():
            paragraph(f"[Figure pending: {escape(str(path))}]", "ReportCaption")
            return
        image = Image(str(path))
        scale = min(width / image.imageWidth, max_height / image.imageHeight)
        image.drawWidth = image.imageWidth * scale
        image.drawHeight = image.imageHeight * scale
        image.hAlign = "LEFT"
        story.append(image)
        paragraph(caption, "ReportCaption")

    def link(url):
        safe = escape(url, quote=True)
        return f'<link href="{safe}" color="#16A34A">{safe}</link>'

    def fmt_time(seconds):
        return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"

    # 1. Title page -------------------------------------------------------
    story.append(Spacer(1, 28 * mm))
    paragraph("CITY UNIVERSITY OF SCIENCE &amp; INFORMATION TECHNOLOGY", "ReportKicker")
    paragraph("Skin Lesion Image<br/>Classification", "ReportTitle")
    paragraph("Transfer learning with VGG16 — frozen feature extraction and "
              "fine-tuning — compared with a custom CNN on HAM10000")
    story.append(Spacer(1, 12 * mm))
    table([
        ["Course", "CSC-342(L) Artificial Neural Networks and Deep Learning"],
        ["Project allocation", "TL-02 — Skin Lesion Image Classification"],
        ["Student", "RAHID"],
        ["Registration number", "15336"],
        ["Instructor / Lab Engineer", "Muhammad Salman"],
        ["Presentation", "Wednesday, 30 December 2026"],
    ], [0.34, 0.66], header=False)
    paragraph("Educational demonstration only. Predictions are unsuitable for "
              "clinical decisions.", "ReportCaption")
    story.append(PageBreak())

    # 2. Abstract ---------------------------------------------------------
    heading("Abstract")
    paragraph(
        "This project classifies dermoscopic images into the seven HAM10000 lesion "
        "types and compares three models on one shared lesion-level split: a custom "
        "CNN trained from scratch, VGG16 transfer learning with a frozen ImageNet "
        "backbone (feature extraction), and VGG16 fine-tuning of block 5 at a low "
        f"learning rate. On the held-out test set of {data['split']['test']['images']:,} "
        f"images, the custom CNN reached {custom['accuracy']:.1%} accuracy and "
        f"{custom['macro_f1']:.3f} macro F1; frozen VGG16 reached "
        f"{frozen['accuracy']:.1%} and {frozen['macro_f1']:.3f}; fine-tuned VGG16 "
        f"reached {finetuned['accuracy']:.1%} and {finetuned['macro_f1']:.3f}. "
        "The fine-tuned model is deployed in a public Streamlit application where an "
        "evaluator can upload an image or run a dataset example and inspect the "
        "animated architecture, all seven class scores, and the full comparison."
    )

    # 3. Introduction -----------------------------------------------------
    heading("Introduction")
    paragraph(
        "Convolutional neural networks learn hierarchical image features — edges and "
        "textures in early layers, lesion structures in deeper layers. Training such "
        "a network from random weights needs large labelled datasets; transfer "
        "learning instead reuses features learned on a large source dataset "
        "(ImageNet) and adapts them to the target task. This project measures how "
        "much that reuse helps on a medical-image benchmark with only about ten "
        "thousand images and strongly imbalanced classes."
    )

    # 4. Problem statement ------------------------------------------------
    heading("Problem statement")
    paragraph(
        "Given one RGB dermoscopic image, predict its lesion type among seven "
        "HAM10000 classes (akiec, bcc, bkl, df, mel, nv, vasc) and report a score "
        "for every class. The system is an educational demonstration of transfer "
        "learning, not a diagnostic tool."
    )

    # 5. Objectives -------------------------------------------------------
    heading("Project objectives")
    paragraph(
        "(1) Build a reproducible HAM10000 pipeline with a leakage-safe lesion-level "
        "70/15/15 split. (2) Train a custom CNN from scratch as the baseline. "
        "(3) Train VGG16 frozen feature extraction and VGG16 fine-tuning with a low "
        "learning rate. (4) Compare all three models on the untouched test set using "
        "loss, training time, accuracy, precision, recall and F1-score. "
        "(5) Deploy the fine-tuned model in a public Streamlit app with the code, "
        "README, requirements and this report in a GitHub repository."
    )

    # 6. Dataset ----------------------------------------------------------
    heading("Dataset description and source")
    paragraph(
        f"HAM10000 contains {sum(p['images'] for p in data['split'].values()):,} "
        "dermoscopic images of pigmented skin lesions from the Medical University of "
        "Vienna and a Queensland practice, each labelled with one of seven diagnoses "
        f"and grouped by lesion identifier. Source: {link(DATASET_URL)} — "
        f"Tschandl, Rosendahl &amp; Kittler (2018), {link(PAPER_URL)} "
        "(CC BY-NC 4.0, educational use)."
    )
    picture(args.artifacts / "training_examples.png", WIDTH, 39 * mm,
            "Figure 1. One training image per class. Source: HAM10000, Tschandl et al. (2018).")
    split_names = ("train", "validation", "test")
    table(
        [["Partition", "Images", "Lesions"]]
        + [[name.title(), f"{data['split'][name]['images']:,}",
            f"{data['split'][name]['lesions']:,}"] for name in split_names],
        [0.50, 0.25, 0.25],
    )
    table(
        [["Class", "Lesion type", "Train", "Val.", "Test"]]
        + [[code, CLASSES[code],
            *(f"{data['split'][name]['classes'][code]:,}" for name in split_names)]
           for code in CLASS_CODES],
        [0.12, 0.49, 0.13, 0.13, 0.13],
    )
    paragraph(
        "The split is stratified by class at the lesion level (seed 342): every image "
        "of a lesion stays in one partition, so near-duplicate views cannot leak "
        "between training and evaluation. Melanocytic nevi (nv) dominate every "
        "partition, which is why macro-averaged metrics are reported alongside accuracy."
    )

    # 7. Preprocessing ----------------------------------------------------
    heading("Data preprocessing")
    paragraph(
        "Images are decoded as RGB and EXIF-oriented. The custom CNN resizes to "
        "96 × 96 with aspect-ratio-preserving padding and rescales pixels to [0, 1] "
        "inside the model. The VGG16 models resize directly to 160 × 160 and apply "
        "standard VGG16 preprocessing (RGB → BGR, ImageNet channel-mean subtraction), "
        "matching the pretrained weights; the app applies identical preprocessing to "
        "uploads. For VGG16 training, one augmented copy of each training image is "
        "added (horizontal/vertical flips, ±30° rotation, zoom crop, and "
        "brightness/contrast/colour jitter), giving 14,072 training samples. "
        "Class weights (inverse frequency to the power 0.75) and label smoothing "
        "(0.05) counter the label imbalance."
    )

    # 8. Architecture -----------------------------------------------------
    heading("Proposed model architecture")
    paragraph(
        "<b>Custom CNN (from scratch).</b> Four 3 × 3 convolutional blocks "
        "(24/48/96/128 filters, batch normalization, ReLU; stride 2 in the first "
        "convolution, max pooling after the first three blocks), global average "
        "pooling, a 96-unit dense layer and a 7-unit softmax output — "
        f"{custom['parameters']:,} parameters."
    )
    paragraph(
        "<b>VGG16 transfer learning.</b> The ImageNet-pretrained VGG16 backbone "
        "(13 convolutional layers in five blocks) feeds global average pooling and a "
        f"new head: Dense({finetuned['training']['dense_units']}, ReLU) → "
        f"Dropout({finetuned['training']['dropout']}) → Dense(7, softmax) — "
        f"{finetuned['parameters']:,} parameters in total. In the "
        "<b>frozen</b> model the whole backbone is fixed and only the head learns "
        f"({frozen['trainable_parameters']:,} trainable parameters). In the "
        "<b>fine-tuned</b> model, block5_conv1/2/3 are additionally unfrozen and "
        f"trained at a low learning rate ({finetuned['trainable_parameters']:,} "
        "trainable parameters), adapting the highest-level features to lesions "
        "while early generic features are preserved."
    )

    # 9. Implementation ---------------------------------------------------
    heading("Model implementation")
    paragraph(
        "Python with TensorFlow/Keras implements training (train.py for the custom "
        "CNN, train_vgg16.py for both VGG16 models) and Streamlit implements the "
        "deployed app (app.py), as required. Because VGG16 has no batch-normalization "
        "or other stateful layers, blocks 1–4 produce identical activations whether "
        "they run every epoch or once in advance; training therefore caches "
        "block4_pool activations and trains the frozen head and the fine-tuned "
        "block 5 on those cached features — mathematically the same training, "
        "feasible on CPU. The deployed VGG16 models ship as dynamic-range-quantized "
        "TFLite artifacts (about 15 MB each) so they fit GitHub and Streamlit Cloud "
        "limits; the app loads the actual fine-tuned artifact and predicts dynamically "
        "for every uploaded or example image, averaging the image with its flips "
        "(test-time augmentation)."
    )

    # 10. Training configuration ------------------------------------------
    heading("Training and configuration")
    paragraph(
        "Custom CNN: Adam, learning rate 0.001 with plateau reduction, categorical "
        "cross-entropy, batch size 64, up to 12 epochs at 96 × 96, square-root "
        "inverse-frequency class weights. Frozen VGG16: head trained with Adam at "
        "8 × 10⁻⁴ (plateau reduction, early stopping on validation macro F1); head "
        "width and dropout were selected on the validation set only. Fine-tuned "
        "VGG16: initialized from the frozen head, block 5 + head trained with Adam "
        "at 2 × 10⁻⁵ with cosine decay, batch size 32, up to 14 epochs, early "
        "stopping on validation macro F1. Every checkpoint was selected by "
        "validation macro F1 before any test evaluation; the test set was not used "
        "for tuning. All runs use seed 342."
    )

    # 11. Improvement techniques ------------------------------------------
    heading("Model improvement techniques")
    paragraph(
        "Transfer learning itself is the main improvement over the from-scratch "
        "baseline. Supporting techniques: data augmentation (flips, rotation, zoom, "
        "colour jitter), class weighting and label smoothing for imbalance, dropout "
        "in the classification head, low-learning-rate fine-tuning restricted to "
        "block 5, early stopping with best-checkpoint selection on validation macro "
        "F1, flip test-time augmentation at inference, and dynamic-range "
        "quantization for deployment. The quantization effect was measured: on the "
        "original (non-flipped) test images the fine-tuned Keras model scored "
        f"{finetuned['training']['keras_test_accuracy_no_tta']:.1%} accuracy / "
        f"{finetuned['training']['keras_test_macro_f1_no_tta']:.3f} macro F1 versus "
        f"{finetuned['training']['tflite_test_accuracy_no_tta']:.1%} for the shipped "
        "TFLite artifact, so the reported deployed metrics below are measured on the "
        "exact artifact the app runs."
    )
    story.append(PageBreak())

    # 12. Results ---------------------------------------------------------
    heading("Experimental results")
    paragraph(
        f"Held-out test set: {data['split']['test']['images']:,} images "
        f"({data['split']['test']['lesions']:,} lesions), evaluated once per final "
        "model. VGG16 metrics are from the shipped TFLite artifacts with flip "
        "test-time augmentation, exactly as the app predicts. Training time covers "
        "head training (frozen) and block-5 fine-tuning; it excludes ImageNet "
        "pretraining and the shared one-time feature extraction "
        f"({fmt_time(data.get('feature_extraction_seconds', 0))})."
    )
    table(
        [["Model", "Loss", "Train time", "Accuracy", "Macro P", "Macro R", "Macro F1"]]
        + [[m["name"], f"{m['test_loss']:.3f}", fmt_time(m["training_seconds"]),
            f"{m['accuracy']:.1%}", f"{m['macro_precision']:.3f}",
            f"{m['macro_recall']:.3f}", f"{m['macro_f1']:.3f}"] for m in ordered],
        [0.34, 0.10, 0.12, 0.12, 0.11, 0.11, 0.10],
    )
    for model in ordered:
        folder = args.artifacts / model["key"]
        paragraph(f"<b>{escape(model['name'])}</b> — best epoch {model['best_epoch']}, "
                  f"validation macro F1 {model['validation_macro_f1']:.3f}.")
        picture(folder / "learning_curves.png", WIDTH, 62 * mm,
                f"{model['name']}: training and validation curves.")
        picture(folder / "confusion_matrix.png", 112 * mm, 108 * mm,
                f"{model['name']}: test confusion matrix (image counts).")
        story.append(PageBreak())

    # 13. Comparison ------------------------------------------------------
    heading("Model comparison")
    paragraph(
        f"Frozen VGG16 improved test macro F1 over the custom CNN by "
        f"{frozen['macro_f1'] - custom['macro_f1']:+.3f} "
        f"({custom['macro_f1']:.3f} → {frozen['macro_f1']:.3f}) and accuracy by "
        f"{(frozen['accuracy'] - custom['accuracy']) * 100:+.1f} points, showing that "
        "ImageNet features transfer well to dermoscopy even without adaptation. "
        f"Fine-tuning block 5 changed macro F1 by a further "
        f"{finetuned['macro_f1'] - frozen['macro_f1']:+.3f} "
        f"({frozen['macro_f1']:.3f} → {finetuned['macro_f1']:.3f}) and accuracy by "
        f"{(finetuned['accuracy'] - frozen['accuracy']) * 100:+.1f} points. "
        "The fine-tuned model is therefore the deployed demo model, as required; "
        "its checkpoint was selected on validation macro F1 "
        f"({finetuned['validation_macro_f1']:.3f}, epoch {finetuned['best_epoch']}) "
        "before test evaluation. Differences describe one split and seed."
    )

    # 14. Metrics discussion ----------------------------------------------
    heading("Evaluation metrics and discussion")
    majority = max(CLASS_CODES, key=data["split"]["train"]["classes"].get)
    reference = data["split"]["test"]["classes"][majority] / data["split"]["test"]["images"]
    mel = finetuned["per_class"]["mel"]
    paragraph(
        "Accuracy is the share of correct predictions; macro precision/recall/F1 "
        "weight every class equally, which matters because always predicting the "
        f"majority class ({majority}) already gives {reference:.1%} accuracy but "
        "near-zero macro recall. Per-class results for the deployed fine-tuned "
        "model are below. The clinically most important weakness is melanoma "
        f"(mel): precision {mel['precision']:.3f}, recall {mel['recall']:.3f}, "
        f"F1 {mel['f1-score']:.3f} on {int(mel['support'])} test images — many "
        "melanomas are confused with benign keratosis-like lesions and nevi, which "
        "is exactly why this system is an educational demonstration only."
    )
    table(
        [["Class", "Lesion type", "Precision", "Recall", "F1", "Support"]]
        + [[code, CLASSES[code],
            f"{finetuned['per_class'][code]['precision']:.3f}",
            f"{finetuned['per_class'][code]['recall']:.3f}",
            f"{finetuned['per_class'][code]['f1-score']:.3f}",
            int(finetuned["per_class"][code]["support"])] for code in CLASS_CODES],
        [0.10, 0.42, 0.13, 0.12, 0.10, 0.13],
    )

    # 15. Screenshots -----------------------------------------------------
    heading("Streamlit application screenshots")
    paragraph(
        "The single-page app presents the classifier (upload or dataset example, "
        "prediction with all seven scores), an animated VGG16 architecture explorer "
        "with real feature maps for the current image and click-to-expand layer "
        "details, the three-way comparison, and the dataset/method summary."
    )
    if args.screenshot:
        for screenshot in args.screenshot:
            caption = screenshot.stem.replace("_", " ").replace("-", " ").capitalize()
            picture(screenshot, WIDTH, 95 * mm, f"Streamlit interface. {escape(caption)}.")
    else:
        paragraph("Screenshots are in the repository screenshots/ folder and the "
                  "live app linked below.", "ReportCaption")

    # 16-17. Links --------------------------------------------------------
    heading("GitHub repository link")
    paragraph(link(args.github_url or GITHUB_URL))
    heading("Live deployment link")
    paragraph(link(args.live_url or LIVE_URL))
    paragraph(
        "Streamlit Community Cloud (Python 3.12). Community Cloud apps sleep after "
        "inactivity; open the link and wake the app before a presentation, then run "
        "one sample prediction.", "ReportCaption")

    # 18. Conclusion ------------------------------------------------------
    heading("Conclusion")
    paragraph(
        "On identical held-out data, VGG16 transfer learning clearly outperformed a "
        f"custom CNN trained from scratch ({custom['accuracy']:.1%} → "
        f"{finetuned['accuracy']:.1%} accuracy, {custom['macro_f1']:.3f} → "
        f"{finetuned['macro_f1']:.3f} macro F1 for the fine-tuned model), with frozen "
        "feature extraction already capturing most of the gain and low-learning-rate "
        "fine-tuning adapting the deepest features to skin lesions. The complete "
        "workflow — lesion-level splitting, training, honest three-way evaluation, "
        "quantized deployment artifact, and a public Streamlit app — is reproducible "
        "from the repository."
    )

    # 19. Limitations -----------------------------------------------------
    heading("Limitations and future improvements")
    paragraph(
        "HAM10000 is imbalanced and comes from specific acquisition settings, so "
        "performance may not transfer to other cameras, clinics, or skin tones; "
        "melanoma recall remains the key weakness and scores are uncalibrated. "
        "Results describe one split and seed, input resolution (160 × 160) and "
        "augmentation were limited by CPU training, and the deployed artifact is "
        "quantized (effect measured and disclosed above). Future work: higher "
        "input resolution, repeated seeds with confidence intervals, calibration, "
        "external-site validation, and class-balanced sampling focused on melanoma."
    )

    # 20. References ------------------------------------------------------
    heading("References")
    paragraph(
        "Tschandl, P., Rosendahl, C., &amp; Kittler, H. (2018). The HAM10000 dataset, "
        f"a large collection of multi-source dermatoscopic images. Scientific Data 5, 180161. {link(PAPER_URL)}")
    paragraph(
        "Simonyan, K., &amp; Zisserman, A. (2015). Very deep convolutional networks "
        "for large-scale image recognition (VGG16). ICLR. "
        + link("https://arxiv.org/abs/1409.1556"))
    paragraph(
        f"Dataset: {link(DATASET_URL)}<br/>"
        f"TensorFlow / Keras: {link('https://www.tensorflow.org/guide/keras')}<br/>"
        f"Streamlit: {link('https://docs.streamlit.io/')}<br/>"
        f"scikit-learn: {link('https://scikit-learn.org/stable/')}")

    def footer(canvas, document):
        canvas.saveState()
        canvas.setTitle("Skin Lesion Image Classification — TL-02")
        canvas.setAuthor("RAHID (15336)")
        canvas.setStrokeColor(BORDER)
        canvas.line(20 * mm, 16 * mm, 190 * mm, 16 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(20 * mm, 11 * mm, "CSC-342(L)  |  TL-02  |  RAHID 15336")
        canvas.drawRightString(190 * mm, 11 * mm, str(document.page))
        canvas.restoreState()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(args.output), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=22 * mm,
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("output/pdf/Project_Report.pdf"))
    parser.add_argument("--screenshot", type=Path, action="append", default=[])
    parser.add_argument("--github-url", default=GITHUB_URL)
    parser.add_argument("--live-url", default=LIVE_URL)
    args = parser.parse_args()
    for url in (args.github_url, args.live_url):
        if url and (urlparse(url).scheme not in {"https", "http"} or not urlparse(url).netloc):
            parser.error("Use a complete HTTP or HTTPS URL for the repository and deployed app.")
    if any(not screenshot.is_file() for screenshot in args.screenshot):
        parser.error("One or more screenshot files do not exist.")
    if not (args.artifacts / "results.json").is_file():
        parser.error("Train the models before generating the report.")
    build_report(args)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

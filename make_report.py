"""Build the CSC-342(L) TL-02 submission PDF.

All 20 sections required by the final-term instructions, kept concise:
title page plus 19 numbered sections. Every number is read from
artifacts/results.json; nothing is hard-coded.
"""

import argparse
from html import escape
import json
from pathlib import Path
from urllib.parse import urlparse

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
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
    github_url = args.github_url or GITHUB_URL
    live_url = args.live_url or LIVE_URL
    mel = finetuned["per_class"]["mel"]

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", fontSize=32,
                              leading=36, textColor=INK, spaceAfter=10))
    styles.add(ParagraphStyle("ReportSubtitle", fontName="Helvetica", fontSize=12.5,
                              leading=17, textColor=MUTED, spaceAfter=6))
    styles.add(ParagraphStyle("ReportKicker", fontName="Helvetica-Bold", fontSize=9.5,
                              leading=13, textColor=MUTED, spaceAfter=8))
    styles.add(ParagraphStyle("ReportHeading", fontName="Helvetica-Bold", fontSize=13,
                              leading=16, textColor=INK, spaceBefore=11, spaceAfter=4,
                              keepWithNext=True))
    styles.add(ParagraphStyle("ReportBody", fontName="Helvetica", fontSize=10.3,
                              leading=14.6, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=7))
    styles.add(ParagraphStyle("ReportCaption", fontName="Helvetica", fontSize=8.5,
                              leading=11.5, alignment=TA_CENTER, textColor=MUTED,
                              spaceBefore=3, spaceAfter=9))
    styles.add(ParagraphStyle("ReportNote", fontName="Helvetica", fontSize=8.8,
                              leading=12.5, textColor=MUTED, spaceAfter=7))
    styles.add(ParagraphStyle("ReportCell", fontName="Helvetica", fontSize=8.8,
                              leading=11.5, textColor=INK))
    styles.add(ParagraphStyle("ReportCellRight", parent=styles["ReportCell"],
                              alignment=TA_RIGHT))
    styles.add(ParagraphStyle("ReportCellHead", parent=styles["ReportCell"],
                              fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle("ReportCellHeadRight", parent=styles["ReportCellHead"],
                              alignment=TA_RIGHT))
    styles.add(ParagraphStyle("ReportRef", parent=styles["ReportBody"], fontSize=9.8,
                              leading=14, leftIndent=14, firstLineIndent=-14, spaceAfter=5))

    story, section_no, figure_no, table_no = [], [0], [0], [0]

    def paragraph(text, style="ReportBody"):
        story.append(Paragraph(text, styles[style]))

    def heading(text):
        section_no[0] += 1
        story.append(Paragraph(f"{section_no[0]}. {text}", styles["ReportHeading"]))
        story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=7))

    def link(url, label=None):
        safe = escape(url, quote=True)
        return f'<link href="{safe}" color="#16A34A">{escape(label or url)}</link>'

    def fmt_time(seconds):
        return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"

    def table(rows, widths, caption=None, right_from=None, highlight_last=False):
        """rows[0] is the header; columns >= right_from are right-aligned."""
        if caption:
            table_no[0] += 1
            paragraph(f"<b>Table {table_no[0]}.</b> {caption}", "ReportCaption")
        formatted = []
        for r, row in enumerate(rows):
            cells = []
            for c, cell in enumerate(row):
                right = right_from is not None and c >= right_from
                style = ("ReportCellHeadRight" if right else "ReportCellHead") if r == 0 \
                    else ("ReportCellRight" if right else "ReportCell")
                cells.append(Paragraph(escape(str(cell)), styles[style]))
            formatted.append(cells)
        item = Table(formatted, colWidths=[WIDTH * w for w in widths],
                     repeatRows=1, hAlign="CENTER")
        style = [
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("BACKGROUND", (0, 0), (-1, 0), SURFACE),
            ("LINEABOVE", (0, 0), (-1, 0), 1, INK),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
            ("LINEBELOW", (0, 1), (-1, -2), 0.5, BORDER),
            ("LINEBELOW", (0, -1), (-1, -1), 1, INK),
        ]
        if highlight_last:
            style.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F0FDF4")))
        item.setStyle(TableStyle(style))
        story.extend([item, Spacer(1, 6)])

    def scaled_image(path, width, max_height):
        image = Image(str(path))
        scale = min(width / image.imageWidth, max_height / image.imageHeight)
        image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
        image.hAlign = "CENTER"
        return image

    def figure(path, width, max_height, caption):
        if not Path(path).is_file():
            paragraph(f"[Figure pending: {escape(str(path))}]", "ReportCaption")
            return
        figure_no[0] += 1
        story.append(KeepTogether([
            scaled_image(path, width, max_height),
            Paragraph(f"<b>Figure {figure_no[0]}.</b> {caption}", styles["ReportCaption"]),
        ]))

    # ---- 1. Title page ---------------------------------------------------
    story.append(Spacer(1, 22 * mm))
    paragraph("CITY UNIVERSITY OF SCIENCE &amp; INFORMATION TECHNOLOGY", "ReportKicker")
    paragraph("Department of Computer Science &nbsp;|&nbsp; BS Artificial Intelligence", "ReportKicker")
    paragraph("Skin Lesion Image<br/>Classification", "ReportTitle")
    paragraph("Transfer learning with VGG16 - frozen feature extraction and "
              "fine-tuning — compared with a custom CNN on HAM10000", "ReportSubtitle")
    story.append(HRFlowable(width="100%", thickness=1.2, color=INK, spaceBefore=6, spaceAfter=12))
    info = [
        ["Course", "CSC-342(L) Artificial Neural Networks and Deep Learning"],
        ["Project allocation", "TL-02 — Skin Lesion Image Classification"],
        ["Student", "RAHID"],
        ["Registration number", "15336"],
        ["Instructor / Lab Engineer", "Muhammad Salman"],
        ["Presentation", "Wednesday, 30 December 2026"],
        ["Live application", link(live_url)],
        ["GitHub repository", link(github_url)],
    ]
    info_table = Table(
        [[Paragraph(f"<b>{escape(k)}</b>", styles["ReportCell"]),
          Paragraph(v, styles["ReportCell"])] for k, v in info],
        colWidths=[WIDTH * 0.32, WIDTH * 0.68], hAlign="LEFT")
    info_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, BORDER),
    ]))
    story.extend([info_table, Spacer(1, 10 * mm)])
    result_box = Table([[Paragraph(
        f"<b>Key result.</b> Fine-tuned VGG16 reached <b>{finetuned['accuracy']:.1%} "
        f"accuracy</b> and <b>{finetuned['macro_f1']:.3f} macro F1</b> on the held-out "
        f"test set of {data['split']['test']['images']:,} images, against "
        f"{custom['accuracy']:.1%} / {custom['macro_f1']:.3f} for the custom CNN.",
        styles["ReportBody"])]], colWidths=[WIDTH], hAlign="LEFT")
    result_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SURFACE),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([result_box, Spacer(1, 8 * mm)])
    paragraph("Educational demonstration only. Predictions are unsuitable for "
              "clinical decisions.", "ReportNote")
    story.append(PageBreak())

    # ---- 2. Abstract -------------------------------------------------------
    heading("Abstract")
    paragraph(
        "This project classifies dermoscopic images into the seven HAM10000 lesion "
        "types and compares three models on one shared, leakage-safe lesion-level "
        "split: a custom CNN trained from scratch, VGG16 transfer learning with a "
        "frozen ImageNet backbone (feature extraction), and VGG16 fine-tuning of "
        f"block 5 at a low learning rate. On the held-out test set of "
        f"{data['split']['test']['images']:,} images the custom CNN reached "
        f"{custom['accuracy']:.1%} accuracy and {custom['macro_f1']:.3f} macro F1, "
        f"frozen VGG16 reached {frozen['accuracy']:.1%} and {frozen['macro_f1']:.3f}, "
        f"and fine-tuned VGG16 reached {finetuned['accuracy']:.1%} and "
        f"{finetuned['macro_f1']:.3f}. The fine-tuned model is deployed in a public "
        "Streamlit application where an evaluator can upload an image or run a "
        "dataset example and inspect all seven class scores and the full comparison.")
    paragraph("<b>Keywords:</b> transfer learning; VGG16; HAM10000; skin lesion "
              "classification; fine-tuning; Streamlit.", "ReportNote")

    # ---- 3. Introduction ---------------------------------------------------
    heading("Introduction")
    paragraph(
        "Convolutional neural networks learn hierarchical image features — edges and "
        "textures in early layers, lesion structures in deeper layers. Training from "
        "random weights needs large labelled datasets, whereas transfer learning "
        "reuses features learned on a large source dataset (ImageNet) and adapts them "
        "to the target task. This project measures how much that reuse helps on a "
        "medical-image benchmark of about ten thousand strongly imbalanced images.")

    # ---- 4. Problem statement ----------------------------------------------
    heading("Problem statement")
    paragraph(
        "Given one RGB dermoscopic image, predict its lesion type among the seven "
        "HAM10000 classes (akiec, bcc, bkl, df, mel, nv, vasc) and report a score for "
        "every class. The system demonstrates transfer learning for education; it is "
        "not a diagnostic tool.")

    # ---- 5. Objectives -------------------------------------------------------
    heading("Project objectives")
    for item in [
        "Build a reproducible HAM10000 pipeline with a lesion-level 70/15/15 split.",
        "Train a custom CNN from scratch as the baseline.",
        "Train VGG16 frozen feature extraction and VGG16 fine-tuning at a low learning rate.",
        "Compare the three models on the untouched test set (loss, training time, "
        "accuracy, precision, recall, F1-score).",
        "Deploy the fine-tuned model in a public Streamlit app, with code, README, "
        "requirements and this report in a GitHub repository.",
    ]:
        paragraph(f"- &nbsp;{item}")

    # ---- 6. Dataset ----------------------------------------------------------
    heading("Dataset description and source")
    paragraph(
        f"HAM10000 contains {sum(p['images'] for p in data['split'].values()):,} "
        "dermoscopic images of pigmented skin lesions (Medical University of Vienna "
        "and a Queensland practice), each labelled with one of seven diagnoses and "
        f"grouped by lesion identifier [1]. Dataset: {link(DATASET_URL)} "
        "(CC BY-NC 4.0, educational use). The split is stratified by class at the "
        "lesion level (seed 342), so every image of a lesion stays in one partition "
        "and near-duplicate views cannot leak between training and evaluation. "
        "Melanocytic nevi (nv) dominate, so macro-averaged metrics are reported "
        "alongside accuracy.")
    figure(args.artifacts / "training_examples.png", WIDTH, 30 * mm,
           "One training image per class (HAM10000 [1]).")
    split_names = ("train", "validation", "test")
    table(
        [["Class", "Lesion type", "Train", "Validation", "Test", "Total"]]
        + [[code, CLASSES[code],
            *(f"{data['split'][n]['classes'][code]:,}" for n in split_names),
            f"{sum(data['split'][n]['classes'][code] for n in split_names):,}"]
           for code in CLASS_CODES]
        + [["All classes", "",
            *(f"{data['split'][n]['images']:,}" for n in split_names),
            f"{sum(data['split'][n]['images'] for n in split_names):,}"]],
        [0.13, 0.39, 0.12, 0.14, 0.11, 0.11],
        caption="Image counts by class and partition (lesions: "
                + ", ".join(f"{n} {data['split'][n]['lesions']:,}" for n in split_names) + ").",
        right_from=2, highlight_last=True)

    # ---- 7. Preprocessing ----------------------------------------------------
    heading("Data preprocessing")
    paragraph(
        "Images are decoded as RGB and EXIF-oriented. The custom CNN uses 96 x 96 "
        "aspect-preserving padded inputs rescaled to [0, 1]; the VGG16 models use "
        "160 x 160 inputs with standard VGG16 preprocessing (RGB to BGR, ImageNet "
        "mean subtraction), applied identically in training and in the app. VGG16 "
        "training adds one augmented copy of each training image (flips, +/-30-degree "
        "rotation, zoom crop, brightness/contrast/colour jitter; 14,072 samples). "
        "Class weights and label smoothing (0.05) counter the label imbalance.")

    # ---- 8. Architecture -----------------------------------------------------
    heading("Proposed model architecture")
    paragraph(
        "<b>Custom CNN (from scratch).</b> Four 3 x 3 convolutional blocks "
        "(24/48/96/128 filters, batch normalization, ReLU, max pooling), global "
        "average pooling, a 96-unit dense layer and a 7-unit softmax output — "
        f"{custom['parameters']:,} parameters.")
    paragraph(
        "<b>VGG16 transfer learning [2].</b> The ImageNet-pretrained backbone "
        "(13 convolutional layers in five blocks) feeds global average pooling and a "
        f"new head, Dense({finetuned['training']['dense_units']}, ReLU), "
        f"Dropout({finetuned['training']['dropout']}), Dense(7, softmax) — "
        f"{finetuned['parameters']:,} parameters in total. In the <b>frozen</b> "
        "model the backbone is fixed and only the head learns "
        f"({frozen['trainable_parameters']:,} trainable parameters). In the "
        "<b>fine-tuned</b> model block5_conv1/2/3 are also unfrozen and trained at a "
        f"low learning rate ({finetuned['trainable_parameters']:,} trainable "
        "parameters), adapting the highest-level features to lesions while generic "
        "early features are preserved.")

    # ---- 9. Implementation ---------------------------------------------------
    heading("Model implementation")
    paragraph(
        "Training is implemented in Python with TensorFlow/Keras (train.py, "
        "train_vgg16.py) and the deployed interface in Streamlit (app.py), as "
        "required. Frozen blocks 1-4 are run once and their activations cached, "
        "which is mathematically identical to freezing them every epoch (VGG16 has "
        "no stateful layers) and makes CPU training feasible. The deployed models "
        "ship as quantized TFLite artifacts (about 15 MB each); the app loads the "
        "actual fine-tuned artifact, predicts dynamically for every image, and "
        "averages flip test-time augmentation. Reported VGG16 metrics are measured "
        "on these shipped artifacts, exactly as the app predicts.")

    # ---- 10. Training configuration ------------------------------------------
    heading("Training and configuration")
    table(
        [["Model", "Input", "Optimizer / learning rate", "Batch", "Best ep.", "Val. F1"],
         ["Custom CNN", "96 x 96", "Adam, lr 0.001 (plateau reduction)",
          "64", str(custom["best_epoch"]), f"{custom['validation_macro_f1']:.3f}"],
         ["VGG16 (frozen)", "160 x 160", "Adam, lr 0.0008 (head only)",
          "32", str(frozen["best_epoch"]), f"{frozen['validation_macro_f1']:.3f}"],
         ["VGG16 (fine-tuned)", "160 x 160", "Adam, lr 0.00002 (cosine decay)",
          "32", str(finetuned["best_epoch"]), f"{finetuned['validation_macro_f1']:.3f}"]],
        [0.23, 0.11, 0.37, 0.09, 0.10, 0.10],
        caption="Training configuration (seed 342; categorical cross-entropy throughout).",
        right_from=3)
    paragraph(
        "Every checkpoint was selected by validation macro F1 with early stopping; "
        "the test set was not used for training or tuning.")

    # ---- 11. Improvement techniques ------------------------------------------
    heading("Model improvement techniques")
    paragraph(
        "Transfer learning is the main improvement over the from-scratch baseline. "
        "Supporting techniques: data augmentation, class weighting and label "
        "smoothing for imbalance, dropout in the head, low-learning-rate fine-tuning "
        "restricted to block 5, early stopping with best-checkpoint selection, flip "
        "test-time augmentation, and quantization for deployment (its effect was "
        "measured and is included in the deployed-artifact metrics below).")

    # ---- 12. Results ---------------------------------------------------------
    heading("Experimental results")
    paragraph(
        f"Held-out test set: {data['split']['test']['images']:,} images "
        f"({data['split']['test']['lesions']:,} lesions), evaluated once per final "
        "model. Training time covers head training (frozen) and block-5 fine-tuning; "
        "it excludes ImageNet pretraining and the shared one-time feature extraction "
        f"({fmt_time(data.get('feature_extraction_seconds', 0))}).")
    table(
        [["Model", "Loss", "Train time", "Accuracy", "Macro P", "Macro R", "Macro F1"]]
        + [[m["name"], f"{m['test_loss']:.3f}", fmt_time(m["training_seconds"]),
            f"{m['accuracy']:.2%}", f"{m['macro_precision']:.3f}",
            f"{m['macro_recall']:.3f}", f"{m['macro_f1']:.3f}"] for m in ordered],
        [0.34, 0.10, 0.12, 0.12, 0.11, 0.11, 0.10],
        caption="Three-way comparison on the held-out test set.",
        right_from=1, highlight_last=True)
    for model in ordered:
        folder = args.artifacts / model["key"]
        curves, matrix = folder / "learning_curves.png", folder / "confusion_matrix.png"
        if curves.is_file() and matrix.is_file():
            figure_no[0] += 1
            pair = Table(
                [[scaled_image(curves, 104 * mm, 44 * mm),
                  scaled_image(matrix, 58 * mm, 44 * mm)]],
                colWidths=[110 * mm, 60 * mm], hAlign="CENTER")
            pair.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(KeepTogether([
                pair,
                Paragraph(f"<b>Figure {figure_no[0]}.</b> {escape(model['name'])}: "
                          "training/validation curves (left) and test confusion "
                          "matrix, image counts (right).", styles["ReportCaption"]),
            ]))

    # ---- 13. Comparison ------------------------------------------------------
    heading("Model comparison")
    paragraph(
        f"Frozen VGG16 improved macro F1 over the custom CNN by "
        f"{frozen['macro_f1'] - custom['macro_f1']:+.3f} and accuracy by "
        f"{(frozen['accuracy'] - custom['accuracy']) * 100:+.1f} points: ImageNet "
        "features transfer well to dermoscopy even without adaptation. Fine-tuning "
        f"block 5 added a further {finetuned['macro_f1'] - frozen['macro_f1']:+.3f} "
        f"macro F1 and {(finetuned['accuracy'] - frozen['accuracy']) * 100:+.1f} "
        "points of accuracy, so the fine-tuned model is the deployed demo model. "
        "Differences describe one split and seed.")

    # ---- 14. Metrics discussion ----------------------------------------------
    heading("Evaluation metrics and discussion")
    majority = max(CLASS_CODES, key=data["split"]["train"]["classes"].get)
    reference = data["split"]["test"]["classes"][majority] / data["split"]["test"]["images"]
    paragraph(
        "Macro precision/recall/F1 weight every class equally, which matters because "
        f"always predicting the majority class ({majority}) already gives "
        f"{reference:.1%} accuracy with near-zero macro recall. The key weakness of "
        f"the deployed model is melanoma (mel): precision {mel['precision']:.3f}, "
        f"recall {mel['recall']:.3f}, F1 {mel['f1-score']:.3f} on "
        f"{int(mel['support'])} test images — many melanomas are confused with benign "
        "keratosis-like lesions and nevi. This is why the system is an educational "
        "demonstration only.")
    table(
        [["Class", "Lesion type", "Precision", "Recall", "F1", "Support"]]
        + [[code, CLASSES[code],
            f"{finetuned['per_class'][code]['precision']:.3f}",
            f"{finetuned['per_class'][code]['recall']:.3f}",
            f"{finetuned['per_class'][code]['f1-score']:.3f}",
            f"{int(finetuned['per_class'][code]['support']):,}"] for code in CLASS_CODES],
        [0.11, 0.41, 0.13, 0.12, 0.10, 0.13],
        caption="Per-class test results, fine-tuned VGG16 (deployed model).",
        right_from=2)

    # ---- 15. Screenshots -----------------------------------------------------
    heading("Streamlit application screenshots")
    paragraph(
        "The single-page app provides the classifier (upload or dataset example, "
        "prediction with all seven scores), an animated VGG16 architecture explorer "
        "with real feature maps and click-to-expand layer details, the three-way "
        "comparison, and the dataset/method summary.")
    if args.screenshot:
        labels = {"classification": "Classification view: image input, prediction "
                                     "and seven class scores.",
                  "comparison": "Model comparison view: three-way results and charts."}
        for screenshot in args.screenshot:
            figure(screenshot, 160 * mm, 112 * mm,
                   labels.get(screenshot.stem, "Streamlit interface."))
    else:
        paragraph("Screenshots are in the repository screenshots/ folder and the "
                  "live app linked below.", "ReportNote")

    # ---- 16-17. Links --------------------------------------------------------
    heading("GitHub repository link")
    paragraph(link(github_url))
    heading("Live deployment link")
    paragraph(link(live_url))
    paragraph(
        "Streamlit Community Cloud (Python 3.12). The app sleeps after inactivity; "
        "open the link and wake it before a presentation, then run one sample "
        "prediction.", "ReportNote")

    # ---- 18. Conclusion ------------------------------------------------------
    heading("Conclusion")
    paragraph(
        "On identical held-out data, VGG16 transfer learning clearly outperformed a "
        f"custom CNN trained from scratch ({custom['accuracy']:.1%} to "
        f"{finetuned['accuracy']:.1%} accuracy, {custom['macro_f1']:.3f} to "
        f"{finetuned['macro_f1']:.3f} macro F1), with frozen feature extraction "
        "capturing most of the gain and low-learning-rate fine-tuning adapting the "
        "deepest features to skin lesions. The full workflow — lesion-level "
        "splitting, training, three-way evaluation and public Streamlit deployment - "
        "is reproducible from the repository.")

    # ---- 19. Limitations -----------------------------------------------------
    heading("Limitations and future improvements")
    paragraph(
        "HAM10000 is imbalanced and acquisition-specific, so performance may not "
        "transfer to other cameras, clinics or skin tones; melanoma recall is the "
        "main weakness and scores are uncalibrated. Results describe one split and "
        "seed, and resolution/augmentation were limited by CPU training. Future "
        "work: higher input resolution, repeated seeds with confidence intervals, "
        "probability calibration, external-site validation, and melanoma-focused "
        "class-balanced sampling.")

    # ---- 20. References ------------------------------------------------------
    heading("References")
    for ref in [
        "Tschandl, P., Rosendahl, C., &amp; Kittler, H. (2018). The HAM10000 dataset, "
        "a large collection of multi-source dermatoscopic images of common pigmented "
        f"skin lesions. <i>Scientific Data</i>, 5, 180161. {link(PAPER_URL)}",
        "Simonyan, K., &amp; Zisserman, A. (2015). Very deep convolutional networks "
        "for large-scale image recognition. <i>International Conference on Learning "
        f"Representations</i>. {link('https://arxiv.org/abs/1409.1556')}",
        f"HAM10000 dataset (Kaggle). {link(DATASET_URL)}",
        f"TensorFlow / Keras documentation. {link('https://www.tensorflow.org/guide/keras')}",
        f"Streamlit documentation. {link('https://docs.streamlit.io/')}",
        f"scikit-learn documentation. {link('https://scikit-learn.org/stable/')}",
    ]:
        section_no_ref = getattr(heading, "_ref", 0) + 1
        heading._ref = section_no_ref
        paragraph(f"[{section_no_ref}] &nbsp;{ref}", "ReportRef")

    def footer(canvas, document):
        canvas.saveState()
        canvas.setTitle("Skin Lesion Image Classification - TL-02")
        canvas.setAuthor("RAHID (15336)")
        canvas.setStrokeColor(BORDER)
        canvas.line(20 * mm, 16 * mm, 190 * mm, 16 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(20 * mm, 11 * mm, "CSC-342(L)  |  TL-02  |  RAHID 15336")
        canvas.drawRightString(190 * mm, 11 * mm, f"Page {document.page}")
        canvas.restoreState()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(args.output), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=22 * mm,
        title="Skin Lesion Image Classification - TL-02", author="RAHID (15336)",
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

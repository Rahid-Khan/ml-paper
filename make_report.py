"""Build the CSC-342(L) submission PDF from a completed experiment."""

import argparse
from html import escape
import json
from pathlib import Path
from urllib.parse import urlparse

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from lesionlab.config import CLASS_CODES, CLASSES, DATASET_URL, PAPER_URL

INK = colors.HexColor("#19342D")
GREEN = colors.HexColor("#176D57")
MUTED = colors.HexColor("#496259")
PALE = colors.HexColor("#EDF3EC")
WIDTH = 170 * mm


def build_report(args):
    data = json.loads((args.artifacts / "results.json").read_text(encoding="utf-8"))
    models = data["models"]
    selected = next(model for model in models if model["key"] == data["selected_model"])
    strongest = max(models, key=lambda model: model["macro_f1"])
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", fontSize=32,
                              leading=35, textColor=INK, spaceAfter=18))
    styles.add(ParagraphStyle("ReportKicker", fontName="Helvetica-Bold", fontSize=10,
                              leading=14, textColor=GREEN, spaceAfter=10))
    styles.add(ParagraphStyle("ReportHeading", fontName="Helvetica-Bold", fontSize=14,
                              leading=18, textColor=INK, spaceBefore=11, spaceAfter=5,
                              keepWithNext=True))
    styles.add(ParagraphStyle("ReportBody", fontName="Helvetica", fontSize=10,
                              leading=15, textColor=INK, spaceAfter=7))
    styles.add(ParagraphStyle("ReportCaption", fontName="Helvetica", fontSize=8.5,
                              leading=12, textColor=MUTED, spaceAfter=8))
    styles.add(ParagraphStyle("ReportCell", fontName="Helvetica", fontSize=8.5,
                              leading=11, textColor=INK))
    styles.add(ParagraphStyle("ReportTableHeading", parent=styles["ReportCell"],
                              fontName="Helvetica-Bold", textColor=colors.white))
    story = []

    def paragraph(text, style="ReportBody"):
        story.append(Paragraph(text, styles[style]))

    def heading(text):
        paragraph(text, "ReportHeading")

    def table(rows, widths):
        formatted = [
            [Paragraph(escape(str(cell)), styles["ReportTableHeading" if index == 0 else "ReportCell"])
             for cell in row]
            for index, row in enumerate(rows)
        ]
        item = Table(formatted, colWidths=[WIDTH * width for width in widths],
                     repeatRows=1, hAlign="LEFT")
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), GREEN),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([item, Spacer(1, 8)])

    def picture(path, width, max_height, caption):
        image = Image(str(path))
        scale = min(width / image.imageWidth, max_height / image.imageHeight)
        image.drawWidth = image.imageWidth * scale
        image.drawHeight = image.imageHeight * scale
        image.hAlign = "LEFT"
        story.append(image)
        paragraph(caption, "ReportCaption")

    def link(url):
        if not url:
            return "Pending publication."
        safe = escape(url, quote=True)
        return f'<link href="{safe}" color="#176D57">{safe}</link>'

    story.append(Spacer(1, 31 * mm))
    paragraph("CITY UNIVERSITY OF SCIENCE &amp; INFORMATION TECHNOLOGY", "ReportKicker")
    paragraph("Skin Lesion Image<br/>Classification", "ReportTitle")
    paragraph("Custom CNNs and a transfer-learning production model on HAM10000")
    story.append(Spacer(1, 13 * mm))
    table([
        ["Course", "CSC-342(L) Artificial Neural Networks and Deep Learning"],
        ["Student", "RAHID"],
        ["Registration number", "15336"],
        ["Instructor / Lab Engineer", "Muhammad Salman"],
        ["Presentation", "Wednesday, 30 December 2026"],
    ], [0.32, 0.68])
    paragraph("Educational demonstration only. Predictions are unsuitable for clinical decisions.", "ReportCaption")
    story.append(PageBreak())

    production = next((m for m in models if m["key"] == "efficientnet"), None)
    heading("Abstract")
    paragraph(
        f"Three custom convolutional neural networks were trained from scratch to predict the seven "
        f"HAM10000 lesion types, alongside a production EfficientNetV2B0 transfer-learning model "
        f"whose ImageNet-pretrained backbone was fine-tuned on the same data. A shared "
        f"lesion-level split was used for every model. The validation-selected configuration was "
        f"{escape(selected['name'])}. It achieved {selected['accuracy']:.1%} accuracy and "
        f"{selected['macro_f1']:.3f} macro F1 on the held-out test images."
    )
    heading("Introduction")
    paragraph(
        "Dermoscopy reveals patterns in lesion images that convolutional filters can learn to "
        "represent. This project uses a multiclass benchmark to study image classification, "
        "class imbalance, and the effect of regularization."
    )
    heading("Problem statement")
    paragraph(
        "The input is one RGB dermoscopic image. The output is one of seven dataset classes, "
        "accompanied by the model scores for every class."
    )
    heading("Project objectives")
    paragraph(
        "Implement a reproducible image pipeline, compare three custom CNN configurations on "
        "the same test data, and demonstrate predictions and results in Streamlit."
    )
    heading("Dataset description and source")
    paragraph(
        f"The training run used {sum(part['images'] for part in data['split'].values()):,} images "
        "with diagnosis code as the target. The metadata also provides image and lesion identifiers. "
        f"The original dataset is described by Tschandl, Rosendahl and Kittler (2018). {link(DATASET_URL)}"
    )
    if (args.artifacts / "training_examples.png").is_file():
        picture(args.artifacts / "training_examples.png", WIDTH, 39 * mm,
                "Figure 1. One training image per class. Source: HAM10000, Tschandl et al. (2018).")
    split_names = ("train", "validation", "test")
    table(
        [["Partition", "Images", "Lesions"]]
        + [[name.title(), data["split"][name]["images"], data["split"][name]["lesions"]]
           for name in split_names],
        [0.50, 0.25, 0.25],
    )
    story.append(PageBreak())

    heading("Data preprocessing")
    paragraph(
        f"Images were decoded as RGB, oriented using EXIF metadata, and resized with aspect-ratio "
        f"preserving padding ({data['image_size']} x {data['image_size']} for the custom CNNs"
        + (f", {production['image_size']} x {production['image_size']} for the production model"
           if production else "")
        + "). The models rescale pixels "
        "to the range [0, 1]. Lesions were stratified by class and assigned to approximately "
        "70% training, 15% validation, and 15% testing. All views of each lesion stayed together."
    )
    table(
        [["Class", "Lesion type", "Train", "Val.", "Test"]]
        + [[code, CLASSES[code], *(data["split"][name]["classes"][code] for name in split_names)]
           for code in CLASS_CODES],
        [0.12, 0.49, 0.13, 0.13, 0.13],
    )
    heading("Proposed model architecture")
    paragraph(
        "Four 3 x 3 convolutional blocks use 24, 48, 96, and 128 filters, batch normalization, "
        "and ReLU. The first convolution has stride 2, and max pooling follows the first three blocks. "
        "Global average pooling feeds a 96-unit ReLU dense layer followed by seven softmax outputs."
    )
    if production:
        heading("Production transfer-learning model")
        paragraph(
            "The production demo model is not trained from scratch. An EfficientNetV2B0 "
            "backbone pretrained on ImageNet is fine-tuned on HAM10000 in two stages: the "
            "new classification head (global average pooling, a 256-unit dense layer, "
            "dropout, and seven softmax outputs) is trained with the backbone frozen, then "
            "the top backbone blocks are fine-tuned at a low learning rate with batch "
            "normalization kept frozen. It uses the same lesion-level split and validation "
            "macro F1 checkpoint selection as the custom CNNs, so the held-out test "
            "comparison is direct."
        )
    heading("Model implementation")
    paragraph(
        "TensorFlow/Keras implements the shared architecture and training loop. All convolution "
        "and dense layers start with seeded random initialization. The same image decoding and "
        "resize functions are used for the app and training pipeline."
    )
    heading("Training and configuration")
    paragraph(
        f"The models used Adam with an initial learning rate of {data['learning_rate']:g}, categorical "
        f"cross-entropy, batch size {data['batch_size']}, and a limit of {data['max_epochs']} epochs. "
        f"The split and initialization seed was {data['seed']}. Validation macro F1 selected the "
        "checkpoints, with early stopping after five epochs without improvement."
    )
    heading("Model improvement techniques")
    paragraph(
        "Augmentation adds random flips, rotations, and zooms during training. The third variant "
        "adds 35% dropout before the output. All variants use class weights based on square-root "
        "inverse frequency and learning-rate reduction when validation loss plateaus."
    )
    story.append(PageBreak())

    heading("Experimental results")
    paragraph(
        f"The held-out set contained {data['split']['test']['images']:,} images. Times are elapsed "
        "seconds for fitting, including validation, input loading, and checkpointing. "
        f"The experiment used TensorFlow {escape(data['tensorflow_version'])}."
    )
    table(
        [["Model", "Loss", "Time (s)", "Accuracy", "Macro P", "Macro R", "Macro F1"]]
        + [[model["name"], f"{model['test_loss']:.3f}", f"{model['training_seconds']:.1f}",
            f"{model['accuracy']:.1%}", f"{model['macro_precision']:.3f}",
            f"{model['macro_recall']:.3f}", f"{model['macro_f1']:.3f}"] for model in models],
        [0.32, 0.105, 0.105, 0.12, 0.115, 0.115, 0.12],
    )
    heading("Model comparison")
    paragraph(
        f"{escape(selected['name'])} was selected before testing using validation macro F1 "
        f"({selected['validation_macro_f1']:.3f}, epoch {selected['best_epoch']}). "
        f"{escape(strongest['name'])} recorded the highest held-out macro F1 "
        f"({strongest['macro_f1']:.3f}). The measured macro F1 change from baseline to augmentation "
        f"was {models[1]['macro_f1'] - models[0]['macro_f1']:+.3f}, and adding dropout changed it by "
        f"{models[2]['macro_f1'] - models[1]['macro_f1']:+.3f}."
        + (f" Transfer learning changed test macro F1 by "
           f"{production['macro_f1'] - models[0]['macro_f1']:+.3f} relative to the baseline CNN."
           if production else "")
        + " These differences describe one split and seed."
    )
    heading("Evaluation metrics and discussion")
    lowest = min(CLASS_CODES, key=lambda code: selected["per_class"][code]["recall"])
    majority = max(CLASS_CODES, key=data["split"]["train"]["classes"].get)
    reference_accuracy = data["split"]["test"]["classes"][majority] / data["split"]["test"]["images"]
    paragraph(
        "Accuracy gives the share of correct image predictions. Macro precision, recall and F1 "
        "give every class equal weight. Always predicting the most common training class "
        f"({majority}) would yield {reference_accuracy:.1%} accuracy on this test set. "
        "For the validation-selected model, "
        f"{escape(CLASSES[lowest])} had the lowest recall ({selected['per_class'][lowest]['recall']:.3f})."
    )
    table(
        [["Class", "Precision", "Recall", "F1", "Support"]]
        + [[code, f"{selected['per_class'][code]['precision']:.3f}",
            f"{selected['per_class'][code]['recall']:.3f}",
            f"{selected['per_class'][code]['f1-score']:.3f}",
            int(selected['per_class'][code]['support'])] for code in CLASS_CODES],
        [0.20] * 5,
    )
    for model in models:
        story.append(PageBreak())
        heading(escape(model["name"]))
        folder = args.artifacts / model["key"]
        picture(folder / "learning_curves.png", WIDTH, 68 * mm, "Training and validation curves.")
        picture(folder / "confusion_matrix.png", 116 * mm, 113 * mm, "Test confusion matrix in image counts.")

    story.append(PageBreak())
    heading("Streamlit application screenshots")
    paragraph(
        "The interface accepts a JPEG or PNG dermoscopic image and displays the predicted lesion "
        "class, class scores, and the experiment comparison. It loads the validation-selected checkpoint."
    )
    if args.screenshot:
        for screenshot in args.screenshot:
            caption = screenshot.stem.replace("_", " ").replace("-", " ").capitalize()
            picture(screenshot, WIDTH, 90 * mm, f"Streamlit interface. {escape(caption)}.")
        story.append(PageBreak())
    else:
        paragraph("Application screenshot pending.", "ReportCaption")
    heading("GitHub repository link")
    paragraph(link(args.github_url))
    heading("Live deployment link")
    paragraph(link(args.live_url))
    heading("Conclusion")
    paragraph(
        "The experiment demonstrates a complete classification workflow from lesion-level "
        "splitting through model selection, evaluation, and interactive inference, and "
        "quantifies the gain from transfer learning over custom CNNs trained from scratch "
        "on the same held-out data."
    )
    heading("Limitations and future improvements")
    paragraph(
        "The dataset is imbalanced, represents specific acquisition settings, and supports lesion-level "
        "grouping. Scores are uncalibrated and the model has not been clinically validated. "
        "Follow-up work could evaluate robustness on separate acquisition sites, repeat experiments "
        "across seeds, and assess calibration."
    )
    heading("References")
    paragraph(f"Tschandl, P., Rosendahl, C., &amp; Kittler, H. (2018). The HAM10000 dataset. Scientific Data 5, 180161. {link(PAPER_URL)}")
    paragraph(f"{link('https://www.tensorflow.org/guide/keras')}<br/>{link('https://docs.streamlit.io/')}<br/>{link('https://scikit-learn.org/stable/')}")

    def footer(canvas, document):
        canvas.saveState()
        canvas.setTitle("Skin Lesion Image Classification")
        canvas.setAuthor("RAHID (15336)")
        canvas.setStrokeColor(PALE)
        canvas.line(20 * mm, 16 * mm, 190 * mm, 16 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(20 * mm, 11 * mm, "CSC-342(L)  |  RAHID 15336")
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
    parser.add_argument("--github-url")
    parser.add_argument("--live-url")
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

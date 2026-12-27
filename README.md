# Skin Lesion Image Classification — TL-02

**RAHID · 15336 · CSC-342(L) Artificial Neural Networks & Deep Learning · City University of Science & Information Technology**

**Live app:** https://rahid-ml-paper.streamlit.app/

**GitHub repository:** https://github.com/Rahid-Khan/ml-paper

## Project description

Transfer learning with **VGG16** on the HAM10000 skin lesion dataset, as allocated in
**TL-02**: frozen feature extraction and fine-tuning with a low learning rate, compared
against a custom CNN trained from scratch. The deployed Streamlit app predicts with the
fine-tuned VGG16 model and presents the animated architecture, all seven class scores,
and the full three-way comparison.

> **Educational demonstration only.** Do not use model predictions for medical decisions.

## Problem statement

Given one RGB dermoscopic image, predict its lesion type among seven HAM10000 classes
(akiec, bcc, bkl, df, mel, nv, vasc) and report a score for every class.

## Dataset source

[HAM10000 on Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) —
10,015 dermoscopic images, seven lesion types, grouped by lesion ID.
Dataset paper: Tschandl, Rosendahl & Kittler (2018), *Scientific Data* 5, 180161
([doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)), CC BY-NC 4.0.

Split (seed 342, stratified at the **lesion level**, recorded in `artifacts/splits.csv`):
70% train (7,036 images) / 15% validation (1,497) / 15% test (1,482). Every image of a
lesion stays in one partition. The test set was untouched during tuning; checkpoints were
selected on validation macro F1 and evaluated once on the test set.

## Model architecture

| Model | Architecture |
| --- | --- |
| Custom CNN | Four 3×3 convolutional blocks (24/48/96/128 filters, batch normalization, ReLU), global average pooling, 96-unit dense head, 7-unit softmax. Trained from scratch at 96×96. |
| VGG16 (frozen feature extraction) | ImageNet-pretrained VGG16 backbone fully frozen; new head = global average pooling → Dense(256, ReLU) → Dropout(0.5) → Dense(7, softmax). Input 160×160. |
| VGG16 (fine-tuned) — deployed | Same as frozen, then block5_conv1/2/3 unfrozen and fine-tuned on HAM10000 at a low learning rate (2×10⁻⁵, cosine decay). Blocks 1–4 stay frozen. |

Training details: one augmented copy per training image (flips, ±30° rotation, zoom crop,
brightness/contrast/colour jitter), class weights for the imbalanced labels, label
smoothing, early stopping on validation macro F1. Inference averages the image with its
flips (test-time augmentation). The VGG16 models ship as dynamic-range-quantized TFLite
artifacts (~15 MB each); reported VGG16 metrics are measured on those exact artifacts.

## Technologies

Python 3.12 · TensorFlow / Keras · Streamlit · NumPy · pandas · Pillow · scikit-learn ·
matplotlib · ReportLab. Dependencies are pinned in `requirements.txt` (app) and
`requirements-train.txt` (training + report).

## Results

Held-out test set: 1,482 images. Macro metrics give every class equal weight.

| Model | Test loss | Training time | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Custom CNN | 0.765 | 4.5 min | 70.6% | 0.569 | 0.526 | 0.521 |
| VGG16 (frozen feature extraction) | 0.707 | 29 s | 74.4% | 0.554 | 0.545 | 0.545 |
| VGG16 (fine-tuned) — deployed | 0.616 | 62.8 min | 78.8% | 0.696 | 0.587 | 0.618 |

VGG16 training times cover head training (frozen) and block-5 fine-tuning; they exclude
ImageNet pretraining and the shared one-time feature extraction (32.6 min).
Full per-class metrics, histories and confusion matrices are in `artifacts/results.json`
and the PDF report. Melanoma (mel) recall for the deployed model is 0.484 — the
key weakness, and the reason this is an educational demonstration only.

## Screenshots

![Classification](screenshots/classification.jpg)

![Model comparison](screenshots/comparison.jpg)

## Live deployment

**https://rahid-ml-paper.streamlit.app/** — Streamlit Community Cloud, Python 3.12,
branch `main`, main file `app.py`. Community Cloud apps sleep after inactivity: open the
link and wake the app before a presentation, then run one sample prediction.

## Installation

```bash
py -3.12 -m venv .venv            # Windows; use python3.12 -m venv .venv elsewhere
.venv\Scripts\python.exe -m pip install -r requirements-train.txt
```

## How to run

```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

Retrain (dataset extracted under `data/ham10000/` with `HAM10000_metadata.csv` and the
images; raw data stays outside the repository):

```bash
.venv\Scripts\python.exe train.py --data-dir data/ham10000 --output artifacts-custom --image-size 96 --epochs 12
.venv\Scripts\python.exe train_vgg16.py --data-dir data/ham10000
.venv\Scripts\python.exe make_report.py --screenshot screenshots/classification.jpg --screenshot screenshots/comparison.jpg
```

`train_vgg16.py` verifies the split against `artifacts/splits.csv` before training,
trains both VGG16 models, exports the quantized TFLite artifacts, evaluates them on the
test set, and rewrites `artifacts/results.json` + `artifacts/comparison.csv`.
The PDF report is written to `output/pdf/Project_Report.pdf`.

## Project layout

| Path | Responsibility |
| --- | --- |
| `app.py`, `lesionlab/style.css`, `lesionlab/architecture.py` | Streamlit UI, design system, animated VGG16 explorer |
| `lesionlab/` | Labels, image preprocessing, custom CNN, data split |
| `train.py` | Custom CNN training |
| `train_vgg16.py` | VGG16 frozen + fine-tuned training, TFLite export, evaluation |
| `artifacts/` | Model artifacts, results, comparison, splits, examples, plots |
| `make_report.py` | PDF report generator (20 sections) |
| `screenshots/` | App screenshots |

## References

- Tschandl, P., Rosendahl, C. & Kittler, H. (2018). The HAM10000 dataset. *Scientific Data*, 5, 180161.
- Simonyan, K. & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition (VGG16). ICLR.
- TensorFlow / Keras, Streamlit, scikit-learn documentation.

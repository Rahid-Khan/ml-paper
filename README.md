# Skin Lesion Image Classification

**RAHID · 15336 · CSC-342(L) · City University of Science & Information Technology**

This educational project classifies dermoscopic images into seven HAM10000 lesion types. It compares three custom CNNs trained from scratch with a production EfficientNetV2B0 transfer-learning model (ImageNet-pretrained backbone fine-tuned on HAM10000; not trained from scratch). The Streamlit app accepts a JPEG or PNG, displays the predicted class and seven model scores, and presents the measured comparison of all four models. The predictions are for educational use only.

## Run locally

Use Python 3.12. On Windows, the virtual environment can be used directly without activation.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens in a ready-to-train state when experiment artifacts are absent. Once a training run has produced `artifacts/results.json` and the selected checkpoint, restart or refresh the app. To view a different experiment, set `LESIONLAB_ARTIFACTS` to its output directory before starting Streamlit.

## Project layout

| Path | Responsibility |
| --- | --- |
| `app.py` and `.streamlit/config.toml` | Demo interface and theme |
| `lesionlab/` | Shared labels, image processing, lesion-level split, and CNN architecture |
| `train.py` | Training, checkpoint selection, test evaluation, and plot export |
| `train_production.py` | Production EfficientNetV2B0 transfer-learning training and artifact integration |
| `artifacts/` | Completed experiment outputs consumed by the demo |
| `make_report.py` | PDF report generator |

## Dataset and training

Download [HAM10000 from Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and extract `HAM10000_metadata.csv` and both sets of original images under `data/ham10000/`. Nested image directories are supported. Only one copy of each image ID is needed. The published collection has 10,015 images, with `image_id`, `lesion_id`, and `dx` providing image identity, split grouping, and the classification target. The raw images stay outside the repository.

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data/ham10000 --output artifacts
```

The default run uses 112 × 112 RGB input, batch size 64, up to 20 epochs, and seed 342. For a machine with sufficient RAM, `--cache-images` caches resized inputs within a run. `--threads` controls TensorFlow intra-operation parallelism. For a repeat, supply a fresh output directory. A complete run prints its validation-selected configuration and creates:

- Each model's `.keras` checkpoint, architecture summary, learning curves, and confusion matrix.
- `comparison.csv` and `results.json` with measured experimental results and per-class test metrics.
- `splits.csv` with the image and lesion assignments, plus a contact sheet of training examples.
- Seven small held-out demo images, one per class, chosen by sorted image ID before looking at predictions. The held-out set metrics use the original image files. The resized previews are derived from HAM10000, credited to Tschandl, Rosendahl, Kittler, and the contributing institutions under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

### Experimental design

| Model | Architecture | Training change |
| --- | --- | --- |
| Baseline CNN | Four convolutional blocks, global average pooling, 96-unit dense layer, seven-class softmax | Reference configuration |
| CNN + augmentation | Same trainable layers | Random flips, rotation, and zoom |
| CNN + augmentation + dropout | Same trainable layers | Same augmentation, plus 35% dropout before the output |
| EfficientNetV2B0 (transfer learning) | ImageNet-pretrained backbone, 192 × 192 input, global average pooling, 256-unit dense layer, 25% dropout, seven-class softmax | Head warmup with frozen backbone, then fine-tuning of the top 60% of backbone layers (batch normalization frozen); stronger augmentation and class weights; flip-averaged test-time augmentation |

Images are converted to RGB, resized and padded to preserve their aspect ratio, then rescaled inside the model. The approximate 70/15/15 split is stratified by class at the lesion level. This keeps repeated views of a lesion together. Each run uses the same split, optimizer, initial weights, and training class weights across all variants. Checkpoints and the demo model are selected using validation macro F1. The held-out test set is used once the model selection is complete.

The comparison uses unweighted test cross-entropy, categorical accuracy, macro precision, macro recall, macro F1, and elapsed training time. Macro averaging gives equal weight to each lesion class. Training times include validation, image loading, and checkpointing and depend on the runtime.

### Measured results

The custom CNN experiment used 96 × 96 input, 12 epochs, batch size 64, and the default seed and learning rate. It split all 10,015 images into 7,036 training, 1,497 validation, and 1,482 test images. The production model was then trained on exactly the same recorded split (`artifacts/splits.csv`, seed 342) at 192 × 192 input with batch size 32: 6 head-warmup epochs with the backbone frozen, then fine-tuning until early stopping at epoch 18 of that stage (best checkpoint at fine-tuning epoch 12). Its test metrics use the same flip-averaged test-time augmentation as the app; the custom CNN metrics use plain single-image inference.

| Model | Test loss | Training time | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN | 0.765 | 267.1 s | 70.6% | 0.569 | 0.526 | 0.521 |
| CNN + augmentation | 0.915 | 232.9 s | 63.7% | 0.456 | 0.558 | 0.484 |
| CNN + augmentation + dropout | 0.908 | 213.1 s | 64.0% | 0.428 | 0.518 | 0.448 |
| EfficientNetV2B0 (transfer learning) | 0.609 | 5,945.8 s | 78.8% | 0.609 | 0.601 | 0.591 |

The production model led on validation macro F1 (0.579, against the baseline CNN's 0.528, using the same Keras F1Score definition for checkpoint selection) and is the checkpoint used in Streamlit. On the held-out test set it improves accuracy by 8.2 percentage points and macro F1 by 0.070 over the baseline CNN. The comparison describes one data split and seed; scores are uncalibrated and the model is not clinically validated.

Reproduce the production model (after `train.py` has produced `artifacts/`, with the dataset under `data/ham10000/`):

```powershell
.\.venv\Scripts\python.exe train_production.py --data-dir data/ham10000 --artifacts artifacts
```

The defaults are the recipe above (head learning rate 0.002, fine-tuning learning rate 0.00015, top 60% of backbone layers unfrozen, 25% dropout, inverse-frequency class weights to power 0.75, label smoothing 0.05, flip test-time augmentation). The script verifies the split against `artifacts/splits.csv` before training, selects the checkpoint by validation macro F1, evaluates the test set once, and updates `results.json` and `comparison.csv`. It becomes the selected demo model only if its validation macro F1 beats the baseline CNN's.

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data/ham10000 --output artifacts-repeat --image-size 96 --epochs 12 --threads 8 --cache-images
```

The [classification screenshot](screenshots/classification.jpg) and [comparison screenshot](screenshots/comparison.jpg) show the local Streamlit app.

## Report and deployment

After training, generate a PDF with the measured results:

```powershell
.\.venv\Scripts\python.exe make_report.py --screenshot screenshots/classification.jpg --screenshot screenshots/comparison.jpg
```

The report is saved to `output/pdf/Project_Report.pdf`.

Provide `--screenshot path/to/app.png`, `--github-url URL`, and `--live-url URL` once those are available to include them in the report. Repeat `--screenshot` for additional views.

The source and experiment artifacts are in [Rahid-Khan/ml-paper](https://github.com/Rahid-Khan/ml-paper). In Streamlit Community Cloud, point the deployment at `app.py` and select Python 3.12. The deployment installs `requirements.txt`. The app uses the selected checkpoint, `results.json`, and the model comparison plots. Test a sample upload on the public deployment and add its link here.

**Live app:** https://rahid-ml-paper.streamlit.app/ (Streamlit Community Cloud, Python 3.12; verified live 26 Dec 2026). Note: Community Cloud apps sleep after inactivity — open the link and wake it before a presentation, then run one sample prediction.

## References

- Tschandl, P., Rosendahl, C. & Kittler, H. (2018). The HAM10000 dataset. *Scientific Data*, 5, 180161. [Paper](https://doi.org/10.1038/sdata.2018.161)
- [TensorFlow / Keras](https://www.tensorflow.org/guide/keras), [Streamlit](https://docs.streamlit.io/), and [scikit-learn](https://scikit-learn.org/stable/).

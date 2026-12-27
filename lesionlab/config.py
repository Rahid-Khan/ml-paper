"""Shared label order and TL-02 experiment settings."""

CLASSES = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}
CLASS_CODES = tuple(CLASSES)

# Deployed model for the app UI. Experiment artifacts for the full
# TL-02 study live under artifacts/ and are documented in the report.
MODEL_INFO = {
    "vgg16_finetuned": {
        "name": "VGG16 (fine-tuned)",
        "kind": "ImageNet-pretrained VGG16, block 5 fine-tuned at low learning rate",
        "image_size": 160,
        "artifact": "vgg16_finetuned/model.tflite",
    },
}
DEPLOYED_MODEL = "vgg16_finetuned"

# train.py trains the custom CNN only.
EXPERIMENTS = {
    "baseline": ("Custom CNN", False, 0.0),
}

DATASET_URL = "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000"
PAPER_URL = "https://doi.org/10.1038/sdata.2018.161"
GITHUB_URL = "https://github.com/Rahid-Khan/ml-paper"
LIVE_URL = "https://rahid-ml-paper.streamlit.app/"

"""Shared label order and experiment settings."""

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
# The three custom CNNs trained from scratch (see train.py). The tuple is
# (display name, use augmentation, dropout rate).
EXPERIMENTS = {
    "baseline": ("Baseline CNN", False, 0.0),
    "augmented": ("CNN + augmentation", True, 0.0),
    "regularized": ("CNN + augmentation + dropout", True, 0.35),
}
# Production demo model: transfer learning, NOT trained from scratch.
# The EfficientNetV2B0 backbone starts from ImageNet-pretrained weights and
# is fine-tuned on HAM10000 (see train_production.py).
PRODUCTION_MODEL = "efficientnet"
MODEL_INFO = {
    "baseline": {
        "name": "Baseline CNN",
        "kind": "Custom CNN, trained from scratch",
        "image_size": 96,
    },
    "augmented": {
        "name": "CNN + augmentation",
        "kind": "Custom CNN, trained from scratch",
        "image_size": 96,
    },
    "regularized": {
        "name": "CNN + augmentation + dropout",
        "kind": "Custom CNN, trained from scratch",
        "image_size": 96,
    },
    PRODUCTION_MODEL: {
        "name": "EfficientNetV2B0 (transfer learning)",
        "kind": "ImageNet-pretrained EfficientNetV2B0 backbone, fine-tuned on HAM10000",
        "image_size": 192,
    },
}
DATASET_URL = "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000"
PAPER_URL = "https://doi.org/10.1038/sdata.2018.161"

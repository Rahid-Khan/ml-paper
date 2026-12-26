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
EXPERIMENTS = {
    "baseline": ("Baseline CNN", False, 0.0),
    "augmented": ("CNN + augmentation", True, 0.0),
    "regularized": ("CNN + augmentation + dropout", True, 0.35),
}
DATASET_URL = "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000"
PAPER_URL = "https://doi.org/10.1038/sdata.2018.161"

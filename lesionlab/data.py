"""Read HAM10000 metadata and split before constructing TensorFlow datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
import tensorflow as tf

from .config import CLASS_CODES
from .images import model_pixels


def read_metadata(root: Path) -> pd.DataFrame:
    metadata_files = sorted(root.rglob("HAM10000_metadata.csv"))
    if len(metadata_files) != 1:
        raise ValueError(f"Expected one HAM10000_metadata.csv under {root}.")
    frame = pd.read_csv(metadata_files[0], dtype="string")
    columns = ["image_id", "lesion_id", "dx"]
    if not set(columns).issubset(frame):
        raise ValueError("Metadata must contain image_id, lesion_id and dx.")
    if frame[columns].isna().any().any() or frame["image_id"].duplicated().any():
        raise ValueError("Metadata contains missing labels or duplicate image IDs.")
    if set(frame["dx"]) != set(CLASS_CODES):
        raise ValueError("Metadata must contain exactly the seven HAM10000 classes.")
    if frame.groupby("lesion_id")["dx"].nunique().gt(1).any():
        raise ValueError("A lesion ID belongs to multiple classes.")

    images = {}
    image_ids = set(frame["image_id"])
    for path in root.rglob("*"):
        if path.stem in image_ids and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file():
            if path.stem in images:
                raise ValueError(f"Multiple image files found for {path.stem}.")
            images[path.stem] = str(path.resolve())
    frame["path"] = frame["image_id"].map(images)
    missing = frame.loc[frame["path"].isna(), "image_id"].tolist()
    if missing:
        raise ValueError(f"{len(missing)} images are missing. First missing ID is {missing[0]}.")
    frame["class_index"] = frame["dx"].map(dict(zip(CLASS_CODES, range(len(CLASS_CODES)))))
    return frame.sort_values("image_id").reset_index(drop=True)


def split_metadata(frame: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    lesions = frame[["lesion_id", "dx"]].drop_duplicates().sort_values("lesion_id")
    train, holdout = train_test_split(
        lesions, test_size=0.30, random_state=seed, stratify=lesions["dx"]
    )
    validation, test = train_test_split(
        holdout, test_size=0.50, random_state=seed, stratify=holdout["dx"]
    )
    splits = {}
    for name, subset in [("train", train), ("validation", validation), ("test", test)]:
        split = frame[frame["lesion_id"].isin(subset["lesion_id"])].copy()
        if set(split["dx"]) != set(CLASS_CODES):
            raise ValueError(f"The {name} partition does not contain all seven classes.")
        splits[name] = split
    return splits


def image_dataset(
    frame: pd.DataFrame,
    size: int,
    batch_size: int,
    seed: int,
    training: bool = False,
    cache: bool = False,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices(
        (frame["path"].tolist(), frame["class_index"].to_numpy(dtype=np.int32))
    )

    def decode(path):
        with Image.open(path.numpy().decode("utf-8")) as image:
            return model_pixels(ImageOps.exif_transpose(image).convert("RGB"), size)

    def load(path, label):
        pixels = tf.py_function(decode, [path], Tout=tf.uint8)
        pixels.set_shape((size, size, 3))
        return pixels, tf.one_hot(label, len(CLASS_CODES))

    dataset = dataset.map(load, num_parallel_calls=4)
    if cache:
        dataset = dataset.cache()
    if training:
        dataset = dataset.shuffle(min(len(frame), 2048), seed=seed)
    return dataset.batch(batch_size).prefetch(2)

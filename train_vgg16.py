"""Train the TL-02 VGG16 transfer-learning models on HAM10000.

Allocation TL-02 requires three models on one shared split:
  1. Custom CNN (trained from scratch; see train.py, artifacts/baseline)
  2. VGG16 frozen feature extraction (ImageNet backbone frozen, new head)
  3. VGG16 fine-tuning (block 5 unfrozen, low learning rate)

Both VGG16 models use the recorded lesion-level split in
artifacts/splits.csv (seed 342; 7,036 train / 1,497 validation / 1,482 test
images). The script refuses to train if the metadata split does not match
that file exactly.

CPU-feasible implementation note: VGG16 contains no batch-normalization or
other stateful layers, so blocks 1-4 produce identical activations whether
they run inside the model every epoch or once in advance. This script
therefore caches block4_pool activations (for the original training images
plus one augmented copy of each) and trains on those cached features:
  * frozen model    = frozen block 5 + global average pooling + new head
  * fine-tuned model = trainable block 5 (block5_conv1/2/3) + same head,
                       initialized from the frozen model's head
This is mathematically the same training as freezing blocks 1-4 in a full
model; it only avoids recomputing unchanged activations on CPU.

The shipped artifacts are dynamic-range-quantized TFLite models
(model.tflite, ~15 MB) so they fit GitHub and Streamlit Cloud limits.
Reported test metrics are measured on those exact TFLite artifacts with
the same flip test-time augmentation (original + horizontal + vertical +
both flips) that app.py uses. The pre-quantization Keras metrics on the
original (non-flipped) test images are recorded alongside for disclosure.

Usage:
    .venv/bin/python train_vgg16.py --data-dir data/ham10000
    .venv/bin/python train_vgg16.py --stage finetune   # reuse cached features
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from keras import layers

from lesionlab.config import CLASS_CODES
from lesionlab.data import read_metadata, split_metadata

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "vgg16_cache"
ARTIFACTS = ROOT / "artifacts"
SIZE = 160
SEED = 342
BATCH = 32
HEAD_DENSE_CANDIDATES = (128, 256)
HEAD_DROPOUT_CANDIDATES = (0.35, 0.50)
FINETUNE_LR = 2e-5
FINETUNE_EPOCHS = 10
LABEL_SMOOTHING = 0.05
CLASS_WEIGHT_POWER = 0.75

INK = "#18181B"
SURFACE = "#F4F4F5"
BORDER = "#E4E4E7"
SUCCESS = "#16A34A"
GREY = "#71717A"


def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------
# Data: verify split, prepare resized uint8 arrays
# --------------------------------------------------------------------------

def load_splits(data_dir: Path):
    frame = read_metadata(data_dir)
    if len(frame) != 10015:
        raise ValueError(f"Expected 10,015 images, found {len(frame)}.")
    splits = split_metadata(frame, SEED)
    recorded = pd.read_csv(ARTIFACTS / "splits.csv", dtype="string")
    for name, split in splits.items():
        expected = set(recorded.loc[recorded["split"] == name, "image_id"])
        actual = set(split["image_id"])
        if actual != expected:
            raise ValueError(
                f"{name} split does not match artifacts/splits.csv "
                f"({len(actual)} vs {len(expected)} images). Refusing to train."
            )
    counts = {name: len(split) for name, split in splits.items()}
    if counts != {"train": 7036, "validation": 1497, "test": 1482}:
        raise ValueError(f"Unexpected split counts {counts}. Refusing to train.")
    log(f"Split verified against artifacts/splits.csv: {counts}")
    return splits


def _load_resized(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        # Direct resize to square (standard HAM10000 practice); app.py uses
        # the identical preprocessing for uploaded images.
        return np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)


def augment(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """One augmented copy: flips, rotation, zoom crop, colour jitter."""
    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
    if rng.random() < 0.5:
        image = ImageOps.flip(image)
    angle = float(rng.uniform(-30, 30))
    image = image.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    zoom = float(rng.uniform(0.82, 1.0))
    if zoom < 1.0:
        side = int(SIZE * zoom)
        left = int(rng.integers(0, SIZE - side + 1))
        top = int(rng.integers(0, SIZE - side + 1))
        image = image.crop((left, top, left + side, top + side)).resize(
            (SIZE, SIZE), Image.BILINEAR
        )
    for enhancer, low, high in (
        (ImageEnhance.Brightness, 0.85, 1.15),
        (ImageEnhance.Contrast, 0.85, 1.15),
        (ImageEnhance.Color, 0.85, 1.15),
    ):
        image = enhancer(image).enhance(float(rng.uniform(low, high)))
    return image


def prepare_arrays(splits):
    """Resized uint8 arrays per split; train gets one augmented copy each."""
    CACHE.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, split in splits.items():
        path = CACHE / f"images_{name}.npy"
        if path.is_file():
            arrays[name] = np.load(path, mmap_mode="r")
            log(f"{name}: cached images {arrays[name].shape}")
            continue
        started = perf_counter()
        data = np.empty((len(split), SIZE, SIZE, 3), dtype=np.uint8)
        for index, image_path in enumerate(split["path"]):
            data[index] = _load_resized(image_path)
            if (index + 1) % 2000 == 0:
                log(f"{name}: resized {index + 1}/{len(split)}")
        np.save(path, data)
        arrays[name] = data
        log(f"{name}: resized {len(split)} images in {perf_counter() - started:.0f}s")

    aug_path = CACHE / "images_train_aug.npy"
    if aug_path.is_file():
        arrays["train_aug"] = np.load(aug_path, mmap_mode="r")
        log(f"train_aug: cached images {arrays['train_aug'].shape}")
    else:
        rng = np.random.default_rng(SEED)
        source = np.asarray(arrays["train"])
        data = np.empty_like(source)
        for index in range(len(source)):
            data[index] = np.asarray(augment(Image.fromarray(source[index]), rng))
        np.save(aug_path, data)
        arrays["train_aug"] = data
        log(f"train_aug: created {len(data)} augmented copies")
    return arrays


def labels(splits, name):
    return splits[name]["class_index"].to_numpy(dtype=np.int32)


def class_weights(train_labels):
    counts = np.bincount(train_labels, minlength=len(CLASS_CODES)).astype(float)
    weights = (len(train_labels) / (len(CLASS_CODES) * counts)) ** CLASS_WEIGHT_POWER
    weights /= (weights * counts).sum() / counts.sum()
    return {int(i): float(w) for i, w in enumerate(weights)}


# --------------------------------------------------------------------------
# Feature extraction: cache block4_pool activations
# --------------------------------------------------------------------------

def build_backbone():
    return keras.applications.VGG16(
        include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3)
    )


def extract_features(arrays):
    """Cache block4_pool features (float16 memmaps) for every image array."""
    needed = {
        "train": np.concatenate([arrays["train"], arrays["train_aug"]]),
        "validation": arrays["validation"],
        "test": arrays["test"],
    }
    paths = {name: CACHE / f"block4_{name}.npy" for name in needed}
    if all(path.is_file() for path in paths.values()):
        log("block4 features already cached")
        meta = CACHE / "extraction_seconds.json"
        elapsed = json.loads(meta.read_text())["extraction_seconds"] if meta.is_file() else 0.0
        return {name: np.load(path, mmap_mode="r") for name, path in paths.items()}, elapsed

    backbone = build_backbone()
    extractor = keras.Model(
        backbone.input, backbone.get_layer("block4_pool").output, name="block4_extractor"
    )
    features = {}
    started = perf_counter()
    for name, images in needed.items():
        shape = (len(images), SIZE // 16, SIZE // 16, 512)
        store = np.lib.format.open_memmap(paths[name], mode="w+", dtype=np.float16, shape=shape)
        for start in range(0, len(images), 64):
            batch = np.asarray(images[start:start + 64], dtype=np.float32)
            batch = keras.applications.vgg16.preprocess_input(batch)
            store[start:start + 64] = extractor(batch, training=False).numpy().astype(np.float16)
            if (start // 64) % 40 == 0:
                log(f"extract {name}: {min(start + 64, len(images))}/{len(images)}")
        store.flush()
        features[name] = np.load(paths[name], mmap_mode="r")
        log(f"extract {name}: done {shape}")
    elapsed = perf_counter() - started
    (CACHE / "extraction_seconds.json").write_text(
        json.dumps({"extraction_seconds": elapsed}))
    log(f"Feature extraction finished in {elapsed:.0f}s")
    return features, elapsed


# --------------------------------------------------------------------------
# Model pieces
# --------------------------------------------------------------------------

def build_block5_head(backbone, dense_units, dropout, seed, trainable_block5):
    """Block 5 + GAP + classification head, taking block4_pool features."""
    inputs = keras.Input((SIZE // 16, SIZE // 16, 512), name="block4_features")
    x = inputs
    for layer_name in ("block5_conv1", "block5_conv2", "block5_conv3"):
        source = backbone.get_layer(layer_name)
        conv = layers.Conv2D(512, 3, padding="same", activation="relu", name=layer_name)
        x = conv(x)
        conv.set_weights(source.get_weights())
        conv.trainable = trainable_block5
    x = layers.MaxPooling2D(name="block5_pool")(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(
        dense_units, activation="relu",
        kernel_initializer=keras.initializers.HeNormal(seed=seed + 20), name="head_dense",
    )(x)
    x = layers.Dropout(dropout, seed=seed + 21, name="head_dropout")(x)
    outputs = layers.Dense(
        len(CLASS_CODES), activation="softmax",
        kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 22),
        name="class_scores",
    )(x)
    return keras.Model(inputs, outputs)


def build_head_only(dense_units, dropout, seed):
    """Classification head on GAP features (frozen-model training)."""
    inputs = keras.Input((512,), name="gap_features")
    x = layers.Dense(
        dense_units, activation="relu",
        kernel_initializer=keras.initializers.HeNormal(seed=seed + 20), name="head_dense",
    )(inputs)
    x = layers.Dropout(dropout, seed=seed + 21, name="head_dropout")(x)
    outputs = layers.Dense(
        len(CLASS_CODES), activation="softmax",
        kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 22),
        name="class_scores",
    )(x)
    return keras.Model(inputs, outputs)


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.F1Score(average="macro", name="macro_f1"),
        ],
    )


def gap_features(block5_frozen, features):
    """Frozen block5 + GAP activations for cached block4 features."""
    gap_model = keras.Model(
        block5_frozen.input, block5_frozen.get_layer("global_pool").output
    )
    out = np.empty((len(features), 512), dtype=np.float32)
    for start in range(0, len(features), 256):
        batch = np.asarray(features[start:start + 256], dtype=np.float32)
        out[start:start + 256] = gap_model(batch, training=False).numpy()
    return out


class FeatureSequence(keras.utils.Sequence):
    """Batches from a float16 memmap of block4 features."""

    def __init__(self, features, targets, batch_size=BATCH, shuffle=True, seed=SEED):
        super().__init__()
        self.features = features
        self.targets = targets
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(targets))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.targets) / self.batch_size))

    def __getitem__(self, index):
        idx = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        x = np.asarray(self.features[idx], dtype=np.float32)
        y = keras.utils.to_categorical(self.targets[idx], len(CLASS_CODES))
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def predict_features(model, features):
    out = []
    for start in range(0, len(features), 256):
        batch = np.asarray(features[start:start + 256], dtype=np.float32)
        out.append(model(batch, training=False).numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------
# Training stages
# --------------------------------------------------------------------------

def train_frozen(backbone, features, splits, only_config=None):
    """Frozen feature extraction: train only the new head on GAP features."""
    train_labels = np.concatenate([labels(splits, "train")] * 2)
    val_labels = labels(splits, "validation")
    weights = class_weights(labels(splits, "train"))

    block5_frozen = build_block5_head(backbone, 128, 0.0, SEED, trainable_block5=False)
    log("Computing frozen block5 GAP features")
    gap_train = gap_features(block5_frozen, features["train"])
    gap_val = gap_features(block5_frozen, features["validation"])
    y_train = keras.utils.to_categorical(train_labels, len(CLASS_CODES))
    y_val = keras.utils.to_categorical(val_labels, len(CLASS_CODES))

    best = None
    started = perf_counter()
    candidates = [only_config] if only_config else [
        (d, dr) for d in HEAD_DENSE_CANDIDATES for dr in HEAD_DROPOUT_CANDIDATES
    ]
    for dense_units, dropout in candidates:
        if True:
            keras.utils.set_random_seed(SEED)
            head = build_head_only(dense_units, dropout, SEED)
            compile_model(head, 8e-4)
            checkpoint = CACHE / f"frozen_head_{dense_units}_{dropout}.weights.h5"
            history = head.fit(
                gap_train, y_train,
                validation_data=(gap_val, y_val),
                epochs=60, batch_size=64, class_weight=weights, shuffle=True,
                callbacks=[
                    keras.callbacks.ModelCheckpoint(
                        str(checkpoint), monitor="val_macro_f1", mode="max",
                        save_best_only=True, save_weights_only=True,
                    ),
                    keras.callbacks.EarlyStopping(
                        monitor="val_macro_f1", mode="max", patience=10,
                    ),
                    keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5,
                    ),
                ],
                verbose=0,
            ).history
            val_f1 = float(max(history["val_macro_f1"]))
            log(f"frozen head dense={dense_units} dropout={dropout}: "
                f"val macro F1 {val_f1:.4f} ({len(history['loss'])} epochs)")
            if best is None or val_f1 > best["validation_macro_f1"]:
                best = {
                    "dense_units": dense_units,
                    "dropout": dropout,
                    "validation_macro_f1": val_f1,
                    "best_epoch": int(np.argmax(history["val_macro_f1"])) + 1,
                    "history": {k: [float(v) for v in vals] for k, vals in history.items()},
                    "checkpoint": checkpoint,
                }
    best["training_seconds"] = perf_counter() - started
    log(f"Frozen model selected: dense={best['dense_units']} dropout={best['dropout']} "
        f"val macro F1 {best['validation_macro_f1']:.4f}")
    return best


def train_finetuned(backbone, features, splits, frozen):
    """Fine-tune block5_conv1/2/3 + head at a low learning rate."""
    train_labels = np.concatenate([labels(splits, "train")] * 2)
    val_labels = labels(splits, "validation")
    weights = class_weights(labels(splits, "train"))

    keras.utils.set_random_seed(SEED)
    model = build_block5_head(
        backbone, frozen["dense_units"], frozen["dropout"], SEED, trainable_block5=True
    )
    # Initialize the head from the frozen model's trained head.
    head = build_head_only(frozen["dense_units"], frozen["dropout"], SEED)
    head.load_weights(str(frozen["checkpoint"]))
    for layer_name in ("head_dense", "class_scores"):
        model.get_layer(layer_name).set_weights(head.get_layer(layer_name).get_weights())

    steps = int(np.ceil(len(train_labels) / BATCH))
    schedule = keras.optimizers.schedules.CosineDecay(
        FINETUNE_LR, decay_steps=FINETUNE_EPOCHS * steps, alpha=0.1
    )
    compile_model(model, schedule)
    checkpoint = CACHE / "finetuned_block5_head.weights.h5"
    train_seq = FeatureSequence(features["train"], train_labels)
    val_seq = FeatureSequence(features["validation"], val_labels, shuffle=False)
    started = perf_counter()
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=FINETUNE_EPOCHS,
        class_weight=weights,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                str(checkpoint), monitor="val_macro_f1", mode="max",
                save_best_only=True, save_weights_only=True,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_macro_f1", mode="max", patience=4,
            ),
            keras.callbacks.TerminateOnNaN(),
        ],
        verbose=2,
    ).history
    elapsed = perf_counter() - started
    result = {
        "validation_macro_f1": float(max(history["val_macro_f1"])),
        "best_epoch": int(np.argmax(history["val_macro_f1"])) + 1,
        "epochs_run": len(history["loss"]),
        "history": {k: [float(v) for v in vals] for k, vals in history.items()},
        "checkpoint": checkpoint,
        "training_seconds": elapsed,
    }
    log(f"Fine-tuned: val macro F1 {result['validation_macro_f1']:.4f} "
        f"best epoch {result['best_epoch']} in {elapsed:.0f}s")
    return result


# --------------------------------------------------------------------------
# Full model assembly, TFLite export, evaluation
# --------------------------------------------------------------------------

def build_full_model(backbone, dense_units, dropout, head_weights=None,
                     block5_head_checkpoint=None):
    """Full VGG16 classifier: preprocessed float input -> class scores."""
    inputs = keras.Input((SIZE, SIZE, 3), dtype="float32", name="preprocessed_image")
    x = backbone(inputs, training=False)
    # backbone output is block5_pool (5x5x512 at 160px)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(dense_units, activation="relu", name="head_dense")(x)
    x = layers.Dropout(dropout, name="head_dropout")(x)
    outputs = layers.Dense(len(CLASS_CODES), activation="softmax", name="class_scores")(x)
    model = keras.Model(inputs, outputs)
    if head_weights is not None:
        for layer_name, weights in head_weights.items():
            model.get_layer(layer_name).set_weights(weights)
    if block5_head_checkpoint is not None:
        # Load fine-tuned block5 + head weights via the block5-head model.
        block5_head = build_block5_head(backbone, dense_units, dropout, SEED, True)
        block5_head.load_weights(str(block5_head_checkpoint))
        for layer_name in ("block5_conv1", "block5_conv2", "block5_conv3",
                           "head_dense", "class_scores"):
            target = (backbone.get_layer(layer_name) if layer_name.startswith("block5")
                      else model.get_layer(layer_name))
            target.set_weights(block5_head.get_layer(layer_name).get_weights())
    return model


def export_tflite(model, path: Path):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range int8 weights
    path.write_bytes(converter.convert())
    log(f"Exported {path} ({path.stat().st_size / 2**20:.1f} MiB)")


def tflite_predict(path: Path, images_uint8, tta=True):
    """Predict with the shipped TFLite artifact; flip TTA exactly as app.py."""
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=4)
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    views = [lambda a: a]
    if tta:
        views += [lambda a: a[:, :, ::-1], lambda a: a[:, ::-1], lambda a: a[:, ::-1, ::-1]]
    total = None
    for view in views:
        scores = []
        for start in range(0, len(images_uint8), 32):
            batch = np.asarray(view(images_uint8[start:start + 32]), dtype=np.float32)
            batch = keras.applications.vgg16.preprocess_input(batch)
            interpreter.resize_tensor_input(input_detail["index"], batch.shape)
            interpreter.allocate_tensors()
            interpreter.set_tensor(input_detail["index"], batch)
            interpreter.invoke()
            scores.append(interpreter.get_tensor(output_detail["index"]).copy())
        view_scores = np.concatenate(scores)
        total = view_scores if total is None else total + view_scores
    return total / len(views)


def metric_bundle(truth, scores):
    predicted = np.argmax(scores, axis=1)
    report = classification_report(
        truth, predicted, labels=list(range(len(CLASS_CODES))),
        target_names=CLASS_CODES, output_dict=True, zero_division=0,
    )
    return {
        "test_loss": float(np.mean(
            tf.keras.losses.sparse_categorical_crossentropy(truth, scores))),
        "accuracy": float(np.mean(truth == predicted)),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {code: report[code] for code in CLASS_CODES},
        "confusion_matrix": confusion_matrix(
            truth, predicted, labels=list(range(len(CLASS_CODES)))).tolist(),
    }


def write_plots(result, output: Path):
    history = result["history"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    fig.patch.set_facecolor("white")
    for ax, metric, label in zip(axes, ["loss", "macro_f1"], ["Loss", "Macro F1"]):
        for prefix, series, color in [("", "Training", INK), ("val_", "Validation", SUCCESS)]:
            values = history[prefix + metric]
            ax.plot(range(1, len(values) + 1), values, label=series, color=color, marker=".")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
        ax.grid(alpha=0.25, color=BORDER)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        ax.legend(frameon=False)
    fig.suptitle(result["name"], color=INK)
    fig.savefig(output / "learning_curves.png", dpi=160, facecolor="white")
    plt.close(fig)

    cmap = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", SURFACE, "#A1A1AA", INK])
    fig, ax = plt.subplots(figsize=(5.3, 4.5), layout="constrained")
    fig.patch.set_facecolor("white")
    matrix = np.asarray(result["confusion_matrix"])
    ax.imshow(matrix, cmap=cmap)
    for i, j in np.ndindex(matrix.shape):
        color = "white" if matrix[i, j] > matrix.max() / 2 else INK
        weight = "bold" if i == j else "normal"
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color,
                fontsize=9, fontweight=weight)
    ticks = list(range(len(CLASS_CODES)))
    ax.set(xticks=ticks, xticklabels=CLASS_CODES, yticks=ticks, yticklabels=CLASS_CODES)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"{result['name']}\nHeld-out test set")
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    fig.savefig(output / "confusion_matrix.png", dpi=160, facecolor="white")
    plt.close(fig)


def write_architecture(model, output: Path, note: str):
    with (output / "architecture.txt").open("w", encoding="utf-8") as handle:
        handle.write(note + "\n\n")
        model.summary(print_fn=lambda line: print(line, file=handle))


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ham10000"))
    parser.add_argument("--stage", choices=["all", "extract", "train"], default="all")
    parser.add_argument("--frozen-config", default=None,
                        help="Train only this head config, e.g. 256,0.5 (default: search)")
    args = parser.parse_args()

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(SEED)

    splits = load_splits(args.data_dir)
    arrays = prepare_arrays(splits)
    features, extraction_seconds = extract_features(arrays)
    if args.stage == "extract":
        return

    backbone = build_backbone()
    only = None
    if args.frozen_config:
        dense_s, dropout_s = args.frozen_config.split(",")
        only = (int(dense_s), float(dropout_s))
    frozen = train_frozen(backbone, features, splits, only_config=only)
    finetuned = train_finetuned(backbone, features, splits, frozen)

    test_images = np.asarray(arrays["test"])
    test_labels = labels(splits, "test")
    val_labels = labels(splits, "validation")

    results_by_key = {}

    # --- Frozen model artifact + evaluation ---
    head = build_head_only(frozen["dense_units"], frozen["dropout"], SEED)
    head.load_weights(str(frozen["checkpoint"]))
    head_weights = {
        name: head.get_layer(name).get_weights() for name in ("head_dense", "class_scores")
    }
    frozen_full = build_full_model(
        backbone, frozen["dense_units"], frozen["dropout"], head_weights=head_weights
    )
    frozen_dir = ARTIFACTS / "vgg16_frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    export_tflite(frozen_full, frozen_dir / "model.tflite")
    frozen_scores_tta = tflite_predict(frozen_dir / "model.tflite", test_images, tta=True)
    frozen_scores_plain = tflite_predict(frozen_dir / "model.tflite", test_images, tta=False)
    # Pre-quantization Keras scores on original test images (cached features).
    block5_frozen = build_block5_head(
        backbone, frozen["dense_units"], frozen["dropout"], SEED, trainable_block5=False
    )
    for layer_name in ("head_dense", "class_scores"):
        block5_frozen.get_layer(layer_name).set_weights(head_weights[layer_name])
    frozen_keras_scores = predict_features(block5_frozen, features["test"])
    frozen_entry = {
        "key": "vgg16_frozen",
        "name": "VGG16 (frozen feature extraction)",
        "kind": "ImageNet-pretrained VGG16, backbone frozen, trained head",
        "image_size": SIZE,
        "parameters": int(frozen_full.count_params()),
        "trainable_parameters": int(
            512 * frozen["dense_units"] + frozen["dense_units"]
            + frozen["dense_units"] * len(CLASS_CODES) + len(CLASS_CODES)
        ),
        "best_epoch": frozen["best_epoch"],
        "validation_macro_f1": frozen["validation_macro_f1"],
        "training_seconds": frozen["training_seconds"],
        "history": frozen["history"],
        "artifact": "vgg16_frozen/model.tflite",
        "training": {
            "dense_units": frozen["dense_units"],
            "dropout": frozen["dropout"],
            "head_learning_rate": 8e-4,
            "class_weight_power": CLASS_WEIGHT_POWER,
            "label_smoothing": LABEL_SMOOTHING,
            "augmented_copies_per_image": 1,
            "tta": "original + horizontal flip + vertical flip + both flips",
            "quantization": "dynamic-range int8 weights (TFLite)",
            "keras_test_accuracy_no_tta": float(
                np.mean(test_labels == np.argmax(frozen_keras_scores, axis=1))),
            "keras_test_macro_f1_no_tta": metric_bundle(
                test_labels, frozen_keras_scores)["macro_f1"],
            "tflite_test_accuracy_no_tta": float(
                np.mean(test_labels == np.argmax(frozen_scores_plain, axis=1))),
        },
        **metric_bundle(test_labels, frozen_scores_tta),
    }
    write_plots(frozen_entry, frozen_dir)
    write_architecture(
        frozen_full, frozen_dir,
        "VGG16 frozen feature extraction: ImageNet-pretrained backbone fully frozen; "
        f"new head = GAP -> Dense({frozen['dense_units']}, ReLU) -> "
        f"Dropout({frozen['dropout']}) -> Dense(7, softmax). Input 160x160, "
        "VGG16 preprocessing (RGB->BGR, ImageNet mean subtraction). "
        "Shipped as dynamic-range-quantized model.tflite.",
    )
    results_by_key["vgg16_frozen"] = frozen_entry
    log(f"Frozen TFLite test (TTA): acc {frozen_entry['accuracy']:.4f} "
        f"macro F1 {frozen_entry['macro_f1']:.4f}")

    # --- Fine-tuned model artifact + evaluation ---
    finetuned_full = build_full_model(
        backbone, frozen["dense_units"], frozen["dropout"],
        block5_head_checkpoint=finetuned["checkpoint"],
    )
    finetuned_dir = ARTIFACTS / "vgg16_finetuned"
    finetuned_dir.mkdir(parents=True, exist_ok=True)
    export_tflite(finetuned_full, finetuned_dir / "model.tflite")
    ft_scores_tta = tflite_predict(finetuned_dir / "model.tflite", test_images, tta=True)
    ft_scores_plain = tflite_predict(finetuned_dir / "model.tflite", test_images, tta=False)
    block5_ft = build_block5_head(
        backbone, frozen["dense_units"], frozen["dropout"], SEED, trainable_block5=True
    )
    block5_ft.load_weights(str(finetuned["checkpoint"]))
    ft_keras_scores = predict_features(block5_ft, features["test"])
    # Validation TTA accuracy/F1 for the deployed artifact (reporting only).
    val_scores_tta = tflite_predict(
        finetuned_dir / "model.tflite", np.asarray(arrays["validation"]), tta=True)
    val_bundle = metric_bundle(val_labels, val_scores_tta)
    finetuned_entry = {
        "key": "vgg16_finetuned",
        "name": "VGG16 (fine-tuned)",
        "kind": "ImageNet-pretrained VGG16, block 5 fine-tuned at low learning rate",
        "image_size": SIZE,
        "parameters": int(finetuned_full.count_params()),
        "trainable_parameters": int(sum(
            np.prod(v.shape) for v in block5_ft.trainable_variables)),
        "best_epoch": finetuned["best_epoch"],
        "epochs_run": finetuned["epochs_run"],
        "validation_macro_f1": finetuned["validation_macro_f1"],
        "validation_accuracy_tta": val_bundle["accuracy"],
        "validation_macro_f1_tta": val_bundle["macro_f1"],
        "training_seconds": finetuned["training_seconds"],
        "history": finetuned["history"],
        "artifact": "vgg16_finetuned/model.tflite",
        "training": {
            "unfrozen_layers": ["block5_conv1", "block5_conv2", "block5_conv3"],
            "frozen_layers": "block1-block4 (all convolutions)",
            "learning_rate": FINETUNE_LR,
            "schedule": "cosine decay to 10% over max epochs",
            "dense_units": frozen["dense_units"],
            "dropout": frozen["dropout"],
            "class_weight_power": CLASS_WEIGHT_POWER,
            "label_smoothing": LABEL_SMOOTHING,
            "augmented_copies_per_image": 1,
            "tta": "original + horizontal flip + vertical flip + both flips",
            "quantization": "dynamic-range int8 weights (TFLite)",
            "keras_test_accuracy_no_tta": float(
                np.mean(test_labels == np.argmax(ft_keras_scores, axis=1))),
            "keras_test_macro_f1_no_tta": metric_bundle(
                test_labels, ft_keras_scores)["macro_f1"],
            "tflite_test_accuracy_no_tta": float(
                np.mean(test_labels == np.argmax(ft_scores_plain, axis=1))),
        },
        **metric_bundle(test_labels, ft_scores_tta),
    }
    write_plots(finetuned_entry, finetuned_dir)
    write_architecture(
        finetuned_full, finetuned_dir,
        "VGG16 fine-tuned: blocks 1-4 frozen at ImageNet weights; "
        "block5_conv1/2/3 fine-tuned on HAM10000 at low learning rate "
        f"({FINETUNE_LR:g}, cosine decay) with the classification head "
        f"(GAP -> Dense({frozen['dense_units']}, ReLU) -> Dropout({frozen['dropout']}) "
        "-> Dense(7, softmax)). Input 160x160, VGG16 preprocessing "
        "(RGB->BGR, ImageNet mean subtraction). Shipped as "
        "dynamic-range-quantized model.tflite; this is the deployed demo model.",
    )
    results_by_key["vgg16_finetuned"] = finetuned_entry
    log(f"Fine-tuned TFLite test (TTA): acc {finetuned_entry['accuracy']:.4f} "
        f"macro F1 {finetuned_entry['macro_f1']:.4f}")

    # --- Merge with the existing custom CNN entry into results.json ---
    previous = json.loads((ARTIFACTS / "results.json").read_text(encoding="utf-8"))
    baseline = next(m for m in previous["models"] if m["key"] == "baseline")
    baseline = dict(baseline)
    baseline["name"] = "Custom CNN"
    baseline["kind"] = "Custom CNN trained from scratch"
    baseline["image_size"] = 96
    baseline["artifact"] = "baseline/model.keras"
    models = [baseline, results_by_key["vgg16_frozen"], results_by_key["vgg16_finetuned"]]
    bundle = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "allocation": "TL-02",
        "classes": list(CLASS_CODES),
        "selected_model": "vgg16_finetuned",
        "seed": SEED,
        "split": previous["split"],
        "demo_images": previous["demo_images"],
        "feature_extraction_seconds": extraction_seconds,
        "models": models,
    }
    (ARTIFACTS / "results.json").write_text(
        json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(models).loc[:, [
        "name", "test_loss", "training_seconds", "accuracy", "macro_precision",
        "macro_recall", "macro_f1", "validation_macro_f1", "best_epoch", "parameters",
    ]].to_csv(ARTIFACTS / "comparison.csv", index=False)
    log("Wrote artifacts/results.json and artifacts/comparison.csv (3 models)")
    for model in models:
        log(f"{model['name']}: acc {model['accuracy']:.4f} macro F1 {model['macro_f1']:.4f} "
            f"val F1 {model['validation_macro_f1']:.4f}")


if __name__ == "__main__":
    main()

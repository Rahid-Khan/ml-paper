"""Train the production transfer-learning model and integrate it into artifacts/.

The production model is an EfficientNetV2B0 whose backbone starts from
ImageNet-pretrained weights and is fine-tuned on HAM10000. It is NOT trained
from scratch; the three custom CNNs from train.py remain the from-scratch
comparison. Training reuses the exact lesion-level split recorded in
artifacts/splits.csv (seed 342) so the held-out test comparison against the
custom CNNs is fair, and the test set is evaluated once, after checkpoint
selection on validation macro F1.

Example (from the repository root, dataset under data/ham10000):

    python train_production.py --data-dir data/ham10000 --artifacts artifacts

This writes artifacts/efficientnet/{model.keras,architecture.txt,
learning_curves.png,confusion_matrix.png} and updates artifacts/results.json
and artifacts/comparison.csv. The production model becomes the selected demo
model only if its validation macro F1 beats the baseline CNN's.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import classification_report
import tensorflow as tf

from lesionlab.config import CLASS_CODES, MODEL_INFO, PRODUCTION_MODEL
from lesionlab.data import read_metadata, split_metadata
from lesionlab.images import model_pixels
from lesionlab.model import (
    build_production_model,
    compile_production_model,
    unfreeze_backbone,
)
from train import evaluate, write_plots


def load_arrays(frame: pd.DataFrame, size: int):
    """Decode a split once into uint8 pixels (same preprocessing as the app)."""
    pixels = np.empty((len(frame), size, size, 3), dtype=np.uint8)
    for index, path in enumerate(frame["path"]):
        with Image.open(path) as image:
            pixels[index] = model_pixels(ImageOps.exif_transpose(image).convert("RGB"), size)
    labels = tf.keras.utils.to_categorical(
        frame["class_index"].to_numpy(dtype=np.int32), len(CLASS_CODES)
    ).astype(np.float32)
    return pixels, labels


def predict_scores(model, pixels, batch_size, tta=False):
    """Softmax scores; with tta, average the image and its two flips."""
    dataset = tf.data.Dataset.from_tensor_slices(pixels).batch(batch_size)
    scores = model.predict(dataset, verbose=0)
    if tta:
        for flipped in (pixels[:, :, ::-1], pixels[:, ::-1]):
            dataset = tf.data.Dataset.from_tensor_slices(
                np.ascontiguousarray(flipped)).batch(batch_size)
            scores = scores + model.predict(dataset, verbose=0)
        scores /= 3.0
    return scores


def make_dataset(pixels, labels, batch_size, seed, training):
    dataset = tf.data.Dataset.from_tensor_slices((pixels, labels))
    if training:
        dataset = dataset.shuffle(len(pixels), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(2)


def verify_split(splits, artifacts: Path):
    """Refuse to train unless the split matches the recorded experiment."""
    recorded_path = artifacts / "splits.csv"
    if recorded_path.is_file():
        recorded = pd.read_csv(recorded_path, dtype="string")
        expected = dict(zip(recorded["image_id"], recorded["split"]))
        actual = {
            image_id: name
            for name, split in splits.items()
            for image_id in split["image_id"]
        }
        if actual != expected:
            raise ValueError(
                "Regenerated split does not match artifacts/splits.csv; "
                "aborting so the test comparison stays fair."
            )
    results_path = artifacts / "results.json"
    if results_path.is_file():
        recorded = json.loads(results_path.read_text(encoding="utf-8"))
        for name, split in splits.items():
            summary = recorded["split"][name]
            if len(split) != summary["images"] or split["lesion_id"].nunique() != summary["lesions"]:
                raise ValueError(f"{name} split size does not match results.json.")
            for code in CLASS_CODES:
                if int((split["dx"] == code).sum()) != summary["classes"][code]:
                    raise ValueError(f"{name} class count for {code} does not match results.json.")


def fit_stage(model, datasets, epochs, checkpoint, patience, class_weight, label):
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_macro_f1", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=patience
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1", mode="max", factor=0.5, patience=2, min_lr=1e-6
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    print(f"\n{label}: up to {epochs} epochs", flush=True)
    history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
    ).history
    if not all(np.isfinite(values).all() for values in history.values()):
        raise ValueError(f"{label} produced non-finite training metrics.")
    return {key: [float(value) for value in values] for key, values in history.items()}


def run(args):
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(args.seed)

    frame = read_metadata(args.data_dir)
    if len(frame) != 10015:
        raise ValueError(f"Expected 10,015 HAM10000 images, found {len(frame)}.")
    splits = split_metadata(frame, args.seed)
    verify_split(splits, args.artifacts)
    print(
        "Split verified against artifacts: "
        + ", ".join(f"{name}={len(split)}" for name, split in splits.items()),
        flush=True,
    )

    counts = splits["train"]["class_index"].value_counts()
    # Inverse-frequency class weights; power 0.5 is the square-root rule
    # used by train.py, higher powers weight rare classes more strongly.
    weights = (len(splits["train"]) / (len(CLASS_CODES) * counts)) ** args.class_weight_power
    weights /= (weights * counts).sum() / counts.sum()
    class_weight = {int(key): float(value) for key, value in weights.items()}
    print("Class weights:", {CLASS_CODES[k]: round(v, 3) for k, v in class_weight.items()})

    arrays = {name: load_arrays(split, args.image_size) for name, split in splits.items()}
    datasets = {
        name: make_dataset(*arrays[name], args.batch_size, args.seed, name == "train")
        for name in ("train", "validation")
    }

    model = build_production_model(args.image_size, args.seed, dropout=args.dropout)
    output = args.artifacts / PRODUCTION_MODEL
    output.mkdir(parents=True, exist_ok=True)
    with (output / "architecture.txt").open("w", encoding="utf-8") as summary:
        model.summary(print_fn=lambda line: print(line, file=summary))

    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="lesionlab-production-") as scratch:
        scratch = Path(scratch)
        # Stage 1: train only the new head with the backbone frozen.
        compile_production_model(model, args.head_lr, args.label_smoothing)
        head_history = fit_stage(
            model, datasets, args.head_epochs, scratch / "head.keras",
            patience=3, class_weight=class_weight,
            label="Stage 1 (frozen backbone, head warmup)",
        )
        # Stage 2: fine-tune the top backbone blocks at a low learning rate,
        # keeping every BatchNormalization layer frozen.
        trainable = unfreeze_backbone(model, args.unfreeze_fraction)
        print(f"Fine-tuning {trainable} backbone layers (BatchNorm frozen).", flush=True)
        compile_production_model(model, args.finetune_lr, args.label_smoothing)
        finetune_history = fit_stage(
            model, datasets, args.finetune_epochs, scratch / "finetune.keras",
            patience=6, class_weight=class_weight,
            label="Stage 2 (fine-tuning top backbone blocks)",
        )
        training_seconds = perf_counter() - started

        head_best = max(head_history["val_macro_f1"])
        finetune_best = max(finetune_history["val_macro_f1"])
        winner = "finetune" if finetune_best >= head_best else "head"
        print(
            f"Best validation macro F1: head={head_best:.4f}, "
            f"fine-tune={finetune_best:.4f}; keeping {winner} checkpoint.",
            flush=True,
        )
        # Re-save without optimizer state: roughly halves the file size for
        # GitHub/Streamlit Cloud and does not change predictions.
        winner_model = tf.keras.models.load_model(
            scratch / f"{winner}.keras", compile=False)
        winner_model.save(output / "model.keras")
        del winner_model

    history = {
        key: head_history[key] + finetune_history[key]
        for key in head_history
        if key in finetune_history
    }
    best_epoch = int(np.argmax(history["val_macro_f1"])) + 1
    result = {
        "key": PRODUCTION_MODEL,
        "name": MODEL_INFO[PRODUCTION_MODEL]["name"],
        "kind": MODEL_INFO[PRODUCTION_MODEL]["kind"],
        "image_size": args.image_size,
        "parameters": model.count_params(),
        "best_epoch": best_epoch,
        "validation_macro_f1": float(max(history["val_macro_f1"])),
        "training_seconds": training_seconds,
        "history": history,
        "training": {
            "backbone": "EfficientNetV2B0",
            "pretrained_weights": "ImageNet (transfer learning, not from scratch)",
            "head_epochs_run": len(head_history["val_macro_f1"]),
            "finetune_epochs_run": len(finetune_history["val_macro_f1"]),
            "head_learning_rate": args.head_lr,
            "finetune_learning_rate": args.finetune_lr,
            "unfreeze_fraction": args.unfreeze_fraction,
            "batch_size": args.batch_size,
            "dropout": args.dropout,
            "label_smoothing": args.label_smoothing,
            "class_weights": f"inverse frequency to power {args.class_weight_power} "
                             "(0.5 = square-root rule in train.py)",
            "augmentation": "flips, rotation, zoom, translation, contrast, brightness",
            "checkpoint_selection": "validation macro F1",
            "tta": bool(args.tta),
            "seed": args.seed,
        },
    }

    # Validation metrics of the selected checkpoint (selection metric, so
    # optimistic) and the single held-out test evaluation.
    best = tf.keras.models.load_model(output / "model.keras", compile=False)
    val_scores = predict_scores(
        best, arrays["validation"][0], args.batch_size, tta=args.tta
    )
    val_truth = splits["validation"]["class_index"].to_numpy(dtype=np.int32)
    val_report = classification_report(
        val_truth, np.argmax(val_scores, axis=1), labels=list(range(len(CLASS_CODES))),
        target_names=CLASS_CODES, output_dict=True, zero_division=0,
    )
    result["validation_accuracy"] = float(np.mean(val_truth == np.argmax(val_scores, axis=1)))
    result["validation_macro_precision"] = val_report["macro avg"]["precision"]
    result["validation_macro_recall"] = val_report["macro avg"]["recall"]
    # Argmax-based macro F1, matching the sklearn test metric. The history
    # "validation_macro_f1" above is the Keras F1Score (0.5 threshold) used
    # for checkpoint selection, the same definition as the custom CNN runs.
    result["validation_macro_f1_argmax"] = val_report["macro avg"]["f1-score"]

    truth = splits["test"]["class_index"].to_numpy(dtype=np.int32)
    if args.tta:
        # Same flip-averaged inference as the app; disclosed in results.json.
        from sklearn.metrics import confusion_matrix

        scores = predict_scores(best, arrays["test"][0], args.batch_size, tta=True)
        predicted = np.argmax(scores, axis=1)
        report = classification_report(
            truth, predicted, labels=list(range(len(CLASS_CODES))),
            target_names=CLASS_CODES, output_dict=True, zero_division=0,
        )
        result.update({
            "test_loss": float(np.mean(
                tf.keras.losses.sparse_categorical_crossentropy(truth, scores))),
            "accuracy": float(np.mean(truth == predicted)),
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
            "per_class": {code: report[code] for code in CLASS_CODES},
            "confusion_matrix": confusion_matrix(
                truth, predicted, labels=list(range(len(CLASS_CODES)))).tolist(),
        })
    else:
        test_dataset = make_dataset(*arrays["test"], args.batch_size, args.seed, False)
        evaluate(best, test_dataset, truth, result)
    write_plots(result, output)
    print(
        f"Test (evaluated once): accuracy={result['accuracy']:.4f}, "
        f"macro F1={result['macro_f1']:.4f}, loss={result['test_loss']:.4f}",
        flush=True,
    )

    # Integrate into results.json / comparison.csv alongside the custom CNNs.
    results_path = args.artifacts / "results.json"
    bundle = json.loads(results_path.read_text(encoding="utf-8"))
    bundle["models"] = [m for m in bundle["models"] if m["key"] != PRODUCTION_MODEL]
    bundle["models"].append(result)
    baseline = next(m for m in bundle["models"] if m["key"] == "baseline")
    if result["validation_macro_f1"] > baseline["validation_macro_f1"]:
        bundle["selected_model"] = PRODUCTION_MODEL
    bundle["production_updated_utc"] = datetime.now(timezone.utc).isoformat()
    results_path.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(bundle["models"]).loc[:, [
        "name", "test_loss", "training_seconds", "accuracy", "macro_precision",
        "macro_recall", "macro_f1", "validation_macro_f1", "best_epoch", "parameters",
    ]].to_csv(args.artifacts / "comparison.csv", index=False)
    print(f"Selected demo model: {bundle['selected_model']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ham10000"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=342)
    parser.add_argument("--head-epochs", type=int, default=6)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--head-lr", type=float, default=2e-3)
    parser.add_argument("--finetune-lr", type=float, default=1.5e-4)
    parser.add_argument("--unfreeze-fraction", type=float, default=0.6)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weight-power", type=float, default=0.75)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                        help="Flip-averaged test-time augmentation in app and evaluation.")
    args = parser.parse_args()
    if not (args.artifacts / "results.json").is_file():
        parser.error("artifacts/results.json not found; run train.py first.")
    run(args)


if __name__ == "__main__":
    main()

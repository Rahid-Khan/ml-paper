"""Train the custom CNN baseline on the shared HAM10000 split (TL-02)."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from time import perf_counter
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image, ImageOps
import tensorflow as tf

from lesionlab.config import CLASS_CODES, EXPERIMENTS
from lesionlab.data import image_dataset, read_metadata, split_metadata
from lesionlab.model import build_model


def write_plots(result, output):
    name = result["name"]
    history = result["history"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for ax, metric, label in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
        for prefix, series, color in [
            ("", "Training", "#176D57"), ("val_", "Validation", "#A05D26")
        ]:
            values = history[prefix + metric]
            ax.plot(range(1, len(values) + 1), values, label=series, color=color, marker=".")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(name)
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.3, 4.5), layout="constrained")
    matrix = np.asarray(result["confusion_matrix"])
    ax.imshow(matrix, cmap="Greens")
    for i, j in np.ndindex(matrix.shape):
        color = "white" if matrix[i, j] > matrix.max() / 2 else "#18302A"
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)
    ticks = list(range(len(CLASS_CODES)))
    ax.set(xticks=ticks, xticklabels=CLASS_CODES, yticks=ticks, yticklabels=CLASS_CODES)
    ax.set(xlabel="Predicted class", ylabel="True class", title=f"{name}\nHeld-out test set")
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def write_dataset_figure(train, output):
    figure, axes = plt.subplots(1, len(CLASS_CODES), figsize=(10.5, 2), layout="constrained")
    for axis, code in zip(axes, CLASS_CODES):
        examples = train[train["dx"] == code]
        sample = examples.iloc[len(examples) // 2]
        with Image.open(sample["path"]) as image:
            axis.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        axis.set_title(code)
        axis.set_axis_off()
    figure.savefig(output / "training_examples.png", dpi=160)
    plt.close(figure)


def write_demo_images(test, output):
    directory = output / "examples"
    directory.mkdir()
    samples = {}
    for code in CLASS_CODES:
        examples = test[test["dx"] == code]
        sample = examples.iloc[len(examples) // 2]
        with Image.open(sample["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((640, 640))
            image.save(directory / f"{code}.jpg", quality=92)
        samples[code] = str(sample["image_id"])
    return samples


def fit_variant(variant, datasets, output, args, class_weight):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed)
    label = EXPERIMENTS[variant][0]
    model = build_model(variant, args.image_size, args.learning_rate, args.seed)
    output.mkdir()
    checkpoint = output / "model.keras"
    with (output / "architecture.txt").open("w", encoding="utf-8") as summary:
        model.summary(print_fn=lambda line: print(line, file=summary))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_macro_f1", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=5),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    print(f"\nTraining {label}", flush=True)
    started = perf_counter()
    history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        shuffle=False,
        verbose=2,
    ).history
    if not all(np.isfinite(values).all() for values in history.values()):
        raise ValueError(f"{label} produced non-finite training metrics.")
    training_seconds = perf_counter() - started
    best = tf.keras.models.load_model(checkpoint, compile=False)
    return best, {
        "key": variant,
        "name": label,
        "parameters": best.count_params(),
        "best_epoch": int(np.argmax(history["val_macro_f1"])) + 1,
        "validation_macro_f1": float(max(history["val_macro_f1"])),
        "training_seconds": training_seconds,
        "history": {key: [float(value) for value in values] for key, values in history.items()},
    }


def evaluate(model, dataset, truth, result):
    scores = model.predict(dataset, verbose=0)
    predicted = np.argmax(scores, axis=1)
    labels = range(len(CLASS_CODES))
    report = classification_report(
        truth, predicted, labels=list(labels), target_names=CLASS_CODES,
        output_dict=True, zero_division=0,
    )
    result.update({
        "test_loss": float(np.mean(tf.keras.losses.sparse_categorical_crossentropy(truth, scores))),
        "accuracy": float(np.mean(truth == predicted)),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {code: report[code] for code in CLASS_CODES},
        "confusion_matrix": confusion_matrix(truth, predicted, labels=list(labels)).tolist(),
    })


def run(args, output):
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    frame = read_metadata(args.data_dir)
    splits = split_metadata(frame, args.seed)
    counts = splits["train"]["class_index"].value_counts()
    # Square-root inverse frequency moderates extreme weights for rare classes.
    weights = np.sqrt(len(splits["train"]) / (len(CLASS_CODES) * counts))
    weights /= (weights * counts).sum() / counts.sum()
    class_weight = {int(key): float(value) for key, value in weights.items()}

    results = []
    for variant in EXPERIMENTS:
        # Every variant starts with fresh caches and the same seeded shuffle stream.
        datasets = {
            name: image_dataset(
                splits[name], args.image_size, args.batch_size, args.seed,
                name == "train", args.cache_images,
            )
            for name in ("train", "validation")
        }
        model, result = fit_variant(variant, datasets, output / variant, args, class_weight)
        results.append(result)
        del model, datasets
    selected = max(results, key=lambda result: result["validation_macro_f1"])
    truth = splits["test"]["class_index"].to_numpy(dtype=np.int32)
    test_dataset = image_dataset(
        splits["test"], args.image_size, args.batch_size, args.seed, cache=args.cache_images
    )
    for result in results:
        directory = output / result["key"]
        model = tf.keras.models.load_model(directory / "model.keras", compile=False)
        evaluate(model, test_dataset, truth, result)
        write_plots(result, directory)

    split_rows = []
    split_summary = {}
    for name, split in splits.items():
        split_rows.append(split[["image_id", "lesion_id", "dx"]].assign(split=name))
        split_summary[name] = {
            "images": len(split),
            "lesions": int(split["lesion_id"].nunique()),
            "classes": {code: int((split["dx"] == code).sum()) for code in CLASS_CODES},
        }
    pd.concat(split_rows).to_csv(output / "splits.csv", index=False)
    write_dataset_figure(splits["train"], output)
    pd.DataFrame(results).loc[:, [
        "name", "test_loss", "training_seconds", "accuracy", "macro_precision",
        "macro_recall", "macro_f1", "validation_macro_f1", "best_epoch", "parameters"
    ]].to_csv(output / "comparison.csv", index=False)
    bundle = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classes": list(CLASS_CODES),
        "selected_model": selected["key"],
        "image_size": args.image_size,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "threads": args.threads,
        "cache_images": args.cache_images,
        "tensorflow_version": tf.__version__,
        "devices": [device.name for device in tf.config.list_physical_devices()],
        "split": split_summary,
        "demo_images": write_demo_images(splits["test"], output),
        "models": results,
    }
    (output / "results.json").write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSelected by validation macro F1: {selected['name']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ham10000"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=342)
    parser.add_argument("--cache-images", action="store_true", help="Cache resized images in RAM.")
    args = parser.parse_args()
    if not 32 <= args.image_size <= 512 or min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Use an image size of 32–512 and positive epochs, batch size and thread count.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Use a finite positive learning rate.")
    if args.output.exists():
        parser.error("The output path already exists. Choose a new directory to preserve the previous run.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = args.output.parent / f".run-{uuid4().hex}"
    stage.mkdir()
    try:
        run(args, stage)
        stage.rename(args.output)
    except (OSError, ValueError, tf.errors.OpError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    main()

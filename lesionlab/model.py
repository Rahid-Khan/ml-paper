"""Compact convolutional networks initialized from scratch."""

from tensorflow import keras
from keras import layers

from .config import CLASS_CODES, EXPERIMENTS


def build_model(variant: str, size: int, learning_rate: float, seed: int) -> keras.Model:
    _, augmentation, dropout = EXPERIMENTS[variant]
    inputs = keras.Input((size, size, 3), dtype="uint8", name="dermoscopy_image")
    x = layers.Rescaling(1 / 255.0)(inputs)
    if augmentation:
        x = keras.Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical", seed=seed),
                layers.RandomRotation(0.08, fill_mode="reflect", seed=seed + 1),
                layers.RandomZoom(0.10, fill_mode="reflect", seed=seed + 2),
            ],
            name="augmentation",
        )(x)

    for index, filters in enumerate((24, 48, 96, 128), start=1):
        x = layers.Conv2D(
            filters,
            3,
            strides=2 if index == 1 else 1,
            padding="same",
            use_bias=False,
            kernel_initializer=keras.initializers.HeNormal(seed=seed + 10 + index),
            name=f"conv_{index}",
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        if index < 4:
            x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(
        96, activation="relu", kernel_initializer=keras.initializers.HeNormal(seed=seed + 20)
    )(x)
    if dropout:
        x = layers.Dropout(dropout, seed=seed + 21)(x)
    outputs = layers.Dense(
        len(CLASS_CODES),
        activation="softmax",
        kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 22),
        name="class_scores",
    )(x)
    model = keras.Model(inputs, outputs, name=variant)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.F1Score(average="macro", name="macro_f1"),
        ],
    )
    return model

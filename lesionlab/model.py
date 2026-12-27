"""Custom CNN trained from scratch (the TL-02 comparison baseline).

The VGG16 transfer-learning models are built and trained by
train_vgg16.py and shipped as quantized TFLite artifacts; they are not
constructed here.
"""

from tensorflow import keras
from keras import layers

from .config import CLASS_CODES


def build_model(variant: str, size: int, learning_rate: float, seed: int) -> keras.Model:
    """Four-block custom CNN: 24/48/96/128 filters, GAP, 96-unit dense head."""
    if variant != "baseline":
        raise ValueError(f"Unknown custom CNN variant: {variant}")
    inputs = keras.Input((size, size, 3), dtype="uint8", name="dermoscopy_image")
    x = layers.Rescaling(1 / 255.0)(inputs)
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

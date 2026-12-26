"""Custom CNNs initialized from scratch, plus the transfer-learning model."""

from tensorflow import keras
from keras import layers

from .config import CLASS_CODES, EXPERIMENTS, PRODUCTION_MODEL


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


def build_production_model(size: int, seed: int, dropout: float = 0.35) -> keras.Model:
    """EfficientNetV2B0 transfer-learning classifier for the public demo.

    The backbone is initialized with ImageNet-pretrained weights (this model
    is NOT trained from scratch) and fine-tuned on HAM10000 by
    train_production.py. Keras' EfficientNetV2 includes its input rescaling
    and normalization, so it expects float pixels in the [0, 255] range; the
    augmentation layers below therefore also operate in that range and are
    inactive at inference time.
    """
    inputs = keras.Input((size, size, 3), dtype="uint8", name="dermoscopy_image")
    x = layers.Rescaling(1.0, name="to_float")(inputs)
    x = keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.12, fill_mode="reflect", seed=seed + 1),
            layers.RandomZoom((-0.15, 0.05), fill_mode="reflect", seed=seed + 2),
            layers.RandomTranslation(0.08, 0.08, fill_mode="reflect", seed=seed + 3),
            layers.RandomContrast(0.20, seed=seed + 4),
            layers.RandomBrightness(0.20, value_range=(0, 255), seed=seed + 5),
        ],
        name="augmentation",
    )(x)
    backbone = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(size, size, 3),
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(
        256,
        activation="relu",
        kernel_initializer=keras.initializers.HeNormal(seed=seed + 20),
        name="head_dense",
    )(x)
    if dropout:
        x = layers.Dropout(dropout, seed=seed + 21, name="head_dropout")(x)
    outputs = layers.Dense(
        len(CLASS_CODES),
        activation="softmax",
        kernel_initializer=keras.initializers.GlorotUniform(seed=seed + 22),
        name="class_scores",
    )(x)
    return keras.Model(inputs, outputs, name=PRODUCTION_MODEL)


def compile_production_model(model: keras.Model, learning_rate: float,
                             label_smoothing: float = 0.05) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.F1Score(average="macro", name="macro_f1"),
        ],
    )


def unfreeze_backbone(model: keras.Model, fraction: float) -> int:
    """Unfreeze the top `fraction` of backbone layers, keeping BatchNorm frozen.

    Returns the number of backbone layers made trainable.
    """
    backbone = next(
        layer for layer in model.layers if isinstance(layer, keras.Model)
        and layer.name.startswith("efficientnet")
    )
    backbone.trainable = True
    cutoff = int(len(backbone.layers) * (1.0 - fraction))
    trainable = 0
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= cutoff and not isinstance(
            layer, layers.BatchNormalization
        )
        trainable += bool(layer.trainable)
    return trainable

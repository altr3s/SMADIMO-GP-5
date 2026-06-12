import math

import tensorflow as tf


def build_mlp(input_dim, num_classes, cfg):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))

    l2 = cfg.get("l2", 0.0)
    reg = tf.keras.regularizers.l2(l2) if l2 else None
    dropouts = cfg.get("dropout_rates", [])

    for i, units in enumerate(cfg["hidden_units"]):
        model.add(tf.keras.layers.Dense(units, kernel_regularizer=reg))
        if cfg.get("batch_norm", False):
            model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Activation(cfg["activation"]))
        if i < len(dropouts) and dropouts[i] > 0:
            model.add(tf.keras.layers.Dropout(dropouts[i]))

    model.add(tf.keras.layers.Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(cfg["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_entity_embedding_model(cat_sizes, num_numeric, num_classes, cfg):
    inputs = []
    encoded = []

    for col, size in cat_sizes.items():
        inp = tf.keras.Input(shape=(1,), name=f"{col}_input")
        emb_dim = max(2, min(50, math.ceil(math.sqrt(size))))
        x = tf.keras.layers.Embedding(size, emb_dim, name=f"{col}_emb")(inp)
        x = tf.keras.layers.Flatten()(x)
        inputs.append(inp)
        encoded.append(x)

    num_input = tf.keras.Input(shape=(num_numeric,), name="numeric_input")
    inputs.append(num_input)
    encoded.append(num_input)

    x = tf.keras.layers.Concatenate()(encoded)
    dropouts = cfg.get("dropout_rates", [])
    reg = tf.keras.regularizers.l2(cfg.get("l2", 0.0)) if cfg.get("l2", 0.0) else None

    for i, units in enumerate(cfg["hidden_units"]):
        x = tf.keras.layers.Dense(units, kernel_regularizer=reg)(x)
        if cfg.get("batch_norm", False):
            x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation(cfg["activation"])(x)
        if i < len(dropouts) and dropouts[i] > 0:
            x = tf.keras.layers.Dropout(dropouts[i])(x)

    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(cfg["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


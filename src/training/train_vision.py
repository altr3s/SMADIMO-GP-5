import argparse
import json
from pathlib import Path

import mlflow
import mlflow.keras
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

from src.models.cnn import build_cnn_model


config_path = "configs/vision.yaml"

parser = argparse.ArgumentParser()
parser.add_argument("--experiment", required=True)
args = parser.parse_args()

with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

if args.experiment not in config["experiments"]:
    raise ValueError(f"Нет эксперимента {args.experiment}")

np.random.seed(config["project"]["seed"])
tf.keras.utils.set_random_seed(config["project"]["seed"])

processed_dir = Path(config["paths"]["processed_dir"])
train_df = pd.read_csv(processed_dir / "vision_train.csv")
val_df = pd.read_csv(processed_dir / "vision_val.csv")
test_df = pd.read_csv(processed_dir / "vision_test.csv")

labels = pd.concat(
    [
        train_df[["target_label", "target_name"]],
        val_df[["target_label", "target_name"]],
        test_df[["target_label", "target_name"]],
    ]
).drop_duplicates()
class_names = [x["target_name"] for x in labels.sort_values("target_label").to_dict("records")]

exp_cfg = config["experiments"][args.experiment]
image_size = tuple(config["training"]["image_size"])
batch_size = config["training"]["batch_size"]
run_dir = Path(config["paths"]["reports_dir"]) / "artifacts" / "vision" / args.experiment
run_dir.mkdir(parents=True, exist_ok=True)


def make_ds(df, shuffle=False):
    paths = df["image_path"].astype(str).values
    y = df["target_label"].astype("int32").values
    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    if shuffle:
        ds = ds.shuffle(min(len(df), 10000), seed=config["project"]["seed"])

    def read_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, image_size)
        return tf.cast(image, tf.float32), label

    return ds.map(read_image).batch(batch_size).prefetch(tf.data.AUTOTUNE)


train_ds = make_ds(train_df, shuffle=True)
val_ds = make_ds(val_df)
test_ds = make_ds(test_df)

mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
mlflow.set_experiment(config["mlflow"]["experiment_name"])

with mlflow.start_run(run_name=args.experiment):
    params = {
        "experiment": args.experiment,
        "image_size": str(image_size),
        "batch_size": batch_size,
    }
    for k, v in exp_cfg.items():
        params[k] = str(v)
    mlflow.log_params(params)

    model = build_cnn_model(exp_cfg, image_size, len(class_names))

    classes = np.sort(train_df["target_label"].unique())
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["target_label"].values,
    )
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config["training"]["patience"],
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=config["training"]["reduce_lr_patience"],
            factor=0.5,
            min_lr=1e-7,
        ),
        tf.keras.callbacks.LambdaCallback(
            on_epoch_end=lambda epoch, logs: [
                mlflow.log_metric(name, float(value), step=epoch)
                for name, value in (logs or {}).items()
            ]
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config["training"]["epochs"],
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    val_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
    test_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    y_val = val_df["target_label"].values
    y_test = test_df["target_label"].values

    val_pr, val_rec, val_f1, _ = precision_recall_fscore_support(
        y_val, val_pred, average="macro", zero_division=0
    )
    test_pr, test_rec, test_f1, _ = precision_recall_fscore_support(
        y_test, test_pred, average="macro", zero_division=0
    )
    metrics = {
        "val_accuracy": accuracy_score(y_val, val_pred),
        "val_precision_macro": val_pr,
        "val_recall_macro": val_rec,
        "val_f1_macro": val_f1,
        "test_accuracy": accuracy_score(y_test, test_pred),
        "test_precision_macro": test_pr,
        "test_recall_macro": test_rec,
        "test_f1_macro": test_f1,
    }
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

    model_path = run_dir / f"{args.experiment}.keras"
    history_path = run_dir / "history.csv"
    metrics_path = run_dir / "metrics.json"
    cm_path = run_dir / "confusion_matrix.csv"
    errors_path = run_dir / "misclassified_examples.csv"

    model.save(model_path)
    pd.DataFrame(history.history).to_csv(history_path, index=False)
    pd.DataFrame(confusion_matrix(y_test, test_pred), index=class_names, columns=class_names).to_csv(cm_path)

    errors = test_df.copy()
    errors["predicted_label"] = test_pred
    errors["predicted_name"] = errors["predicted_label"].map(dict(enumerate(class_names)))
    errors = errors[errors["target_label"] != errors["predicted_label"]]
    errors.head(20).to_csv(errors_path, index=False)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)

    mlflow.log_artifact(str(model_path), artifact_path="model_file")
    mlflow.log_artifact(str(history_path), artifact_path="history")
    mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
    mlflow.log_artifact(str(cm_path), artifact_path="confusion_matrix")
    mlflow.log_artifact(str(errors_path), artifact_path="errors")
    mlflow.log_artifact(str(processed_dir / "vision_train.csv"), artifact_path="data")
    mlflow.log_artifact(str(processed_dir / "vision_val.csv"), artifact_path="data")
    mlflow.log_artifact(str(processed_dir / "vision_manifest.json"), artifact_path="data")
    mlflow.keras.log_model(model, artifact_path="keras_model")

print(json.dumps({k: float(v) for k, v in metrics.items()}, indent=2))


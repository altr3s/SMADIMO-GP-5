import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.keras
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.models.mlp import build_entity_embedding_model, build_mlp


config_path = "configs/tabular.yaml"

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
train_df = pd.read_csv(processed_dir / "tabular_train.csv")
val_df = pd.read_csv(processed_dir / "tabular_val.csv")
test_df = pd.read_csv(processed_dir / "tabular_test.csv")

with open(processed_dir / "label_mapping.json", "r", encoding="utf-8") as f:
    label_mapping = json.load(f)
class_names = [x["target_name"] for x in sorted(label_mapping, key=lambda x: x["target_label"])]

cat_cols = list(config["dataset"]["categorical_features"])
if config["dataset"].get("include_leakage_features", False):
    cat_cols += list(config["dataset"]["leakage_categorical_features"])
num_cols = list(config["dataset"]["numeric_features"])

exp_cfg = config["experiments"][args.experiment]
run_dir = Path(config["paths"]["reports_dir"]) / "artifacts" / "tabular" / args.experiment
run_dir.mkdir(parents=True, exist_ok=True)

mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
mlflow.set_experiment(config["mlflow"]["experiment_name"])

with mlflow.start_run(run_name=args.experiment):
    params = {
        "experiment": args.experiment,
        "family": exp_cfg["family"],
        "categorical_features": ", ".join(cat_cols),
        "numeric_features": ", ".join(num_cols),
    }
    for k, v in exp_cfg.items():
        params[k] = str(v)
    mlflow.log_params(params)

    y_train = train_df["target_label"].values
    y_val = val_df["target_label"].values
    y_test = test_df["target_label"].values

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
            min_lr=1e-6,
        ),
        tf.keras.callbacks.LambdaCallback(
            on_epoch_end=lambda epoch, logs: [
                mlflow.log_metric(name, float(value), step=epoch)
                for name, value in (logs or {}).items()
            ]
        ),
    ]

    if exp_cfg["family"] == "dense_mlp":
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        prep = ColumnTransformer(
            [
                ("cat", cat_pipe, cat_cols),
                ("num", num_pipe, num_cols),
            ]
        )

        x_train = prep.fit_transform(train_df[cat_cols + num_cols]).astype("float32")
        x_val = prep.transform(val_df[cat_cols + num_cols]).astype("float32")
        x_test = prep.transform(test_df[cat_cols + num_cols]).astype("float32")

        model = build_mlp(x_train.shape[1], len(class_names), exp_cfg)
        history = model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=config["training"]["epochs"],
            batch_size=config["training"]["batch_size"],
            callbacks=callbacks,
            verbose=2,
        )
        val_pred = np.argmax(model.predict(x_val, verbose=0), axis=1)
        test_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
        joblib.dump(prep, run_dir / "preprocessor.joblib")
        mlflow.log_artifact(str(run_dir / "preprocessor.joblib"), artifact_path="preprocessor")

    else:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        x_train_cat = enc.fit_transform(train_df[cat_cols].fillna("Unknown")).astype("int32") + 1
        x_val_cat = enc.transform(val_df[cat_cols].fillna("Unknown")).astype("int32") + 1
        x_test_cat = enc.transform(test_df[cat_cols].fillna("Unknown")).astype("int32") + 1

        scaler = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        x_train_num = scaler.fit_transform(train_df[num_cols]).astype("float32")
        x_val_num = scaler.transform(val_df[num_cols]).astype("float32")
        x_test_num = scaler.transform(test_df[num_cols]).astype("float32")

        cat_sizes = {}
        for col, categories in zip(cat_cols, enc.categories_):
            cat_sizes[col] = len(categories) + 1

        model = build_entity_embedding_model(cat_sizes, x_train_num.shape[1], len(class_names), exp_cfg)

        train_inputs = {f"{col}_input": x_train_cat[:, i] for i, col in enumerate(cat_cols)}
        val_inputs = {f"{col}_input": x_val_cat[:, i] for i, col in enumerate(cat_cols)}
        test_inputs = {f"{col}_input": x_test_cat[:, i] for i, col in enumerate(cat_cols)}
        train_inputs["numeric_input"] = x_train_num
        val_inputs["numeric_input"] = x_val_num
        test_inputs["numeric_input"] = x_test_num

        history = model.fit(
            train_inputs,
            y_train,
            validation_data=(val_inputs, y_val),
            epochs=config["training"]["epochs"],
            batch_size=config["training"]["batch_size"],
            callbacks=callbacks,
            verbose=2,
        )
        val_pred = np.argmax(model.predict(val_inputs, verbose=0), axis=1)
        test_pred = np.argmax(model.predict(test_inputs, verbose=0), axis=1)
        joblib.dump({"encoder": enc, "scaler": scaler, "cat_cols": cat_cols}, run_dir / "preprocessor.joblib")
        mlflow.log_artifact(str(run_dir / "preprocessor.joblib"), artifact_path="preprocessor")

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

    model.save(model_path)
    pd.DataFrame(history.history).to_csv(history_path, index=False)
    pd.DataFrame(confusion_matrix(y_test, test_pred), index=class_names, columns=class_names).to_csv(cm_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)

    mlflow.log_artifact(str(model_path), artifact_path="model_file")
    mlflow.log_artifact(str(history_path), artifact_path="history")
    mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
    mlflow.log_artifact(str(cm_path), artifact_path="confusion_matrix")
    mlflow.log_artifact(str(processed_dir / "tabular_train.csv"), artifact_path="data")
    mlflow.log_artifact(str(processed_dir / "tabular_val.csv"), artifact_path="data")
    mlflow.log_artifact(str(processed_dir / "tabular_manifest.json"), artifact_path="data")
    mlflow.keras.log_model(model, artifact_path="keras_model")

print(json.dumps({k: float(v) for k, v in metrics.items()}, indent=2))


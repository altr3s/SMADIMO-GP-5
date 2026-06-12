import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


config_path = "configs/vision.yaml"

with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

seed = config["project"]["seed"]
out_dir = Path(config["paths"]["processed_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

image_dir = None
for path in config["paths"]["image_dir_candidates"]:
    if Path(path).exists():
        image_dir = Path(path)
        break

# Если tabular split уже есть, используем его, чтобы две задачи были на одних id.
tabular_files = {
    split: out_dir / f"tabular_{split}.csv"
    for split in ["train", "val", "test"]
}

if all(path.exists() for path in tabular_files.values()):
    base_splits = {split: pd.read_csv(path) for split, path in tabular_files.items()}
else:
    csv_path = None
    for path in config["paths"]["raw_csv_candidates"]:
        if Path(path).exists():
            csv_path = Path(path)
            break
    if csv_path is None:
        raise FileNotFoundError("styles.csv не найден. Сначала подготовьте data/raw/styles.csv")

    df = pd.read_csv(csv_path, on_bad_lines="skip")
    target_col = config["dataset"]["target_col"]
    id_col = config["dataset"]["id_col"]
    df = df.dropna(subset=[target_col, id_col]).copy()
    df[id_col] = df[id_col].astype(int)
    df["target_name"] = df[target_col].astype(str)

    counts = df["target_name"].value_counts()
    good_classes = counts[counts >= config["dataset"]["min_class_count"]].index
    df = df[df["target_name"].isin(good_classes)].reset_index(drop=True)

    le = LabelEncoder()
    df["target_label"] = le.fit_transform(df["target_name"])

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df["target_label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["target_label"],
    )
    base_splits = {"train": train_df, "val": val_df, "test": test_df}

vision_splits = {}
for split_name, split_df in base_splits.items():
    rows = []
    for _, row in split_df.iterrows():
        image_path = image_dir / f"{int(row['id'])}.jpg"
        if image_path.exists():
            rows.append(
                {
                    "id": int(row["id"]),
                    "image_path": str(image_path),
                    "target_label": int(row["target_label"]),
                    "target_name": str(row["target_name"]),
                    "split": split_name,
                }
            )
    vision_splits[split_name] = pd.DataFrame(rows)
    vision_splits[split_name].to_csv(out_dir / f"vision_{split_name}.csv", index=False)

all_rows = pd.concat(vision_splits.values(), axis=0)
if all_rows.empty:
    raise FileNotFoundError("Не нашлось ни одной картинки вида <id>.jpg")

manifest = {
    "image_dir": str(image_dir),
    "seed": seed,
    "rows": {name: int(len(df_part)) for name, df_part in vision_splits.items()},
    "classes": all_rows["target_name"].value_counts().to_dict(),
}

with open(out_dir / "vision_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("Vision data prepared:")
print(json.dumps(manifest, ensure_ascii=False, indent=2))


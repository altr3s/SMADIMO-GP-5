import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


config_path = "configs/tabular.yaml"

with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

seed = config["project"]["seed"]
target_col = config["dataset"]["target_col"]
id_col = config["dataset"]["id_col"]
text_col = config["dataset"]["text_col"]
out_dir = Path(config["paths"]["processed_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

csv_path = None
for path in config["paths"]["raw_csv_candidates"]:
    if Path(path).exists():
        csv_path = Path(path)
        break


df = pd.read_csv(csv_path, on_bad_lines="skip")

cat_cols = list(config["dataset"]["categorical_features"])
if config["dataset"].get("include_leakage_features", False):
    cat_cols += list(config["dataset"]["leakage_categorical_features"])

num_cols = list(config["dataset"]["numeric_features"])

data = df.copy()
data = data.dropna(subset=[target_col, id_col])
data[id_col] = data[id_col].astype(int)

for col in cat_cols + [text_col]:
    data[col] = data[col].fillna("Unknown").astype(str)

data["year"] = pd.to_numeric(data["year"], errors="coerce")
data["name_length"] = data[text_col].astype(str).str.len()
data["name_word_count"] = data[text_col].astype(str).str.split().str.len()

# Убираем совсем редкие классы, чтобы stratified split не ломался
min_count = config["dataset"]["min_class_count"]
good_classes = data[target_col].value_counts()
good_classes = good_classes[good_classes >= min_count].index
data = data[data[target_col].isin(good_classes)].reset_index(drop=True)

le = LabelEncoder()
data["target_label"] = le.fit_transform(data[target_col].astype(str))
data["target_name"] = data[target_col].astype(str)

cols = [id_col, target_col, "target_name", "target_label", text_col] + cat_cols + num_cols
cols = [c for c in dict.fromkeys(cols) if c in data.columns]
data = data[cols]

train_df, temp_df = train_test_split(
    data,
    test_size=0.30,
    random_state=seed,
    stratify=data["target_label"],
)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=seed,
    stratify=temp_df["target_label"],
)

splits = {
    "train": train_df.sort_values(id_col),
    "val": val_df.sort_values(id_col),
    "test": test_df.sort_values(id_col),
}

for split_name, split_df in splits.items():
    split_df.assign(split=split_name).to_csv(out_dir / f"tabular_{split_name}.csv", index=False)

label_mapping = []
for i, name in enumerate(le.classes_):
    label_mapping.append({"target_label": int(i), "target_name": str(name)})

with open(out_dir / "label_mapping.json", "w", encoding="utf-8") as f:
    json.dump(label_mapping, f, ensure_ascii=False, indent=2)

manifest = {
    "raw_csv": str(csv_path),
    "seed": seed,
    "features": {
        "categorical": cat_cols,
        "numeric": num_cols,
        "leakage_features_used": bool(config["dataset"].get("include_leakage_features", False)),
    },
    "rows": {name: int(len(df_part)) for name, df_part in splits.items()},
    "classes": data["target_name"].value_counts().to_dict(),
}

with open(out_dir / "tabular_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("Tabular data prepared:")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
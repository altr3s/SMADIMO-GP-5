# SMADIMO-GP-5


## Установка

```bash
pip install -r requirements.txt
```

## Данные

1. Скачать Kaggle dataset: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
2. Разложить файлы так:

```text
data/raw/styles.csv
data/raw/images/1163.jpg
data/raw/images/...
```

## Подготовка данных

```bash
python -m src.preprocessing.tabular
python -m src.preprocessing.vision
```

Выходы:

- `data/processed/tabular_train.csv`, `tabular_val.csv`, `tabular_test.csv`
- `data/processed/vision_train.csv`, `vision_val.csv`, `vision_test.csv`
- `data/processed/*_manifest.json`
- `data/processed/label_mapping.json`

## Эксперименты

Tabular runs:

```bash
python -m src.training.train_tabular --experiment mlp_shallow
python -m src.training.train_tabular --experiment mlp_deep_dropout
python -m src.training.train_tabular --experiment mlp_gelu_l2
python -m src.training.train_tabular --experiment entity_embeddings
```

Vision runs:

```bash
python -m src.training.train_vision --experiment simple_cnn
python -m src.training.train_vision --experiment mobilenet_v2
python -m src.training.train_vision --experiment efficientnet_b0
```

## MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns
```
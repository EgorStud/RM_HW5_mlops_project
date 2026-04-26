# HW5 MLOps Project: Iris Classification

## Цель проекта
Построение воспроизводимого ML-пайплайна для классификации ирисов с использованием DVC для версионирования данных и MLflow для логирования экспериментов.

## Структура проекта
```
├── data/raw/          # Сырые данные (через DVC)
├── data/processed/    # Обработанные данные (train & test split)
├── src/
│   ├── prepare.py     # Подготовка данных
│   └── train.py       # Обучение модели
├── dvc.yaml           # Описание пайплайна DVC
├── params.yaml        # Гиперпараметры
├── requirements.txt   # Зависимости
└── README.md          # Документация
```

## Запуск
```bash
git clone https://github.com/EgorStud/RM_HW5_mlops_project.git
cd RM_HW5_mlops_project
pip install -r requirements.txt
dvc pull
dvc repro
```

## Пайплайн
1. **prepare** — загрузка данных, split на train/test (80/20)
2. **train** — обучение RandomForestClassifier, логирование параметров и метрик в MLflow

## MLflow UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Открыть в браузере: http://localhost:5000

# ❤️ Heart Disease MLOps Project

## 📌 Problem
Binary classification: Predict whether a patient has heart disease based on clinical features.

## 🗂️ Dataset — DOWNLOAD THIS
**Source:** [UCI Heart Disease Dataset on Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)

1. Go to: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
2. Click **Download**
3. Extract and place `heart.csv` in: `data/raw/heart.csv`

---

## 🛠️ Tools Required — Install These

| Tool | Purpose | Install |
|------|---------|---------|
| Python 3.10+ | Core language | https://python.org |
| Git | Version control | https://git-scm.com |
| DVC | Data versioning | `pip install dvc` |
| MLflow | Experiment tracking | `pip install mlflow` |
| Apache Airflow | Pipeline orchestration | `pip install apache-airflow` |
| FastAPI + Uvicorn | Model serving API | `pip install fastapi uvicorn` |
| Docker Desktop | Containerization | https://docker.com |
| Pytest | Testing | `pip install pytest` |
| Great Expectations | Data validation | `pip install great-expectations` |
| Evidently AI | Drift monitoring | `pip install evidently` |
| Grafana | Dashboard monitoring | https://grafana.com |
| Prometheus | Metrics collection | https://prometheus.io |

---

## 🚀 Quick Start

```bash
# 1. Clone and setup
git clone <your-repo>
cd heart-disease-mlops
pip install -r requirements.txt

# 2. Initialize DVC
dvc init
dvc add data/raw/heart.csv
git add .
git commit -m "init: project structure and data versioning"

# 3. Run the full pipeline
python src/ingestion/ingest.py
python src/preprocessing/preprocess.py
python src/features/feature_engineering.py
python src/training/train.py
python src/evaluation/evaluate.py

# 4. Start MLflow UI
mlflow ui --port 5000

# 5. Start API server
uvicorn src.serving.api:app --reload --port 8000

# 6. Run tests
pytest tests/ -v

# 7. Start Airflow (after airflow db init)
airflow webserver --port 8080 &
airflow scheduler &
```

---

## 📊 MLOps Architecture

```
Data Sources → DVC → Airflow DAG → Great Expectations → 
MLflow Training → Model Registry → Docker → FastAPI → 
Prometheus → Grafana → Evidently AI
```

---

## 📁 Project Structure

```
heart-disease-mlops/
├── data/
│   ├── raw/            # heart.csv goes here
│   ├── processed/      # cleaned data
│   └── features/       # engineered features
├── src/
│   ├── ingestion/      # data loading
│   ├── preprocessing/  # cleaning & validation
│   ├── features/       # feature engineering
│   ├── training/       # model training + MLflow
│   ├── evaluation/     # metrics computation
│   ├── serving/        # FastAPI inference API
│   └── monitoring/     # Evidently + Prometheus
├── tests/
│   ├── unit/           # pytest unit tests
│   └── integration/    # pipeline integration tests
├── pipelines/
│   └── dags/           # Apache Airflow DAGs
├── config/             # YAML configs
├── docker/             # Dockerfile + compose
├── .github/workflows/  # CI/CD GitHub Actions
└── reports/            # generated figures
```

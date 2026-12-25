# Heart disease prediction, from data to API

MLOps class project. The model itself is simple: 13 medical measurements in, heart disease or not out. Most of the work is around it, so that it can be retrained, compared, tested and served.

- **Prefect** runs the steps: load, clean, build features, train, check
- **MLflow** keeps the parameters and scores of every run
- **FastAPI** serves the best model, with Prometheus metrics
- **Docker** for the API
- **Evidently** compares new data with the training data
- **GitHub Actions** runs the tests, trains the models and starts the container on each push

This is a school project, not a medical tool.

## Run it

Python 3.11.

```bash
git clone https://github.com/abdelazizgl/heart-disease-prediction-mlops.git
cd heart-disease-prediction-mlops
pip install -r requirements.txt

python pipelines/prefect_pipeline.py                 # trains and saves the best model
uvicorn src.serving.api:app --port 8000              # docs on http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db    # compare the runs
python src/monitoring/drift_report.py                # writes reports/drift_report.html
pytest
```

Ask for a prediction:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":0,"trestbps":145,"chol":260,"fbs":0,"restecg":0,"thalach":120,"exang":1,"oldpeak":2.6,"slope":1,"ca":2,"thal":3}'
```

With Docker, after running the pipeline once:

```bash
docker build -f docker/Dockerfile -t heart-api .
docker run -p 8000:8000 heart-api
```

## Results

| Model | Accuracy | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| Logistic regression | 0.81 | 0.72 | 0.77 | 0.89 |
| Random forest | 0.84 | 0.76 | 0.81 | 0.91 |
| XGBoost | 0.82 | 0.84 | 0.81 | 0.90 |
| Gradient boosting | 0.81 | 0.80 | 0.78 | 0.89 |

The pipeline keeps the model with the best F1, the random forest. The test set is only 57 patients, so one patient is almost 2 points of accuracy and the ranking could easily change with another split. XGBoost misses fewer sick patients.

## Two traps in this dataset

The data is the [Kaggle version](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) of the UCI heart disease dataset.

**Most rows are copies.** There are 1,025 rows but only 302 different patients. If you split without removing the copies, the same patients end up in train and test and the scores look close to perfect. After removing copies and outliers, 283 are left.

**The label is reversed.** In this file `target = 1` is the healthy group: they are younger, reach a higher heart rate and have fewer blocked vessels. The pipeline flips it so that 1 means heart disease.

## Files

```
pipelines/   the Prefect flow, start here
src/         the same steps as separate scripts, plus the API and the drift report
tests/       unit tests and API tests
config/      paths and model parameters used by the scripts in src/
docker/      Dockerfile of the API
```

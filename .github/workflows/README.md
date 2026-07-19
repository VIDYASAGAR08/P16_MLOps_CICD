# P16 - CI/CD Integration in MLOps Pipelines

## Objective

Automate model training, experiment tracking, Docker containerization, and GitHub Actions workflow for a Loan Approval Prediction pipeline.

---

## Technologies

- Python
- Flask
- MLflow
- Docker
- GitHub Actions
- Scikit-learn
- Pandas
- Joblib

---

## Workflow

Loan Dataset

↓

Model Training

↓

MLflow Tracking

↓

Save Model

↓

Docker Build

↓

GitHub Actions

↓

Deployment

---

## Run Model

```bash
python loan_training_pipeline.py
```

---

## Run Flask

```bash
python deployment_api.py
```

---

## Run MLflow

```bash
mlflow ui
```

---

## Build Docker

```bash
docker build -t loan-cicd-app .
```
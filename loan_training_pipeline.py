import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn
import joblib

# -----------------------------
# Load Dataset
# -----------------------------
print("Loading Loan Approval Dataset...")

df = pd.read_csv("loan_train.csv")

df = df.fillna(0)

# -----------------------------
# Encode Categorical Columns
# -----------------------------
for column in df.columns:
    if df[column].dtype == "object":
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column].astype(str))

# -----------------------------
# Split Dataset
# -----------------------------
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -----------------------------
# MLflow Tracking
# -----------------------------
mlflow.set_experiment("Loan Approval Pipeline")

with mlflow.start_run():

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    mlflow.log_metric("Accuracy", accuracy)

    mlflow.sklearn.log_model(
        model,
        artifact_path="loan_prediction_model"
    )

    joblib.dump(
        model,
        "trained_loan_model.pkl"
    )

    print("\nModel Trained Successfully")
    print("Accuracy :", round(accuracy,4))
    print("Model Saved Successfully")
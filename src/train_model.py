import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

def load_data(filepath: str) -> pd.DataFrame:
    print(f"Loading data from {filepath}...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please run generate_data.py first.")
    return pd.read_csv(filepath)

def preprocess_data(df: pd.DataFrame) -> tuple:
    print("Preprocessing data...")
    df_processed = df.drop("customerID", axis=1)
    df_processed["churn"] = df_processed["churn"].map({"Yes": 1, "No": 0})
    
    # One-Hot Encode
    df_processed = pd.get_dummies(df_processed, columns=["contract", "payment_method"], drop_first=True)
    
    X = df_processed.drop("churn", axis=1)
    y = df_processed["churn"]
    
    return X, y

def train_model(X: pd.DataFrame, y: pd.Series):
    print("Splitting datasets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    print("Evaluating Model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("\n--- Model Evaluation ---")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}\n")
    
    return model, X.columns.tolist()

def save_model(model, feature_names: list, filepath: str):
    # We save both the model and the expected feature names
    print(f"Saving model to {filepath}...")
    joblib.dump({"model": model, "features": feature_names}, filepath)
    print("Done!")

if __name__ == "__main__":
    DATA_PATH = "../data/telco_churn.csv"
    MODEL_PATH = "../models/churn_model.pkl"
    
    # Change cwd to src if it's run from the project root
    if not os.path.exists("../data") and os.path.exists("data"):
        DATA_PATH = "data/telco_churn.csv"
        MODEL_PATH = "models/churn_model.pkl"
        
    try:
        df = load_data(DATA_PATH)
        X, y = preprocess_data(df)
        model, features = train_model(X, y)
        save_model(model, features, MODEL_PATH)
    except Exception as e:
        print(f"Error during training pipeline: {e}")

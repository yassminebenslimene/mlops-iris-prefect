"""Fonctions de préparation, d'entraînement et d'évaluation du modèle Iris."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "iris.csv"
MODEL_PATH = PROJECT_DIR / "iris_model.joblib"


def prepare_data():
    """Charge le CSV et sépare les données d'entraînement et de test."""
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns="target")
    y = data["target"]

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_model(X_train, y_train):
    """Entraîne un modèle de classification sur les données fournies."""
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Prédit les classes et retourne les métriques sur le jeu de test."""
    predictions = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "rapport": classification_report(y_test, predictions, zero_division=0),
    }


def save_model(model):
    """Enregistre le modèle entraîné avec joblib."""
    joblib.dump(model, MODEL_PATH)


def load_model():
    """Recharge le modèle depuis le fichier créé par save_model."""
    return joblib.load(MODEL_PATH)

"""Orchestration du pipeline Iris avec Prefect."""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

PROJECT_DIR = Path(__file__).resolve().parent
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run(cmd, check=True):
    """Lance une commande dans le dossier du projet."""
    return subprocess.run(cmd, cwd=PROJECT_DIR, check=check)


# =========================
# 1. TASKS
# =========================


@task(name="Installer les dependances")
def install_dependencies_task():
    """Installe les bibliotheques du fichier requirements.txt."""
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("Dependances installees avec succes.")


@task(name="Formatage du code")
def format_code_task():
    """Formate le code avec black."""
    run([sys.executable, "-m", "black"] + FILES)


@task(name="Qualite du code")
def quality_code_task():
    """Analyse la qualite avec flake8."""
    run(
        [sys.executable, "-m", "flake8", "--max-line-length=88"] + FILES,
        check=False,
    )


@task(name="Securite du code")
def security_code_task():
    """Analyse la securite avec bandit."""
    run([sys.executable, "-m", "bandit", "-q"] + FILES, check=False)


@task(name="Tests unitaires")
def unit_tests_task():
    """Execute les tests unitaires avec pytest."""
    run([sys.executable, "-m", "pytest", "test_model.py"])


@task(name="Preparation des donnees")
def prepare_data_task():
    """Prepare les donnees Iris."""
    return prepare_data()


@task(name="Entrainement du modele")
def train_model_task(X_train, y_train):
    """Entraine le modele de classification."""
    model = train_model(X_train, y_train)
    print("Modele entraine avec succes.")
    return model


@task(name="Sauvegarder le modele")
def save_model_task(model):
    """Sauvegarde le modele entraine."""
    save_model(model)
    print("Modele sauvegarde avec succes.")


@task(name="Charger le modele")
def load_model_task():
    """Charge le modele sauvegarde."""
    model = load_model()
    print("Modele charge avec succes.")
    return model


@task(name="Evaluation du modele")
def evaluate_model_task(model, X_test, y_test):
    """Evalue les performances du modele."""
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Accuracy : {metrics['accuracy']:.2%}")
    print(metrics["rapport"])
    return metrics


# =========================
# 2. FLOWS
# =========================


@flow(name="install")
def install_flow():
    """Flow d'installation des dependances."""
    install_dependencies_task()


@flow(name="code")
def code_flow():
    """Installation, formatage, qualite, securite et tests."""
    install_dependencies_task()
    format_code_task()
    quality_code_task()
    security_code_task()
    unit_tests_task()


@flow(name="all")
def all_flow():
    """Code, preparation, entrainement, sauvegarde et evaluation."""
    code_flow()

    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    return evaluate_model_task(model, X_test, y_test)


@flow(name="train")
def train_flow():
    """Preparation des donnees et entrainement."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    return model


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modele et evaluation."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, X_test, y_test)


# =========================
# 3. EXECUTION
# =========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Iris avec Prefect")
    parser.add_argument(
        "--flow",
        choices=("install", "code", "all", "train", "entrainement", "evaluate"),
        default="all",
        help="Flow a executer",
    )
    args = parser.parse_args()

    if args.flow == "install":
        install_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "all":
        all_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow()
    else:
        evaluate_flow()

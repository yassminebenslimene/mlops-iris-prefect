"""Lance les étapes du pipeline Iris depuis le terminal."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    """Exécute l'étape sélectionnée dans le terminal."""
    parser = argparse.ArgumentParser(description="Pipeline de classification Iris")
    parser.add_argument("action", choices=("prepare", "train", "evaluate", "all"))
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = prepare_data()

    if args.action == "prepare":
        print(f"Entraînement : {len(X_train)} lignes")
        print(f"Test : {len(X_test)} lignes")
        return

    if args.action in ("train", "all"):
        model = train_model(X_train, y_train)
        save_model(model)
        print("Modèle sauvegardé dans iris_model.joblib.")
    else:
        model = load_model()

    if args.action in ("evaluate", "all"):
        metrics = evaluate_model(model, X_test, y_test)
        print(f"Accuracy : {metrics['accuracy']:.2%}")
        print(metrics["rapport"])


if __name__ == "__main__":
    main()

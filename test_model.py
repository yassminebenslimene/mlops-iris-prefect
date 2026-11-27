"""Tests unitaires du pipeline Iris."""

from model_pipeline import prepare_data, train_model


def test_prepare_data():
    """Les 4 jeux de donnees ne sont pas vides."""
    X_train, X_test, y_train, y_test = prepare_data()
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_train_model():
    """Le modele entraine sait predire."""
    X_train, X_test, y_train, y_test = prepare_data()
    model = train_model(X_train, y_train)
    assert len(model.predict(X_test)) == len(y_test)

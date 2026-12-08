import numpy as np
import pytest

from rf_scratch import (accuracy_score, confusion_matrix, train_test_split,
                        stratified_kfold, load_iris)


def test_accuracy():
    assert accuracy_score([0, 1, 1, 0], [0, 1, 0, 0]) == pytest.approx(0.75)


def test_accuracy_shape_mismatch():
    with pytest.raises(ValueError):
        accuracy_score([0, 1], [0])


def test_confusion_matrix():
    y_true = ["a", "a", "b", "b", "c"]
    y_pred = ["a", "b", "b", "b", "a"]
    cm = confusion_matrix(y_true, y_pred, labels=["a", "b", "c"])
    np.testing.assert_array_equal(cm, [[1, 1, 0],
                                       [0, 2, 0],
                                       [1, 0, 0]])
    assert cm.sum() == len(y_true)


class TestSplit:
    def test_sizes_and_no_overlap(self):
        X, y = load_iris()
        X = np.c_[X, np.arange(150)]            # kolumna-identyfikator próbki
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
        assert len(X_tr) == 120 and len(X_te) == 30
        assert set(X_tr[:, -1]).isdisjoint(X_te[:, -1])

    def test_stratification(self):
        X, y = load_iris()
        _, _, _, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
        _, counts = np.unique(y_te, return_counts=True)
        np.testing.assert_array_equal(counts, [10, 10, 10])

    def test_reproducible(self):
        X, y = load_iris()
        a = train_test_split(X, y, random_state=5)
        b = train_test_split(X, y, random_state=5)
        for u, v in zip(a, b):
            np.testing.assert_array_equal(u, v)

    def test_invalid_test_size(self):
        X, y = load_iris()
        with pytest.raises(ValueError):
            train_test_split(X, y, test_size=1.5)


def test_kfold_covers_every_sample_once():
    _, y = load_iris()
    seen = []
    for train_idx, test_idx in stratified_kfold(y, n_splits=5, random_state=0):
        assert set(train_idx).isdisjoint(test_idx)
        assert len(train_idx) + len(test_idx) == 150
        _, counts = np.unique(y[test_idx], return_counts=True)
        np.testing.assert_array_equal(counts, [10, 10, 10])
        seen.extend(test_idx)
    assert sorted(seen) == list(range(150))


# ------------------------------------------------------------ wczytywanie danych
from rf_scratch import load_breast_cancer, load_dataset


def test_load_iris_shape():
    X, y = load_iris()
    assert X.shape == (150, 4) and y.shape == (150,)
    assert set(y) == {"setosa", "versicolor", "virginica"}


def test_load_breast_cancer_shape():
    X, y = load_breast_cancer()
    assert X.shape == (569, 30) and y.shape == (569,)
    assert set(y) == {"malignant", "benign"}
    assert np.all(np.isfinite(X))


def test_load_dataset_unknown_name():
    with pytest.raises(ValueError):
        load_dataset("mnist")

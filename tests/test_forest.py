import numpy as np
import pytest

from rf_scratch import (RandomForestClassifier, DecisionTreeClassifier,
                        load_iris, train_test_split, accuracy_score)


@pytest.fixture(scope="module")
def iris_split():
    X, y = load_iris()
    return train_test_split(X, y, test_size=0.3, random_state=0)


class TestForestBasics:
    def test_number_of_trees(self):
        X, y = load_iris()
        rf = RandomForestClassifier(n_estimators=7, random_state=0).fit(X, y)
        assert len(rf.estimators_) == 7

    def test_predict_shapes_and_labels(self, iris_split):
        X_tr, X_te, y_tr, _ = iris_split
        rf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X_tr, y_tr)
        proba = rf.predict_proba(X_te)
        assert proba.shape == (len(X_te), 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        assert set(rf.predict(X_te)) <= set(np.unique(y_tr))

    def test_good_accuracy_on_iris(self, iris_split):
        X_tr, X_te, y_tr, y_te = iris_split
        rf = RandomForestClassifier(n_estimators=50, random_state=0).fit(X_tr, y_tr)
        assert accuracy_score(y_te, rf.predict(X_te)) >= 0.9

    def test_reproducible_with_seed(self):
        X, y = load_iris()
        a = RandomForestClassifier(n_estimators=10, random_state=123).fit(X, y)
        b = RandomForestClassifier(n_estimators=10, random_state=123).fit(X, y)
        np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))

    def test_different_seeds_give_different_forests(self):
        X, y = load_iris()
        a = RandomForestClassifier(n_estimators=10, random_state=1).fit(X, y)
        b = RandomForestClassifier(n_estimators=10, random_state=2).fit(X, y)
        assert not np.array_equal(a.predict_proba(X), b.predict_proba(X))


class TestRandomness:
    def test_bootstrap_samples_differ_between_trees(self):
        X, y = load_iris()
        rf = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
        idx = rf._bootstrap_indices
        assert not np.array_equal(idx[0], idx[1])
        # bootstrap = losowanie ze zwracaniem -> są duplikaty
        assert len(np.unique(idx[0])) < len(X)

    def test_no_randomness_equals_single_tree(self):
        """Bez bootstrapu i z wszystkimi cechami las = N identycznych drzew."""
        X, y = load_iris()
        rf = RandomForestClassifier(n_estimators=5, bootstrap=False,
                                    max_features=None, random_state=0).fit(X, y)
        tree = DecisionTreeClassifier().fit(X, y)
        np.testing.assert_array_equal(rf.predict(X), tree.predict(X))

    def test_missing_class_in_bootstrap_keeps_proba_shape(self):
        # Klasa 2 ma tylko jedną próbkę -> w wielu bootstrapach jej zabraknie
        X = np.array([[0.0], [0.1], [0.2], [1.0], [1.1], [1.2], [5.0]])
        y = np.array([0, 0, 0, 1, 1, 1, 2])
        rf = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
        assert all(t.predict_proba(X).shape == (7, 3) for t in rf.estimators_)
        assert rf.predict_proba(X).shape == (7, 3)


class TestOOBAndImportances:
    def test_oob_score(self):
        X, y = load_iris()
        rf = RandomForestClassifier(n_estimators=50, oob_score=True, random_state=0).fit(X, y)
        assert 0.85 <= rf.oob_score_ <= 1.0

    def test_oob_requires_bootstrap(self):
        X, y = load_iris()
        with pytest.raises(ValueError):
            RandomForestClassifier(bootstrap=False, oob_score=True).fit(X, y)

    def test_feature_importances(self):
        X, y = load_iris()
        imp = RandomForestClassifier(n_estimators=30, random_state=0).fit(X, y).feature_importances_
        assert imp.sum() == pytest.approx(1.0)
        assert np.all(imp >= 0)
        assert imp[2] + imp[3] > imp[0] + imp[1]   # płatki ważniejsze niż działki


class TestForestErrors:
    def test_predict_before_fit(self):
        with pytest.raises(RuntimeError):
            RandomForestClassifier().predict([[1, 2, 3, 4]])

    @pytest.mark.parametrize("n", [0, -3, 2.5])
    def test_invalid_n_estimators(self, n):
        X, y = load_iris()
        with pytest.raises(ValueError):
            RandomForestClassifier(n_estimators=n).fit(X, y)

    def test_wrong_feature_count(self):
        X, y = load_iris()
        rf = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y)
        with pytest.raises(ValueError):
            rf.predict(X[:, :2])

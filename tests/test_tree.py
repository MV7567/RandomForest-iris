import numpy as np
import pytest

from rf_scratch import DecisionTreeClassifier, gini, entropy, load_iris
from rf_scratch.tree import resolve_max_features


# ----------------------------------------------------------- miary nieczystości
class TestImpurity:
    def test_gini_pure_node_is_zero(self):
        assert gini([10, 0, 0]) == pytest.approx(0.0)

    def test_gini_balanced_two_classes(self):
        assert gini([5, 5]) == pytest.approx(0.5)

    def test_gini_balanced_three_classes(self):
        assert gini([3, 3, 3]) == pytest.approx(1 - 3 * (1 / 3) ** 2)

    def test_entropy_pure_node_is_zero(self):
        assert entropy([7, 0]) == pytest.approx(0.0)

    def test_entropy_balanced_two_classes_is_one_bit(self):
        assert entropy([5, 5]) == pytest.approx(1.0)

    def test_vectorized_over_rows(self):
        counts = np.array([[5, 5], [10, 0]])
        np.testing.assert_allclose(gini(counts), [0.5, 0.0])


# ------------------------------------------------------------- max_features
@pytest.mark.parametrize("value,expected", [
    (None, 4), ("sqrt", 2), ("log2", 2), (3, 3), (0.5, 2), (1.0, 4),
])
def test_resolve_max_features(value, expected):
    assert resolve_max_features(value, 4) == expected


def test_resolve_max_features_invalid():
    with pytest.raises(ValueError):
        resolve_max_features("abc", 4)
    with pytest.raises(ValueError):
        resolve_max_features(1.5, 4)


# ------------------------------------------------------------ budowa drzewa
class TestTreeStructure:
    def test_pure_data_gives_single_leaf(self):
        X = np.array([[1.0], [2.0], [3.0]])
        tree = DecisionTreeClassifier().fit(X, [0, 0, 0])
        assert tree.root_.is_leaf
        assert tree.get_depth() == 0

    def test_separable_1d_finds_midpoint_threshold(self):
        X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
        y = np.array([0, 0, 0, 1, 1, 1])
        tree = DecisionTreeClassifier().fit(X, y)
        assert tree.get_depth() == 1
        assert tree.root_.feature == 0
        assert tree.root_.threshold == pytest.approx(6.5)

    def test_picks_informative_feature(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(size=100)
        signal = np.r_[np.zeros(50), np.ones(50)]
        X = np.c_[noise, signal]
        y = signal.astype(int)
        tree = DecisionTreeClassifier().fit(X, y)
        assert tree.root_.feature == 1

    @pytest.mark.parametrize("depth", [0, 1, 2, 3])
    def test_max_depth_is_respected(self, depth):
        X, y = load_iris()
        tree = DecisionTreeClassifier(max_depth=depth).fit(X, y)
        assert tree.get_depth() <= depth

    def test_min_samples_leaf_is_respected(self):
        X, y = load_iris()
        tree = DecisionTreeClassifier(min_samples_leaf=10).fit(X, y)

        def leaves(node):
            return [node] if node.is_leaf else leaves(node.left) + leaves(node.right)

        assert all(leaf.n_samples >= 10 for leaf in leaves(tree.root_))

    def test_constant_features_give_leaf(self):
        X = np.ones((6, 2))
        tree = DecisionTreeClassifier().fit(X, [0, 1, 0, 1, 0, 1])
        assert tree.root_.is_leaf


# ---------------------------------------------------------------- predykcja
class TestTreePrediction:
    def test_overfits_training_set_without_limits(self):
        X, y = load_iris()
        tree = DecisionTreeClassifier().fit(X, y)
        # Iris nie ma dwóch identycznych próbek z różnymi klasami,
        # więc drzewo bez ograniczeń musi dojść do 100% na zbiorze treningowym.
        assert np.mean(tree.predict(X) == y) == pytest.approx(1.0)

    @pytest.mark.parametrize("criterion", ["gini", "entropy"])
    def test_both_criteria_work(self, criterion):
        X, y = load_iris()
        tree = DecisionTreeClassifier(criterion=criterion, max_depth=3).fit(X, y)
        assert np.mean(tree.predict(X) == y) > 0.95

    def test_predict_proba_rows_sum_to_one(self):
        X, y = load_iris()
        proba = DecisionTreeClassifier(max_depth=2).fit(X, y).predict_proba(X)
        assert proba.shape == (150, 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)

    def test_string_labels_are_returned(self):
        X = np.array([[0.0], [1.0], [5.0], [6.0]])
        y = np.array(["kot", "kot", "pies", "pies"])
        pred = DecisionTreeClassifier().fit(X, y).predict([[0.5], [5.5]])
        assert list(pred) == ["kot", "pies"]

    def test_same_seed_same_tree(self):
        X, y = load_iris()
        a = DecisionTreeClassifier(max_features=1, random_state=42).fit(X, y)
        b = DecisionTreeClassifier(max_features=1, random_state=42).fit(X, y)
        np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))

    def test_feature_importances(self):
        X, y = load_iris()
        imp = DecisionTreeClassifier().fit(X, y).feature_importances_
        assert imp.shape == (4,)
        assert np.all(imp >= 0)
        assert imp.sum() == pytest.approx(1.0)
        # W Iris cechy płatków (indeksy 2, 3) dominują
        assert imp[2] + imp[3] > 0.8


# ----------------------------------------------------------------- błędy
class TestTreeErrors:
    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            DecisionTreeClassifier().predict([[1.0]])

    def test_wrong_number_of_features_raises(self):
        tree = DecisionTreeClassifier().fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
        with pytest.raises(ValueError):
            tree.predict([[1.0, 2.0, 3.0]])

    @pytest.mark.parametrize("kwargs", [
        {"criterion": "mse"}, {"max_depth": -1},
        {"min_samples_split": 1}, {"min_samples_leaf": 0},
    ])
    def test_invalid_params_raise(self, kwargs):
        with pytest.raises(ValueError):
            DecisionTreeClassifier(**kwargs).fit([[0.0], [1.0]], [0, 1])

    def test_mismatched_X_y_raises(self):
        with pytest.raises(ValueError):
            DecisionTreeClassifier().fit([[0.0], [1.0]], [0, 1, 1])

    def test_nan_raises(self):
        with pytest.raises(ValueError):
            DecisionTreeClassifier().fit([[np.nan], [1.0]], [0, 1])

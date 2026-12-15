import warnings

import numpy as np
import pytest

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import r2_score

from RuleTree import RuleTreeRegressor
from RuleTree.ensemble.EBMRegressor import EBMRegressor
from RuleTree.ensemble.GBoostClassifier import GBoostClassifier
from RuleTree.ensemble.GBoostRegressor import GBoostRegressor
from RuleTree.ensemble.XGBoostRegressor import XGBoostRegressor
from RuleTree.ensemble._boosting import validation_split
from RuleTree.stumps.regression.XGBoostStumpRegressor import XGBoostStumpRegressor
from RuleTree.tree.RuleTreeXGBoostRegressor import RuleTreeXGBoostRegressor


def test_gboost_regressor(diabetes):
    X, y = diabetes
    model = GBoostRegressor(base_estimator=RuleTreeRegressor(max_depth=2), n_estimators=10).fit(X, y)

    assert r2_score(y, model.predict(X)) > 0.4


def test_xgboost_regressor_default_base_estimator():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = XGBoostRegressor()
        base_estimator = model._get_base_estimator()

    assert model.get_params()["base_estimator"] is None
    assert isinstance(base_estimator, RuleTreeXGBoostRegressor)
    assert isinstance(base_estimator.base_stumps, XGBoostStumpRegressor)


def test_xgboost_tree_update_statistics(diabetes):
    X, y = diabetes
    model = RuleTreeXGBoostRegressor(max_depth=2, base_stumps=XGBoostStumpRegressor(lam=1)).fit(X, y)
    predictions = model.predict(X)

    model.update_statistics(X, y)

    assert np.allclose(model.predict(X), predictions)  # XGBoost output values, as in fit


def xgboost_tree(max_depth, gamma=1e4):
    return RuleTreeXGBoostRegressor(max_depth=max_depth, gamma=gamma, base_stumps=XGBoostStumpRegressor(lam=1),
                                    random_state=0)


def test_xgboost_tree_partial_fit_prunes_and_sets_the_leaf_values_as_fit(diabetes):
    """Growing a tree with partial_fit gives the tree that fit grows at once: pruned, with the XGBoost leaf values."""
    X, y = diabetes
    y = y - y.mean()
    full = xgboost_tree(4).fit(X, y)
    grown = xgboost_tree(2).fit(X, y).set_params(max_depth=4).partial_fit(X, y)

    assert len(full.get_leaf_nodes()) < 2 ** 4  # gamma prunes some splits
    assert grown.get_leaf_nodes().keys() == full.get_leaf_nodes().keys()
    assert np.allclose(grown.predict(X), full.predict(X))

    leaves = grown.apply(X)
    for node_id, leaf in grown.get_leaf_nodes().items():
        in_leaf = leaves == node_id
        assert np.isclose(leaf.prediction, y[in_leaf].sum() / (in_leaf.sum() + grown.lam))


def test_xgboost_tree_partial_fit_prunes_the_previous_splits(diabetes):
    """A gamma increased with set_params also prunes the splits of the previous fits."""
    X, y = diabetes
    y = y - y.mean()
    model = xgboost_tree(4, gamma=0).fit(X, y)
    assert len(model.get_leaf_nodes()) == 2 ** 4

    model.set_params(gamma=1e4).partial_fit(X, y)
    assert model.get_leaf_nodes().keys() == xgboost_tree(4).fit(X, y).get_leaf_nodes().keys()

    from RuleTree.tree.RuleTreeXGBoostRegressor import EmptyXGBTreeException
    with pytest.raises(EmptyXGBTreeException):
        model.set_params(gamma=1e9).partial_fit(X, y)


def test_xgboost_tree_partial_fit_of_an_unfitted_tree_is_fit(diabetes):
    X, y = diabetes
    y = y - y.mean()
    assert np.allclose(xgboost_tree(3).partial_fit(X, y).predict(X), xgboost_tree(3).fit(X, y).predict(X))


@pytest.mark.parametrize("patience", [1, 3])
def test_early_stopping_keeps_only_the_estimators_that_improve(diabetes, patience):
    """After early stopping, the last estimator kept decreased the validation error."""
    X, y = diabetes
    _, X_val, _, y_val, _, _ = validation_split(X, y, val_size=.15, random_state=0)  # as GBoostRegressor and EBMRegressor

    gboost = GBoostRegressor(base_estimator=RuleTreeRegressor(max_depth=2, random_state=0), n_estimators=200,
                             learning_rate=.5, patience=patience, random_state=0).fit(X, y)
    steps = [gboost.learning_rate * est.predict(X_val) for est in gboost.estimators_]
    predictions = gboost.base_prediction_ + np.cumsum([np.zeros(len(y_val))] + steps, axis=0)
    errors = np.abs(y_val - predictions).sum(axis=1)
    assert 0 < len(gboost.estimators_) < 200
    assert errors[-1] <= errors[-2]

    ebm = EBMRegressor(base_estimator=RuleTreeRegressor(max_depth=1, random_state=0), n_iterations=200,
                       learning_rate=.5, patience=patience, random_state=0).fit(X, y)
    n_iterations = len(ebm.estimators_[0])
    steps = [sum(ebm.learning_rate * estimators[i].predict(X_val[:, feature_idx].reshape(len(y_val), -1))
                 for feature_idx, estimators in ebm.estimators_.items())
             for i in range(n_iterations)]
    errors = np.abs(y_val - np.cumsum([np.zeros(len(y_val))] + steps, axis=0)).sum(axis=1)
    assert 0 < n_iterations < 200
    assert errors[-1] <= errors[-2]


@pytest.mark.parametrize("patience", [1, 3])
def test_gboost_classifier_early_stopping_keeps_only_the_estimators_that_improve(iris, patience):
    """As for the regressors: the last estimator kept for a class decreased its validation error."""
    from scipy.special import expit
    from sklearn.model_selection import train_test_split

    from RuleTree.ensemble.GBoostClassifier import _train_one_class

    X, y = iris
    base_log_odds = np.log((y == 1).sum() / (y != 1).sum())
    args = (1, 1, X, y, np.ones(len(y)), RuleTreeRegressor(max_depth=3, random_state=0), expit(base_log_odds),
            base_log_odds, 1., 200, .15, patience, 0, 0)
    _, estimators = _train_one_class(args)

    _, X_val, _, y_val = train_test_split(X, y, test_size=.15, random_state=0, stratify=y)
    steps = [1. * np.vectorize(gamma_map.get)(est.apply(X_val)) for est, gamma_map in estimators]
    log_odds = base_log_odds + np.cumsum([np.zeros(len(y_val))] + steps, axis=0)
    errors = np.abs((y_val == 1) - expit(log_odds)).mean(axis=1)
    assert 0 < len(estimators) < 200
    assert errors[-1] < errors[-2]


def test_newton_leaf_values_use_only_the_instances_of_the_leaf():
    """Each leaf: sum of its weighted residuals / sum of its weighted p(1 - p); certain leaves get 0."""
    from RuleTree.ensemble.GBoostClassifier import newton_leaf_values

    rng = np.random.default_rng(0)
    leafs = np.repeat(["a", "b", "c"], 20)
    prediction = np.concatenate([rng.uniform(.1, .9, 40), np.ones(20)])
    y = (rng.uniform(size=60) < prediction).astype(float)
    weights = rng.integers(1, 4, size=60).astype(float)
    values = newton_leaf_values(leafs, y - prediction, prediction, weights)

    for leaf in ("a", "b"):
        in_leaf = leafs == leaf
        p, w = prediction[in_leaf], weights[in_leaf]
        assert values[leaf] == pytest.approx(np.dot(w, y[in_leaf] - p) / np.dot(w, p * (1 - p)))
    assert values["c"] == 0.0
    # the value of a leaf does not depend on the instances of the other leaves
    other = prediction.copy()
    other[leafs == "b"] = .5
    assert newton_leaf_values(leafs, y - other, other, weights)["a"] == pytest.approx(values["a"])


def test_gboost_classifier_any_labels_in_the_current_process(iris, monkeypatch):
    """Classes other than 0, ..., n - 1; with n_jobs=1 no process pool is created."""
    import RuleTree.ensemble.GBoostClassifier as gboost_module

    def no_pool(*args, **kwargs):
        raise AssertionError("n_jobs=1 must not create a process pool")

    monkeypatch.setattr(gboost_module, "ProcessPoolExecutor", no_pool)
    X, y = iris
    labels = np.array(["setosa", "versicolor", "virginica"])[y]

    model = GBoostClassifier(base_estimator=RuleTreeRegressor(max_depth=2, random_state=0), n_estimators=5,
                             n_jobs=1, random_state=0).fit(X, labels)

    assert np.mean(model.predict(X) == labels) > 0.9


@pytest.mark.parametrize("cls", [GBoostRegressor, GBoostClassifier, EBMRegressor])
def test_default_base_estimator_is_not_shared(cls):
    """The default base estimator is built at fit time: set_params on one model does not change the others."""
    model = cls()
    assert model.get_params()["base_estimator"] is None
    model.set_params(base_estimator=RuleTreeRegressor(max_depth=1))
    assert cls().get_params()["base_estimator"] is None


@pytest.mark.parametrize("cls", [GBoostRegressor, GBoostClassifier])
def test_invalid_loss_is_checked_at_fit(cls):
    X, y = load_breast_cancer(return_X_y=True)
    model = cls(n_estimators=1).set_params(loss="absolute")
    with pytest.raises(ValueError, match="loss"):
        model.fit(X, y)


@pytest.mark.parametrize("n_jobs", [None, -1])
def test_gboost_classifier_n_jobs_all_cpus(n_jobs):
    from RuleTree.ensemble._boosting import resolve_n_jobs

    assert resolve_n_jobs(n_jobs) >= 1
    with pytest.raises(ValueError, match="n_jobs"):
        resolve_n_jobs(0)


def test_xgboost_regressor_stops_when_no_split_is_found():
    X = np.random.default_rng(0).normal(size=(50, 3))
    model = XGBoostRegressor(n_estimators=5).fit(X, np.ones(50))
    assert np.allclose(model.predict(X), model.predict(X)[0])

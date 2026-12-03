"""
sample_weight: an integer weight must count as the instance repeated that many times, in the splits and in
the statistics of the nodes.
"""
import numpy as np
import pytest

from RuleTree import RuleTreeClassifier, RuleTreeRegressor

RNG = np.random.default_rng(0)
WEIGHTS = RNG.integers(1, 4, size=150)


def repeated(*arrays):
    """The arrays with each instance repeated as many times as its weight."""
    return [np.repeat(array, WEIGHTS, axis=0) for array in arrays]


def node_values(model):
    """Statistics of all the nodes, by node id."""
    nodes = [model.root]
    values = {}
    while nodes:
        node = nodes.pop()
        values[node.node_id] = (np.asarray(node.prediction, dtype=float), np.asarray(node.prediction_probability))
        nodes += [child for child in (node.node_l, node.node_r) if child is not None]
    return values


def assert_same_nodes(weighted, reference):
    weighted, reference = node_values(weighted), node_values(reference)
    assert weighted.keys() == reference.keys()
    for node_id, (prediction, probability) in reference.items():
        assert np.allclose(weighted[node_id][0], prediction), node_id
        assert np.allclose(weighted[node_id][1], probability), node_id


def test_classifier_nodes(iris):
    X, y = iris
    weighted = RuleTreeClassifier(max_depth=3, random_state=0).fit(X, y, sample_weight=WEIGHTS)
    reference = RuleTreeClassifier(max_depth=3, random_state=0).fit(*repeated(X, y))
    assert_same_nodes(weighted, reference)
    assert np.allclose(weighted.predict_proba(X), reference.predict_proba(X))


@pytest.mark.parametrize("leaf_prediction", ["mean", "median"])
def test_regressor_nodes(diabetes, leaf_prediction):
    X, y = diabetes
    X, y = X[:150], y[:150]
    weighted = RuleTreeRegressor(max_depth=3, random_state=0, leaf_prediction=leaf_prediction)
    reference = RuleTreeRegressor(max_depth=3, random_state=0, leaf_prediction=leaf_prediction)
    assert_same_nodes(weighted.fit(X, y, sample_weight=WEIGHTS), reference.fit(*repeated(X, y)))


def test_update_statistics(iris):
    X, y = iris
    model = RuleTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    reference = RuleTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    model.update_statistics(X, y, sample_weight=WEIGHTS)
    X_repeated, y_repeated = repeated(X, y)
    reference.update_statistics(X_repeated, y_repeated)
    assert_same_nodes(model, reference)


def test_leaf_prediction_callable_with_sample_weight(diabetes):
    """A callable with a sample_weight parameter receives the weights of the instances of the node."""
    X, y = diabetes
    X, y = X[:150], y[:150]

    def trimmed_mean(y, sample_weight):  # weighted mean of the values between the weighted 10% and 90% quantiles
        from RuleTree.stumps.splitters.XGBoostSplitter import weighted_quantile
        low, high = weighted_quantile(y, [.1, .9], sample_weight)
        keep = (y >= low) & (y <= high)
        return np.average(y[keep], weights=sample_weight[keep])

    weighted = RuleTreeRegressor(max_depth=3, random_state=0, leaf_prediction=trimmed_mean)
    reference = RuleTreeRegressor(max_depth=3, random_state=0, leaf_prediction=trimmed_mean)
    assert_same_nodes(weighted.fit(X, y, sample_weight=WEIGHTS), reference.fit(*repeated(X, y)))


def test_leaf_prediction_callable_without_sample_weight(diabetes):
    """A callable without sample_weight ignores the weights: a warning only when they are not all equal."""
    import warnings

    X, y = diabetes
    X, y = X[:150], y[:150]

    def model():
        return RuleTreeRegressor(max_depth=2, random_state=0, leaf_prediction=lambda y: np.mean(y))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unweighted = model().fit(X, y)
        model().fit(X, y, sample_weight=np.full(len(y), 2.0))
    with pytest.warns(UserWarning, match="leaf_prediction callable has no sample_weight"):
        weighted = model().fit(X, y, sample_weight=WEIGHTS)
    assert weighted.root.prediction == pytest.approx(np.mean(y))
    assert unweighted.root.prediction == pytest.approx(np.mean(y))


def test_weighted_median():
    from RuleTree.tree.RuleTreeRegressor import weighted_median

    values = RNG.normal(size=30)
    for weights in (RNG.integers(1, 4, size=30), np.ones(30, dtype=int)):
        assert weighted_median(values, weights) == np.median(np.repeat(values, weights))


def _mixed_data(n=150):
    rng = np.random.default_rng(1)
    color = rng.choice(["red", "green", "blue"], size=n)
    X = np.empty((n, 2), dtype=object)
    X[:, 0], X[:, 1] = color, np.round(rng.normal(size=n), 1)
    y_reg = np.where(color == "red", 3.0, 1.0) + np.abs(X[:, 1].astype(float)) + rng.random(n)  # positive (poisson)
    y_clf = (y_reg > 2).astype(int)
    return X, y_clf, y_reg


@pytest.mark.parametrize("splitter, task", [
    ("ClassificationSplitter()", "clf"), ("ClassificationSplitter(criterion='entropy')", "clf"),
    ("RegressionSplitter()", "reg"), ("RegressionSplitter(criterion='absolute_error')", "reg"),
    ("RegressionSplitter(criterion='poisson')", "reg"),
])
@pytest.mark.parametrize("numerical", [[], [1]])
def test_splitter_with_categorical_features(splitter, task, numerical):
    """The categorical splits (alone, or against the numerical ones) use the weights."""
    from RuleTree.stumps.splitters import ClassificationSplitter, RegressionSplitter  # noqa: F401

    X, y_clf, y_reg = _mixed_data()
    y = y_clf if task == "clf" else y_reg
    weighted = eval(splitter).fit(X, y, numerical, [0], WEIGHTS.astype(float), context=None, node_id=None,
                                  cache=None)
    reference = eval(splitter).fit(*repeated(X, y), numerical, [0], context=None, node_id=None, cache=None)

    assert (weighted.feature_, weighted.threshold_) == (reference.feature_, reference.threshold_)
    assert np.isclose(weighted.gain_, reference.gain_)
    assert np.allclose(weighted.impurity_, reference.impurity_)


def test_xgboost_tree(diabetes):
    """Weights as hessians: cover = sum of the weights, similarity and leaves with the weighted residuals."""
    from RuleTree.stumps.regression import XGBoostStumpRegressor
    from RuleTree.tree.RuleTreeXGBoostRegressor import RuleTreeXGBoostRegressor

    X, y = diabetes
    X, y = X[:150], y[:150] - y[:150].mean()

    def tree():
        return RuleTreeXGBoostRegressor(max_depth=3, lam=1, min_cover=2, base_stumps=XGBoostStumpRegressor(lam=1, min_cover=2))

    weighted, reference = tree().fit(X, y, sample_weight=WEIGHTS), tree().fit(*repeated(X, y))
    assert_same_nodes(weighted, reference)
    assert np.allclose(weighted.predict(X), reference.predict(X))
    assert np.isclose(weighted.root.stump.splitter_.gain, reference.root.stump.splitter_.gain)


def test_weighted_quantile():
    from RuleTree.stumps.splitters.XGBoostSplitter import weighted_quantile

    q = np.linspace(0, 1, 11)
    for n in (1, 2, 30):
        values, weights = RNG.normal(size=n).round(1), RNG.integers(1, 5, size=n)
        assert np.allclose(weighted_quantile(values, q, weights), np.quantile(np.repeat(values, weights), q))
        assert np.allclose(weighted_quantile(values, q, np.ones(n)), np.quantile(values, q))


def test_xgboost_quantile_thresholds(diabetes):
    """With approximation='quantile', the thresholds are the quantiles of the repeated instances."""
    from RuleTree.stumps.splitters import XGBoostSplitter

    X, y = diabetes
    X, y = X[:150], y[:150] - y[:150].mean()
    splitter = XGBoostSplitter(lam=1, approximation="quantile", n_quantiles=8)
    for feature in range(X.shape[1]):
        weighted = splitter.get_threshold_values(X, feature, [], WEIGHTS)
        assert np.allclose(weighted, splitter.get_threshold_values(repeated(X)[0], feature, []))

    fit = dict(numerical=list(range(X.shape[1])), categorical=[], context=None, node_id=None, cache=None)
    weighted = XGBoostSplitter(lam=1, approximation="quantile", n_quantiles=8).fit(X, y, sample_weight=WEIGHTS, **fit)
    reference = XGBoostSplitter(lam=1, approximation="quantile", n_quantiles=8).fit(*repeated(X, y), **fit)
    assert (weighted.feature_, weighted.threshold_) == (reference.feature_, pytest.approx(reference.threshold_))
    assert weighted.gain_ == pytest.approx(reference.gain_)


def test_weighted_bic():
    from RuleTree.utils.bic_estimator import bic

    X = RNG.normal(size=(150, 2))
    labels = (X[:, 0] > 0).astype(int)
    X_repeated, labels_repeated = repeated(X, labels)
    assert np.isclose(bic(X, labels, WEIGHTS), bic(X_repeated, labels_repeated))


@pytest.mark.parametrize("clus_impurity", ["r2", "bic"])
def test_cluster(blobs, clus_impurity):
    """Weighted principal components, stumps and scores: the same clusters as the repeated instances."""
    from RuleTree import RuleTreeCluster

    X, _ = blobs
    X = X[:150]
    weighted = RuleTreeCluster(max_depth=3, random_state=0, clus_impurity=clus_impurity)
    reference = RuleTreeCluster(max_depth=3, random_state=0, clus_impurity=clus_impurity)
    labels = weighted.fit(X, sample_weight=WEIGHTS).predict(X)
    labels_reference = reference.fit(*repeated(X)).predict(X)
    assert len(np.unique(labels)) > 1
    assert np.array_equal(labels, labels_reference)


def test_cluster_categorical_data_warns(iris_mixed):
    from RuleTree import RuleTreeCluster

    X, _ = iris_mixed
    with pytest.warns(UserWarning, match="MCA, FAMD"):
        RuleTreeCluster(max_depth=2, random_state=0).fit(X, sample_weight=WEIGHTS)


ENSEMBLES = [
    ("GBoostRegressor", dict(base_estimator=RuleTreeRegressor(max_depth=2, random_state=0), n_estimators=10)),
    ("EBMRegressor", dict(base_estimator=RuleTreeRegressor(max_depth=1, random_state=0), n_iterations=3,
                          learning_rate=0.1)),
    ("XGBoostRegressor", dict(n_estimators=5)),
]


def _ensemble(name, settings):
    from RuleTree.ensemble.EBMRegressor import EBMRegressor  # noqa: F401
    from RuleTree.ensemble.GBoostRegressor import GBoostRegressor  # noqa: F401
    from RuleTree.ensemble.XGBoostRegressor import XGBoostRegressor  # noqa: F401
    return eval(name)(random_state=0, **settings)


@pytest.mark.parametrize("name, settings", ENSEMBLES)
def test_regression_ensembles(diabetes, name, settings):
    """Unit weights change nothing; large weights on a group make the model fit that group better."""
    X, y = diabetes
    X, y = X[:200], y[:200]
    group = X[:, 2] > 0
    plain = _ensemble(name, settings).fit(X, y)
    unit = _ensemble(name, settings).fit(X, y, sample_weight=np.ones(len(y)))
    weighted = _ensemble(name, settings).fit(X, y, sample_weight=np.where(group, 20.0, 1.0))

    assert np.allclose(unit.predict(X), plain.predict(X))
    error = lambda model: np.abs(model.predict(X[group]) - y[group]).mean()  # noqa: E731
    assert error(weighted) < error(plain)


def test_gboost_classifier():
    from sklearn.datasets import load_breast_cancer

    from RuleTree.ensemble.GBoostClassifier import GBoostClassifier

    X, y = load_breast_cancer(return_X_y=True)
    weights = np.where(y == 1, 1.0, 3.0)

    def model():
        return GBoostClassifier(base_estimator=RuleTreeRegressor(max_depth=2, random_state=0), n_estimators=5,
                                n_jobs=1, random_state=0)

    plain, unit, weighted = model().fit(X, y), model().fit(X, y, np.ones(len(y))), model().fit(X, y, weights)
    assert np.array_equal(unit.predict(X), plain.predict(X))
    assert all(np.allclose([g for _, g in sorted(a.items())], [g for _, g in sorted(b.items())])
               for (_, a), (_, b) in zip(unit.estimators_[1], plain.estimators_[1]))
    # initial log-odds of class 1 with the weights: log(sum of the weights of 1 / sum of the weights of 0)
    assert np.isclose(weighted.base_log_odds[1], np.log((y == 1).sum() / (3.0 * (y == 0).sum())))
    # class 0 weighs more: more of its instances are recognized
    assert (weighted.predict(X)[y == 0] == 0).mean() > (plain.predict(X)[y == 0] == 0).mean()


def test_householder_direction():
    """The weighted principal component is the one of the repeated instances (also its sign)."""
    from RuleTree.stumps.transformers import HouseholderTransformer

    X = RNG.normal(size=(150, 4)) * [3, 1, 2, 0.5]
    transformer = HouseholderTransformer(max_oblique_features=4, random_state=0)
    weighted = transformer._fit_directions(X, None, WEIGHTS.astype(float))
    reference = transformer._fit_directions(*repeated(X), None)
    assert np.allclose(weighted, reference)


def test_pivot_medoid(iris):
    """The descriptive pivot of each class is the weighted medoid: the one of the repeated instances."""
    from RuleTree.stumps.transformers import PivotTransformer

    X, y = iris
    X, y = X[::10], y[::10]  # few instances: the medoids depend on the weights
    weights = RNG.integers(1, 6, size=len(y))

    def pivots(X, y, sample_weight=None):
        transformer = PivotTransformer(tree_params={"random_state": 0}).fit(
            X, y, sample_weight=sample_weight, context=None, node_id=None, cache=None)
        return X[transformer.pivots_["descriptives"]]

    assert np.array_equal(pivots(X, y, weights.astype(float)), pivots(np.repeat(X, weights, axis=0),
                                                                     np.repeat(y, weights)))


@pytest.mark.parametrize("name", ["ShapeletTransformer", "ProximityTransformer"])
def test_shapelet_transformers_warn(name):
    pytest.importorskip("numba")
    from RuleTree.stumps import transformers

    X_ts, y = RNG.normal(size=(20, 1, 30)), RNG.integers(0, 2, size=20)
    transformer = getattr(transformers, name)(n_shapelets=3, sliding_window=5, selection="random")
    with pytest.warns(UserWarning, match="sample_weight is not supported"):
        transformer.fit(X_ts, y, sample_weight=np.ones(20), context=None, node_id=None, cache=None)


def test_evaluation_metrics():
    """Integer weights give the metrics of the repeated instances."""
    from RuleTree.evaluation import evaluate_classification, evaluate_fairness, evaluate_regression

    y_true = RNG.integers(0, 3, size=150)
    y_proba = RNG.dirichlet(np.ones(3), size=150)
    y_pred = y_proba.argmax(axis=1)
    weighted = evaluate_classification(y_true, y_pred, y_proba, labels=[0, 1, 2], sample_weight=WEIGHTS)
    reference = evaluate_classification(*repeated(y_true, y_pred, y_proba), labels=[0, 1, 2])
    assert weighted.keys() == reference.keys() and all(np.isclose(weighted[k], reference[k]) for k in reference)

    y, y_hat = RNG.random(150), RNG.random(150)
    weighted = evaluate_regression(y, y_hat, sample_weight=WEIGHTS)
    reference = evaluate_regression(*repeated(y, y_hat))
    assert all(np.isclose(weighted[k], reference[k]) for k in reference)

    labels, sensitive = RNG.integers(0, 3, size=150), RNG.integers(0, 2, size=150)
    weighted = evaluate_fairness(labels, sensitive, sample_weight=WEIGHTS)
    reference = evaluate_fairness(*repeated(labels, sensitive))
    assert all(np.isclose(weighted[k], reference[k]) for k in reference)


def test_max_error_ignores_zero_weights():
    from RuleTree.evaluation import evaluate_regression

    scores = evaluate_regression([0.0, 0.0, 0.0], [1.0, 2.0, 10.0], sample_weight=[1, 1, 0])
    assert scores["max_error"] == 2.0

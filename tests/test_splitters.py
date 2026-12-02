import json
import warnings

import numpy as np
import pytest
import sklearn
from sklearn.datasets import load_diabetes

from RuleTree.exceptions import NoSplitFoundWarning
from RuleTree.stumps.splitters import ClassificationSplitter, FairSplitter, RegressionSplitter, XGBoostSplitter
from RuleTree.utils.data_utils import json_numpy_encoder
from RuleTree.utils.define import MODEL_TYPE_CLF, MODEL_TYPE_REG
from RuleTree.utils.impurity import class_weights, entropy

# column 0: noise, column 1: separates the classes at 5, column 2: categorical, "a" for the class 1
X = np.array([[0.3, 1, "b"], [0.9, 2, "b"], [0.1, 3, "b"], [0.7, 4, "b"],
              [0.2, 6, "a"], [0.8, 7, "a"], [0.5, 8, "a"], [0.6, 9, "b"]], dtype=object)
y_clf = np.array([0, 0, 0, 0, 1, 1, 1, 1])
y_reg = np.array([1.0, 1.1, 0.9, 1.0, 5.0, 5.2, 4.8, 5.0])
NUMERICAL, CATEGORICAL = [0, 1], [2]


@pytest.mark.parametrize("splitter, y", [(ClassificationSplitter(), y_clf), (RegressionSplitter(), y_reg),
                                         (XGBoostSplitter(lam=1), y_reg)], ids=["clf", "reg", "xgboost"])
def test_numerical_split(splitter, y):
    splitter.fit(X, y, NUMERICAL, CATEGORICAL, context=None, node_id=None, cache=None)

    assert splitter.feature_ == 1
    assert splitter.threshold_ == 5
    assert not splitter.is_categorical_
    assert splitter.gain_ > 0
    assert np.array_equal(splitter.apply(X), np.where(X[:, 1] <= 5, 1, 2))


@pytest.mark.parametrize("splitter, y", [(ClassificationSplitter(), y_clf), (RegressionSplitter(), y_reg)],
                         ids=["clf", "reg"])
def test_categorical_split(splitter, y):
    """Without the numerical features, the best split is on the categorical one."""
    splitter.fit(X, y, [], CATEGORICAL, context=None, node_id=None, cache=None)

    assert splitter.feature_ == 2
    assert splitter.is_categorical_
    assert splitter.threshold_ in ("a", "b")
    assert set(splitter.apply(X)) == {1, 2}


@pytest.mark.parametrize("splitter, y", [(ClassificationSplitter(), y_clf), (RegressionSplitter(), y_reg)],
                         ids=["clf", "reg"])
def test_categorical_split_when_no_numerical_split(splitter, y):
    """A numerical feature that cannot split (constant) does not prevent the categorical splits."""
    X_constant = X.copy()
    X_constant[:, 0] = 1.0

    splitter.fit(X_constant, y, [0], CATEGORICAL, context=None, node_id=None, cache=None)

    assert splitter.feature_ == 2
    assert splitter.is_categorical_

@pytest.mark.parametrize("splitter", [ClassificationSplitter(), RegressionSplitter(),
                                      XGBoostSplitter(lam=1, min_cover=len(X))], ids=["clf", "reg", "xgboost"])
def test_no_split(splitter):
    with pytest.raises(NoSplitFoundWarning):
        splitter.fit(X[:, :2].astype(float), np.ones(len(X)), [0, 1], [], context=None, node_id=None, cache=None)


@pytest.mark.parametrize("splitter, y", [(ClassificationSplitter(), np.array([0, 0, 1, 1])),
                                         (RegressionSplitter(), np.array([1.0, 1.1, 5.0, 5.2]))], ids=["clf", "reg"])
def test_binary_feature_threshold_halfway(splitter, y):
    """Not the threshold of scikit-learn, computed on the values in float32."""
    X_binary = np.array([[0.1], [0.1], [0.7], [0.7]])

    splitter.fit(X_binary, y, [0], [], context=None, node_id=None, cache=None)

    assert splitter.threshold_ == (0.1 + 0.7) / 2


@pytest.mark.parametrize("splitter, y", [(ClassificationSplitter(), y_clf), (RegressionSplitter(), y_reg)],
                         ids=["clf", "reg"])
def test_no_degenerate_categorical_split(splitter, y):
    """A categorical value of all the instances would leave the right child empty."""
    with pytest.raises(NoSplitFoundWarning):
        splitter.fit(np.full((len(y), 1), "a", dtype=object), y, [], [0], context=None, node_id=None, cache=None)


def test_fair_split():
    rng = np.random.default_rng(0)
    X_fair = np.column_stack([rng.normal(size=60), rng.normal(size=60), rng.integers(0, 2, size=60)])
    y = X_fair[:, 0] * 3 + rng.normal(scale=0.1, size=60)

    splitter = FairSplitter(penalty="balance", sensible_attribute=2)
    splitter = splitter.fit(X_fair, y, [0, 1, 2], [], context=None, node_id=None, cache=None)

    assert splitter.feature_ == 0
    assert set(splitter.apply(X_fair)) == {1, 2}


@pytest.mark.parametrize("sensible_attribute", [2, -1])
def test_fair_split_never_uses_the_sensitive_attribute(sensible_attribute):
    """Also with a negative index: the sensitive attribute is excluded even if it predicts the target."""
    rng = np.random.default_rng(0)
    X_fair = np.column_stack([rng.normal(size=60), rng.normal(size=60), rng.integers(0, 2, size=60)])
    y = X_fair[:, 2] * 10 + rng.normal(scale=0.1, size=60)

    splitter = FairSplitter(penalty="balance", sensible_attribute=sensible_attribute, penalization_weight=0)
    splitter.fit(X_fair, y, [0, 1, 2], [], context=None, node_id=None, cache=None)

    assert splitter.feature_ != 2


def _fair_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X_fair = np.column_stack([rng.normal(size=n), rng.normal(size=n), rng.integers(0, 2, size=n)]).astype(float)
    y = X_fair[:, 0] * 3 + X_fair[:, 1] + rng.normal(scale=0.1, size=n)
    return X_fair, y


def _fit_fair(splitter, X_fair, y, **kwargs):
    return splitter.fit(X_fair, y, [0, 1, 2], [], context=None, node_id=None, cache=None, **kwargs)


def test_fair_split_default_penalty_is_balance():
    X_fair, y = _fair_data()
    assert FairSplitter().penalty == "balance"
    assert _fit_fair(FairSplitter(), X_fair, y).feature_ == 0


@pytest.mark.parametrize("penalty", [None, "bogus"])
def test_fair_split_invalid_penalty(penalty):
    X_fair, y = _fair_data()
    with pytest.raises(ValueError, match="penalty must be one of"):
        _fit_fair(FairSplitter(penalty=penalty), X_fair, y)


def test_fair_split_mfc_requires_ideal_distribution():
    X_fair, y = _fair_data()
    with pytest.raises(ValueError, match="requires ideal_distribution"):
        _fit_fair(FairSplitter(penalty="mfc"), X_fair, y)
    with pytest.raises(ValueError, match="no fraction"):
        _fit_fair(FairSplitter(penalty="mfc", ideal_distribution={0: 1.0}), X_fair, y)
    assert _fit_fair(FairSplitter(penalty="mfc", ideal_distribution={0: .5, 1: .5}), X_fair, y).feature_ == 0


def test_fair_split_does_not_depend_on_the_scale_of_the_target():
    X_fair, y = _fair_data()
    splits = {(s.feature_, s.threshold_) for s in (_fit_fair(FairSplitter(), X_fair, y * scale)
                                                   for scale in (1e-3, 1, 1e3))}
    assert len(splits) == 1


def test_fair_split_without_penalty_is_the_regression_split():
    X, y = load_diabetes(return_X_y=True)
    X_fair = np.column_stack([X, X[:, 1] > 0]).astype(float)
    numerical = list(range(X_fair.shape[1]))
    fair = FairSplitter(penalization_weight=0).fit(X_fair, y, numerical, [], context=None, node_id=None, cache=None)
    plain = RegressionSplitter().fit(X, y, numerical[:-1], [], context=None, node_id=None, cache=None)
    assert (fair.feature_, round(fair.threshold_, 6)) == (plain.feature_, round(plain.threshold_, 6))


def test_fair_split_privacy_with_a_binary_attribute():
    """With the defaults (l_diversity=2), a binary attribute allows the splits whose children have both values."""
    X_fair, y = _fair_data()
    splitter = _fit_fair(FairSplitter(penalty="privacy"), X_fair, y)
    left = splitter.apply(X_fair) == 1
    assert len(np.unique(X_fair[left, 2])) == len(np.unique(X_fair[~left, 2])) == 2


def test_t_closeness_of_a_skewed_split():
    from RuleTree.utils.privacy_utils import compute_t_closeness

    protected = np.array([0] * 50 + [1] * 50)[:, None]
    assert compute_t_closeness(protected, np.arange(100) < 40, 0, [0]) == (0.5, pytest.approx(1 / 3))
    assert compute_t_closeness(protected, np.arange(100) % 2 == 0, 0, []) == (0.0, 0.0)


def test_fair_split_reads_the_sensitive_attribute_from_the_data():
    """With data, the attribute comes from it and only the columns equal to it are excluded."""
    X_fair, y = _fair_data()
    transformed = X_fair[:, :2]  # e.g. the matrix of a transformer, without the sensitive attribute
    splitter = FairSplitter(sensible_attribute=2).fit(transformed, y, [0, 1], [], context=None, node_id=None,
                                                     cache=None, X_original=X_fair)
    assert splitter.feature_ == 0
    with pytest.raises(ValueError, match="tabular data"):
        FairSplitter().fit(transformed, y, [0, 1], [], context=None, node_id=None, cache=None,
                           X_original=np.zeros((len(y), 2, 3)))


def test_update_statistics():
    splitter = ClassificationSplitter().fit(X, y_clf, NUMERICAL, CATEGORICAL, context=None, node_id=None, cache=None)
    assert splitter.impurity_[1:] == [0, 0]  # pure children

    splitter.update_statistics(X[:6], np.array([0, 1, 0, 0, 1, 1]), context=None, node_id=None, cache=None)

    assert splitter.impurity_[1] > 0


@pytest.mark.parametrize("splitter, y", [(ClassificationSplitter(), y_clf), (RegressionSplitter(), y_reg),
                                         (XGBoostSplitter(lam=1), y_reg)], ids=["clf", "reg", "xgboost"])
def test_state_round_trip(splitter, y):
    splitter.fit(X, y, NUMERICAL, CATEGORICAL, context=None, node_id=None, cache=None)
    state = json.loads(json.dumps(splitter.get_state(), cls=json_numpy_encoder))

    loaded = sklearn.clone(splitter).set_state(state)

    assert np.array_equal(loaded.apply(X), splitter.apply(X))
    assert loaded.gain_ == pytest.approx(splitter.gain_)


def test_task():
    assert ClassificationSplitter.task == MODEL_TYPE_CLF
    assert {RegressionSplitter.task, XGBoostSplitter.task, FairSplitter.task} == {MODEL_TYPE_REG}


def test_parameters():
    splitter = ClassificationSplitter(criterion="entropy", min_samples_leaf=3)

    assert sklearn.clone(splitter).get_params() == splitter.get_params()
    assert splitter.get_params()["min_samples_leaf"] == 3


def test_entropy_with_classes_without_instances():
    """The impurity also counts the classes absent from the node, e.g. the ones of class_weight."""
    y = np.array([0, 0, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        impurity = entropy(class_weights(y, [0, 1, 2]))

    assert impurity == pytest.approx(entropy(class_weights(y, [0, 1])))


@pytest.mark.parametrize("criterion, n_targets", [("squared_error", 1), ("squared_error", 3), ("poisson", 1)])
def test_regression_impurities_as_scikit_learn(criterion, n_targets):
    """The impurities of RegressionSplitter are the ones of the scikit-learn tree, also with several targets."""
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(0)
    X_random = rng.normal(size=(200, 2))
    y = rng.poisson(3, size=(200, n_targets)).astype(float) + X_random[:, :1]
    y = np.abs(y[:, 0]) if n_targets == 1 else y

    splitter = RegressionSplitter(criterion=criterion, random_state=0)
    splitter.fit(X_random, y, [0, 1], [], context=None, node_id=None, cache=None)
    tree = DecisionTreeRegressor(max_depth=1, criterion=criterion, random_state=0).fit(X_random, y)

    assert splitter.impurity_ == pytest.approx(list(tree.tree_.impurity))


def exhaustive_xgboost_split(splitter, X, y, numerical, categorical):
    """The search of XGBoostSplitter before its vectorization: every threshold of every feature, in order."""
    from RuleTree.utils.tree_utils import xgboost_similarity_score_regression as similarity

    root = similarity(y, len(y), splitter.lam)
    best = (-np.inf, -1, -1)
    for feature in range(X.shape[1]):
        for threshold in splitter.get_threshold_values(X, feature, categorical):
            left = X[:, feature] <= threshold if feature in numerical else X[:, feature] == threshold
            if min(left.sum(), (~left).sum()) < splitter.min_cover:
                continue
            gain = similarity(y[left], left.sum(), splitter.lam) + similarity(y[~left], (~left).sum(), splitter.lam) - root
            if gain > best[0]:
                best = (gain, feature, threshold)
    return best[1], best[2]


@pytest.mark.parametrize("case", ["continuous", "ties", "categorical", "min_cover", "quantile", "lam=0", "large",
                                  "small residuals", "few instances"])
def test_xgboost_splitter_as_the_exhaustive_search(case):
    """The vectorized search finds the same split as the exhaustive one, also with ties and rounding."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 6))
    y = X[:, 2] * 3 + rng.normal(size=400)
    numerical, categorical, kwargs = list(range(6)), [], {"lam": 1}
    if case == "ties":
        X = np.round(X)
    elif case == "categorical":
        X = np.column_stack([X[:, :3], rng.integers(0, 4, size=(400, 2))]).astype(float)
        numerical, categorical = [0, 1, 2], [3, 4]
        y = y + 3 * (X[:, 3] == 2)
    elif case == "min_cover":
        kwargs["min_cover"] = 50
    elif case == "quantile":
        kwargs["approximation"] = "quantile"
    elif case == "lam=0":
        kwargs["lam"] = 0
    elif case == "large":
        y = y * 1e9 + 1e12
    elif case == "small residuals":
        y = y * 1e-9
    elif case == "few instances":
        X, y = X[:7], y[:7]

    for target in (y - y.mean(), y):
        splitter = XGBoostSplitter(**kwargs)
        splitter = splitter.fit(X, target, numerical, categorical, context=None, node_id=None, cache=None)
        assert (splitter.feature_, splitter.threshold_) == exhaustive_xgboost_split(splitter, X, target, numerical,
                                                                                  categorical)


@pytest.mark.parametrize("splitter", [ClassificationSplitter(criterion="gin"), RegressionSplitter(criterion="mse")])
def test_unknown_criterion(splitter):
    with pytest.raises(ValueError, match="criterion"):
        splitter.fit(X, y_clf, NUMERICAL, CATEGORICAL, context=None, node_id=None, cache=None)


def test_regression_statistics_unknown_criterion():
    from RuleTree.utils.impurity import regression_statistics

    with pytest.raises(ValueError, match="Unknown criterion"):
        regression_statistics(y_reg, "absolute_error")


def test_class_weight_dict_is_used_by_the_categorical_splits():
    """With only the categorical feature, the impurity of the node depends on the class weights."""
    plain = ClassificationSplitter().fit(X, y_clf, [], CATEGORICAL, context=None, node_id=None, cache=None)
    weighted = ClassificationSplitter(class_weight={0: 1, 1: 10}).fit(X, y_clf, [], CATEGORICAL, context=None,
                                                                    node_id=None, cache=None)
    assert weighted.impurity_[0] != plain.impurity_[0]


def test_sample_weight_in_the_impurity_of_the_children():
    weights = np.arange(1, 9, dtype=float)
    splitter = ClassificationSplitter().fit(X, np.array([0, 1, 0, 1, 1, 0, 1, 0]), NUMERICAL, [], weights,
                                            context=None, node_id=None, cache=None)
    left = splitter.apply(X) == 1
    unweighted = ClassificationSplitter()._impurities(np.array([0, 1, 0, 1, 1, 0, 1, 0]), left)
    assert splitter.impurity_[1:] != unweighted[1:]


def test_flat_matrix_invalid_class_weight():
    from RuleTree.stumps.splitters import FlatMatrixClassificationSplitter

    with pytest.raises(ValueError, match="class_weight"):
        FlatMatrixClassificationSplitter(class_weight="uniform").fit(
            X[:, :2].astype(float), y_clf, [0, 1], [], context=None, node_id=None, cache=None)


def _reference_penalty(splitter, left, protected, categorical):
    """The penalty of one candidate with the per-split functions of RuleTree.utils.fairness_metrics."""
    from RuleTree.utils.fairness_metrics import (balance_metric, max_fairness_cost, privacy_metric,
                                                 privacy_metric_all)

    if splitter.penalty == "balance":
        return 1 - balance_metric(left, protected)
    if splitter.penalty == "mfc":
        return max_fairness_cost(left, protected, splitter.ideal_distribution)
    valid, k, l, t = privacy_metric(protected[:, None], left, 0, splitter.k_anonymity, splitter.l_diversity,
                                    splitter.t_closeness, splitter.strict, [0] if categorical else [],
                                    splitter.use_t)
    if not valid:
        return np.nan
    t = t if splitter.use_t else splitter.t_closeness
    return max(privacy_metric_all(k, splitter.k_anonymity, l, splitter.l_diversity, t, splitter.t_closeness))


def _vectorized_penalties(splitter, X, protected, categorical, features, thresholds, is_categorical,
                          sample_weight=None):
    """The penalties of the FairSplitter: with penalization_weight=1 and relative gain 1, gain = 1 - penalty."""
    splitter = sklearn.clone(splitter).set_params(penalization_weight=1)
    splitter._protected, splitter._protected_categorical = protected, categorical
    n = len(features)
    gains = splitter._gains(1.0, np.zeros(n), np.zeros(n), np.ones(n), np.ones(n), X, None, features, thresholds,
                            is_categorical, sample_weight)
    return 1 - gains


def _candidates(X):
    from RuleTree.stumps.splitters import FlatMatrixRegressionSplitter

    features, thresholds, is_categorical, _, n_left = FlatMatrixRegressionSplitter()._candidate_splits(
        X, np.ones((len(X), 1)), list(range(X.shape[1])), [])
    keep = (n_left > 0) & (n_left < len(X))
    return features[keep], thresholds[keep], is_categorical[keep]


FAIR_SETTINGS = [
    dict(penalty="balance"),
    dict(penalty="mfc", ideal_distribution={0: .2, 1: .3, 2: .5}),
    dict(penalty="privacy"),
    dict(penalty="privacy", strict=False),
    dict(penalty="privacy", strict=False, use_t=False, k_anonymity=0.2, l_diversity=3),
    dict(penalty="privacy", strict=False, t_closeness=0.05),
    dict(penalty="privacy", strict=False, k_anonymity=1, l_diversity=1, t_closeness=0.0),  # only t counts
]


@pytest.mark.parametrize("settings", FAIR_SETTINGS)
@pytest.mark.parametrize("categorical", [True, False])
def test_fair_penalties_as_the_per_split_functions(settings, categorical):
    """The penalties of all the candidates together are the ones computed split by split."""
    from RuleTree.stumps.splitters import candidate_mask

    rng = np.random.default_rng(0)
    X = np.round(rng.normal(size=(80, 3)), 1)
    protected = rng.integers(0, 3, size=80).astype(float)
    if not categorical and settings["penalty"] == "privacy":  # t-closeness on a histogram
        protected = np.round(rng.normal(size=80), 2)
    features, thresholds, is_categorical = _candidates(X)

    splitter = FairSplitter(**settings)
    expected = [_reference_penalty(splitter, left, protected, categorical)
                for left in candidate_mask(X, features, thresholds, is_categorical).T]
    actual = _vectorized_penalties(splitter, X, protected, categorical, features, thresholds, is_categorical)
    assert np.allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("settings", FAIR_SETTINGS)
def test_fair_penalties_with_sample_weight_as_repeated_instances(settings):
    """An integer sample weight counts as the instance repeated that many times."""
    from RuleTree.stumps.splitters import candidate_mask

    rng = np.random.default_rng(1)
    X = np.round(rng.normal(size=(60, 2)), 1)
    protected = rng.integers(0, 3, size=60).astype(float)
    weights = rng.integers(1, 4, size=60)
    features, thresholds, is_categorical = _candidates(X)
    X_repeated, protected_repeated = np.repeat(X, weights, axis=0), np.repeat(protected, weights)

    splitter = FairSplitter(**settings)
    expected = [_reference_penalty(splitter, left, protected_repeated, True)
                for left in candidate_mask(X_repeated, features, thresholds, is_categorical).T]
    actual = _vectorized_penalties(splitter, X, protected, True, features, thresholds, is_categorical,
                                   weights.astype(float))
    assert np.allclose(actual, expected, equal_nan=True)


def test_candidate_sums_as_the_mask():
    from RuleTree.stumps.splitters import candidate_mask, candidate_sums

    rng = np.random.default_rng(0)
    X = np.empty((50, 2), dtype=object)
    X[:, 0] = np.where(rng.random(50) < .1, np.nan, np.round(rng.normal(size=50), 1))  # with missing values
    X[:, 1] = rng.choice(["a", "b", "c"], size=50)
    features = np.array([0, 0, 0, 1, 1])
    thresholds = np.array([-0.5, 0.0, 0.7, "a", "c"], dtype=object)
    is_categorical = np.array([False, False, False, True, True])
    values = rng.normal(size=(50, 3))

    expected = candidate_mask(X, features, thresholds, is_categorical).T.astype(float) @ values
    assert np.allclose(candidate_sums(X, features, thresholds, is_categorical, values), expected)

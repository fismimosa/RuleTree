import json
import os
import subprocess
import sys

import numpy as np
import pytest
import sklearn

from RuleTree import RuleTreeClassifier, RuleTreeRegressor
from RuleTree.stumps.classification import (DecisionTreeStumpClassifier, ObliqueDecisionTreeStumpClassifier,
                                            ObliquePivotTreeStumpClassifier, ObliqueProximityPivotTreeStumpClassifier,
                                            PartialPivotTreeStumpClassifier, PartialProximityTreeStumpClassifier,
                                            PivotTreeStumpClassifier, ProximityPivotTreeStumpClassifier,
                                            ProximityTreeStumpClassifier, ShapeletTreeStumpClassifier)
from RuleTree.stumps.regression import (DecisionTreeStumpRegressor, FairTreeStumpRegressor,
                                        ObliqueDecisionTreeStumpRegressor, PivotTreeStumpRegressor,
                                        ProximityTreeStumpRegressor, ShapeletTreeStumpRegressor)
from RuleTree.stumps.regression.XGBoostStumpRegressor import XGBoostStumpRegressor
from RuleTree.stumps.Stump import Stump
from RuleTree.stumps.splitters import FairSplitter, RegressionSplitter
from RuleTree.stumps.transformers import MatrixTransformer, PivotTransformer
from RuleTree.tree.RuleTree import RuleTree
from RuleTree.utils.data_utils import json_numpy_encoder
from RuleTree.utils.define import DATA_TYPE_IMAGE, DATA_TYPE_TABULAR, DATA_TYPE_TS, MODEL_TYPE_REG


def shapelet_kwargs():
    return {"n_shapelets": 4, "sliding_window": 10, "selection": "random"}


@pytest.fixture(scope="module")
def time_series():
    """Class 1 has a bump in the middle of the series."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=80)
    X = rng.normal(scale=0.3, size=(80, 1, 40))
    X[y == 1, 0, 15:25] += 2
    return X, y


# (stump, data type, dataset fixture, target is continuous)
STUMPS = [
    (lambda: DecisionTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: DecisionTreeStumpClassifier(), DATA_TYPE_TS, "time_series", False),
    (lambda: PivotTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: PartialPivotTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: ShapeletTreeStumpClassifier(**shapelet_kwargs()), DATA_TYPE_TS, "time_series", False),
    (lambda: DecisionTreeStumpRegressor(), DATA_TYPE_TABULAR, "diabetes", True),
    (lambda: PivotTreeStumpRegressor(), DATA_TYPE_TABULAR, "diabetes", True),
    (lambda: ShapeletTreeStumpRegressor(**shapelet_kwargs(), mi_n_neighbors=5), DATA_TYPE_TS, "time_series", True),
    (lambda: XGBoostStumpRegressor(lam=1), DATA_TYPE_TABULAR, "diabetes", True),
    (lambda: FairTreeStumpRegressor(penalty="balance", sensible_attribute=1), DATA_TYPE_TABULAR,
     "diabetes", True),
    (lambda: ObliqueDecisionTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: ObliqueDecisionTreeStumpClassifier("bivariate"), DATA_TYPE_TABULAR, "iris", False),
    (lambda: ObliqueDecisionTreeStumpRegressor(), DATA_TYPE_TABULAR, "diabetes", True),
    (lambda: ObliqueDecisionTreeStumpRegressor("bivariate", n_orientations=4), DATA_TYPE_TABULAR, "diabetes", True),
    (lambda: ProximityTreeStumpClassifier(**shapelet_kwargs()), DATA_TYPE_TS, "time_series", False),
    (lambda: ProximityTreeStumpRegressor(**shapelet_kwargs(), mi_n_neighbors=5), DATA_TYPE_TS, "time_series", True),
    (lambda: PartialProximityTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: ProximityPivotTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: ObliquePivotTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: ObliquePivotTreeStumpClassifier(oblique_split_type="bivariate", n_orientations=4), DATA_TYPE_TABULAR,
     "iris", False),
    (lambda: ObliqueProximityPivotTreeStumpClassifier(), DATA_TYPE_TABULAR, "iris", False),
    (lambda: ObliqueProximityPivotTreeStumpClassifier(oblique_split_type="bivariate", n_orientations=4),
     DATA_TYPE_TABULAR, "iris", False),
]


@pytest.mark.parametrize("make_stump, data_type, dataset, continuous", STUMPS,
                         ids=[f"{s[0]().__class__.__name__}-{s[1]}" for s in STUMPS])
def test_stump_contract(make_stump, data_type, dataset, continuous, request):
    """
    Every stump: fit on a subset idx of the whole data, apply returns 1/2 for the requested instances; its
    rule is the label of its node in plot_tree; saved and loaded (also unfitted), it is the same stump.
    """
    X, y = request.getfixturevalue(dataset)
    data = {data_type: X}
    idx = np.arange(0, len(y), 2)

    stump = make_stump()
    unfitted = type(stump).dict_to_node(json_round_trip(stump.node_to_dict()))
    stump = stump.fit(data, y.astype(float) if continuous else y, idx=idx, data_type=data_type, context=None,
                      node_id=None, cache=None)

    assert stump.data_type_ == data_type
    labels = stump.apply(data, idx)
    assert labels.shape == idx.shape
    assert np.issubdtype(labels.dtype, np.integer)
    assert set(labels) <= {1, 2}
    assert np.array_equal(stump.apply(data)[idx], labels)

    rule = stump.get_plot_rule()
    assert rule["label"] == stump.get_rule()["textual_rule"]
    for value in rule.get("media_values", []):
        assert np.ndim(value) == 1 and rule["media_kind"] == "series"

    loaded = type(stump).dict_to_node(json_round_trip(stump.node_to_dict()))
    assert unfitted.get_params() == loaded.get_params() == stump.get_params()
    assert loaded.data_type_ == data_type
    assert np.array_equal(loaded.apply(data), stump.apply(data))
    assert loaded.get_rule(float_precision=None)["textual_rule"] == stump.get_rule(float_precision=None)["textual_rule"]


def test_stump_rejects_unsupported_data(time_series):
    X, y = time_series

    with pytest.raises(ValueError, match="does not support"):  # oblique splits on tabular data only
        ObliqueDecisionTreeStumpClassifier().fit({DATA_TYPE_TS: X}, y, data_type=DATA_TYPE_TS,
                                                 context=None, node_id=None, cache=None)


def test_pivot_classifier(iris):
    X, y = iris
    model = RuleTreeClassifier(max_depth=3, base_stumps=PivotTreeStumpClassifier()).fit(X, y)

    assert np.mean(model.predict(X) == y) > 0.9


@pytest.mark.slow
def test_pivot_classifier_reproducible_with_string_labels():
    """The pivots do not depend on the hash seed of the process (set of string labels)."""
    code = ("import numpy as np\n"
            "from sklearn.datasets import load_wine\n"
            "from RuleTree import RuleTreeClassifier\n"
            "from RuleTree.stumps.classification import PivotTreeStumpClassifier\n"
            "X, y = load_wine(return_X_y=True)\n"
            "y = np.array(['alpha', 'beta', 'gamma'])[y]\n"
            "model = RuleTreeClassifier(max_depth=4, random_state=0, base_stumps=PivotTreeStumpClassifier())\n"
            "print(model.fit(X, y).get_rules())\n")
    outputs = set()
    for seed in ("1", "2", "3"):
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                env=os.environ | {"PYTHONHASHSEED": seed})
        assert result.returncode == 0, result.stderr
        outputs.add(result.stdout)

    assert len(outputs) == 1


def test_partial_pivot_classifier(iris):
    X, y = iris
    model = RuleTreeClassifier(max_depth=2, base_stumps=PartialPivotTreeStumpClassifier()).fit(X, y)

    assert np.mean(model.predict(X) == y) > 0.9


def test_shapelet_classifier(time_series):
    X, y = time_series
    model = RuleTreeClassifier(max_depth=2, base_stumps=ShapeletTreeStumpClassifier(**shapelet_kwargs()))

    model.fit(X_ts=X, y=y)

    assert np.mean(model.predict(X_ts=X) == y) > 0.9


def json_round_trip(dictionary):
    return json.loads(json.dumps(dictionary, cls=json_numpy_encoder))


@pytest.mark.parametrize("stump", [
    DecisionTreeStumpClassifier(criterion="entropy"),
    PivotTreeStumpClassifier(criterion="entropy", distance_measure="cosine", k=7),
], ids=["DecisionTree", "Pivot"])
def test_serialization_keeps_parameters(stump):
    loaded = type(stump).dict_to_node(json_round_trip(stump.node_to_dict()))

    assert loaded.criterion == "entropy"
    assert loaded.get_params() == stump.get_params()


@pytest.mark.slow
def test_composed_stump(diabetes):
    """Any transformer with any splitter: here pivots with a fairness constraint on the last column of the data."""
    X, y = diabetes
    X = np.column_stack([X, X[:, 1] > 0])
    stump = Stump(PivotTransformer(MODEL_TYPE_REG, tree_params={"random_state": 0}),
                  FairSplitter(penalty="balance", sensible_attribute=-1))
    assert stump.task == MODEL_TYPE_REG
    assert stump.supported_data_types == (DATA_TYPE_TABULAR, DATA_TYPE_TS, DATA_TYPE_IMAGE)  # the ones of the pivots

    model = RuleTreeRegressor(max_depth=2, base_stumps=stump).fit(X, y)
    loaded = RuleTree.from_dict(json_round_trip(model.to_dict()))

    assert len(model.get_leaf_nodes()) > 1
    assert np.array_equal(loaded.predict(X), model.predict(X))
    assert type(loaded.root.stump.transformer) is PivotTransformer


def test_stump_task_must_match_the_tree(iris):
    X, y = iris

    with pytest.raises(TypeError, match="not a stump for"):
        RuleTreeClassifier(base_stumps=Stump(MatrixTransformer(), RegressionSplitter())).fit(X, y)
    with pytest.raises(TypeError, match="not a stump for"):
        RuleTreeRegressor(base_stumps=DecisionTreeStumpClassifier()).fit(X, y)


def test_stumps_have_explicit_parameters():
    stump = DecisionTreeStumpClassifier(criterion="entropy", min_samples_leaf=5)

    assert stump.get_params()["min_samples_leaf"] == 5
    assert sklearn.clone(stump).get_params() == stump.get_params()
    with pytest.raises(TypeError):
        DecisionTreeStumpClassifier(max_depth=1)  # stumps always have depth 1


@pytest.mark.slow
@pytest.mark.parametrize("base_stumps, dataset", [
    (DecisionTreeStumpClassifier(), "categorical"),
    ([DecisionTreeStumpRegressor(random_state=0),
      FairTreeStumpRegressor(penalty="balance", sensible_attribute=-1)], "fair"),
], ids=["only-categorical", "fair"])
def test_best_selection_uses_the_gain_of_any_stump(base_stumps, dataset, iris, diabetes):
    if dataset == "categorical":
        X, y = iris
        X = np.where(X > np.median(X, axis=0), "high", "low").astype(object)
        model = RuleTreeClassifier(max_depth=2, stump_selection="best", base_stumps=base_stumps)
    else:
        X, y = diabetes
        X = np.column_stack([X, X[:, 1] > 0])
        model = RuleTreeRegressor(max_depth=2, stump_selection="best", base_stumps=base_stumps)

    model.fit(X, y)

    assert len(model.get_leaf_nodes()) > 1


@pytest.mark.parametrize("stump_class, dataset", [(PivotTreeStumpClassifier, "iris"),
                                                   (PivotTreeStumpRegressor, "diabetes")])
def test_pivots_of_the_stump(stump_class, dataset, request):
    X, y = request.getfixturevalue(dataset)
    model = (RuleTreeClassifier if stump_class is PivotTreeStumpClassifier else RuleTreeRegressor)(
        max_depth=2, base_stumps=stump_class(), random_state=0).fit(X, y)

    pivots = {node_id: node.stump.get_pivots() for node_id, node in model.get_predicates().items()}
    loaded = RuleTree.from_dict(json_round_trip(model.to_dict()))

    for node_id, node_pivots in pivots.items():
        assert node_pivots["used"] in node_pivots["candidates"]
        assert node_pivots["candidates"] == node_pivots["descriptives"] + node_pivots["discriminatives"]
        assert loaded.get_node_by_id(node_id).stump.get_pivots() == node_pivots


def test_pivot_rule_ignores_columns_names(iris):
    X, y = iris
    stump = PivotTreeStumpClassifier(random_state=0).fit(X, y, context=None, node_id=None, cache=None)

    rule = stump.get_rule(columns_names=["a", "b", "c", "d"])

    assert rule["textual_rule"] == stump.get_rule()["textual_rule"]
    assert rule["textual_rule"].startswith(f"P_{stump.feature_original} <= ")


def test_stump_without_components():
    with pytest.raises(ValueError, match="needs a transformer"):
        Stump(splitter=RegressionSplitter()).supported_data_types
    with pytest.raises(ValueError, match="needs a splitter"):
        Stump(MatrixTransformer()).task


def test_oblique_split_type_checked_also_after_set_params(iris):
    X, y = iris
    stump = ObliqueDecisionTreeStumpClassifier().set_params(oblique_split_type="typo")
    with pytest.raises(ValueError, match="oblique_split_type"):
        stump.fit(X, y, context=None, node_id=None, cache=None)


def test_shapelet_stump_seeds_its_splitter():
    stump = ShapeletTreeStumpClassifier(**shapelet_kwargs(), random_state=3)
    assert stump._make_splitter().random_state == 3


def test_shapelet_window_longer_than_the_series(time_series):
    X_ts, y = time_series
    stump = ShapeletTreeStumpClassifier(n_shapelets=2, sliding_window=X_ts.shape[-1] + 10, selection="random")
    stump.fit(X_ts, y, data_type=DATA_TYPE_TS, context=None, node_id=None, cache=None)
    assert stump.transformer_.st_.shapelets.shape[-1] == X_ts.shape[-1]


@pytest.mark.parametrize("stump_class", [ShapeletTreeStumpClassifier, ShapeletTreeStumpRegressor])
def test_shapelet_stump_keeps_only_the_shapelet_of_the_split(stump_class, time_series):
    """A fitted shapelet stump keeps (and saves) only the shapelet it splits on, and splits as before select."""
    X_ts, y = time_series
    target = y.astype(float) if stump_class is ShapeletTreeStumpRegressor else y
    stump = stump_class(**shapelet_kwargs(), random_state=0)
    stump.fit(X_ts, target, data_type=DATA_TYPE_TS, context=None, node_id=None, cache=None)

    # the same shapelets without select: the split of the fitted stump is the one on its shapelet
    transformer = stump._make_transformer().fit(X_ts, target, context=None, node_id=None, cache=None)
    distances = transformer.transform(X_ts)
    shapelet = [i for i, s in enumerate(transformer.st_.shapelets) if np.array_equal(s, stump.st.shapelets[0])][0]
    expected = np.where(distances[:, shapelet] <= stump.threshold_original, 1, 2)

    assert stump.st.shapelets.shape[0] == 1 and stump.feature_original == 0
    assert np.array_equal(stump.apply(X_ts), expected)
    assert len(stump.node_to_dict()["transformer"]["shapelets"]) == 1


def test_shapelet_stump_saved_with_all_its_shapelets_is_loaded(time_series):
    """A stump saved before select kept its shapelets (all of them, with feature_ the chosen one) still loads."""
    X_ts, y = time_series
    stump = ShapeletTreeStumpClassifier(**shapelet_kwargs(), random_state=0)
    stump.fit(X_ts, y, data_type=DATA_TYPE_TS, context=None, node_id=None, cache=None)

    saved = json_round_trip(stump.node_to_dict())
    other = np.full_like(np.array(saved["transformer"]["shapelets"][0]), 100.0).tolist()  # far from every series
    saved["transformer"]["shapelets"] = [other, other, saved["transformer"]["shapelets"][0], other]
    saved["splitter"]["feature_"] = 2

    loaded = ShapeletTreeStumpClassifier.dict_to_node(saved)
    assert np.array_equal(loaded.apply(X_ts), stump.apply(X_ts))
    assert loaded.get_rule()["textual_rule"] == stump.get_rule()["textual_rule"]


def test_shapelet_selection_must_match_the_task(time_series):
    from RuleTree.stumps.transformers import ShapeletTransformer

    X_ts, y = time_series
    with pytest.raises(ValueError, match="does not match ml_task"):
        ShapeletTransformer(n_shapelets=2, sliding_window=5, selection="mi_reg").fit(
            X_ts, y, context=None, node_id=None, cache=None)


def test_stump_passes_the_original_data_to_the_splitter(diabetes):
    X, y = diabetes
    received = {}

    class RecordingSplitter(RegressionSplitter):
        def fit(self, X, y, numerical, categorical, sample_weight=None, check_input=True, *, context, node_id,
                cache, X_original=None):
            received["X_original"] = X_original
            return super().fit(X, y, numerical, categorical, sample_weight, check_input, context=context,
                               node_id=node_id, cache=cache, X_original=X_original)

    Stump(PivotTransformer(MODEL_TYPE_REG), RecordingSplitter()).fit(X[:60], y[:60], context=None, node_id=None,
                                                                     cache=None)
    assert np.array_equal(received["X_original"], X[:60])  # the data, not the distances from the pivots

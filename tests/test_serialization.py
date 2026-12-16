import copy
import json
import pickle

import numpy as np
import pytest

from RuleTree import (RuleTreeClassifier, RuleTreeCluster, RuleTreeClusterClassifier, RuleTreeClusterRegressor,
                      RuleTreeRegressor)
from RuleTree.tree.RuleTree import RuleTree
from RuleTree.utils.data_utils import json_numpy_encoder

# (estimator class, constructor arguments, dataset fixture, uses y)
MODELS = [
    (RuleTreeClassifier, {"max_depth": 3}, "iris", True),
    (RuleTreeRegressor, {"max_depth": 3}, "diabetes", True),
    (RuleTreeCluster, {"max_depth": 3}, "blobs", False),
    (RuleTreeClusterClassifier, {"max_depth": 3}, "iris", True),
    (RuleTreeClusterRegressor, {"max_depth": 3, "bic_eps": 0.5}, "diabetes", True),
]


@pytest.mark.parametrize("model_class, kwargs, dataset, supervised", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_dict_round_trip(model_class, kwargs, dataset, supervised, request):
    X, y = request.getfixturevalue(dataset)
    model = model_class(**kwargs).fit(X, y if supervised else None)

    loaded = RuleTree.from_dict(json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder)))

    assert type(loaded) is model_class
    assert loaded.get_params(deep=False).keys() == model.get_params(deep=False).keys()
    assert np.array_equal(loaded.predict(X), model.predict(X))


@pytest.mark.parametrize("model_class, kwargs, dataset, supervised", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_copy_and_pickle(model_class, kwargs, dataset, supervised, request):
    """Unfitted and fitted trees can be copied and pickled (the ensembles copy the base estimator), and
    the copies grow further as the original."""
    X, y = request.getfixturevalue(dataset)
    target = y if supervised else None
    kwargs = kwargs | {"random_state": 0}  # the same tree at every fit
    unfitted = model_class(**kwargs)

    for clone in (copy.deepcopy(unfitted), pickle.loads(pickle.dumps(unfitted))):
        assert np.array_equal(clone.fit(X, target).predict(X), model_class(**kwargs).fit(X, target).predict(X))

    model = model_class(**kwargs).fit(X, target)
    clones = [copy.deepcopy(model), pickle.loads(pickle.dumps(model))]
    grown = model.set_params(max_depth=5).partial_fit(X, target).predict(X)
    for clone in clones:
        assert clone.get_params()["max_depth"] == kwargs["max_depth"]  # a copy, not the same object
        assert np.array_equal(clone.set_params(max_depth=5).partial_fit(X, target).predict(X), grown)


@pytest.mark.parametrize("model_class, kwargs, dataset, supervised", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_round_trip_keeps_the_statistics_of_the_nodes(model_class, kwargs, dataset, supervised, request):
    """Number of instances of the nodes, and the balanced splits (computed on the data)."""
    X, y = request.getfixturevalue(dataset)
    model = model_class(**kwargs).fit(X, y if supervised else None)

    loaded = RuleTree.from_dict(json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder)))

    for node_id, node in model.get_leaf_nodes().items() | model.get_predicates().items():
        assert loaded.get_node_by_id(node_id).samples == node.samples
    if isinstance(model, RuleTreeClassifier):
        assert loaded.get_balanced_stumps(X).keys() == model.get_balanced_stumps(X).keys()


def test_unfitted_tree_cannot_be_saved():
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError, match="call fit before to_dict"):
        RuleTreeClassifier().to_dict()


def test_file_round_trip(iris, tmp_path):
    X, y = iris
    model = RuleTreeClassifier(max_depth=3).fit(X, y)
    filename = tmp_path / "tree.json"

    model.to_dict(filename=filename)
    loaded = RuleTree.from_dict(filename)

    assert np.array_equal(loaded.predict(X), model.predict(X))


def test_categorical_split_round_trip(iris_mixed):
    X, y = iris_mixed
    model = RuleTreeClassifier(max_depth=3).fit(X, y)
    assert any(node.stump.is_categorical for node in model.get_predicates().values())

    loaded = RuleTree.from_dict(json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder)))

    assert np.array_equal(loaded.predict(X), model.predict(X))
    assert loaded.get_rules()["textual_rule"] == model.get_rules()["textual_rule"]


@pytest.mark.parametrize("model_class, kwargs, dataset, supervised", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_classes_only_for_classification(model_class, kwargs, dataset, supervised, request):
    X, y = request.getfixturevalue(dataset)
    model = model_class(**kwargs).fit(X, y if supervised else None)
    dictionary = json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder))
    is_classifier = model_class in (RuleTreeClassifier, RuleTreeClusterClassifier)

    assert hasattr(model, "classes_") == is_classifier
    assert ("classes_" in dictionary) == is_classifier
    if is_classifier:
        assert np.array_equal(model.classes_, np.unique(y))
    if model_class is not RuleTreeCluster:  # the classes of the tree, or none: not repeated in the nodes
        assert all("prediction_classes_" not in node for node in dictionary["nodes"])


@pytest.mark.parametrize("model_class, kwargs, dataset, supervised", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_nodes_rebuild_classes_and_log_odds(model_class, kwargs, dataset, supervised, request):
    """The classes and the log-odds of the nodes are saved only when from_dict cannot rebuild them."""
    from RuleTree.tree.RuleTreeNode import _same_classes, _same_values

    X, y = request.getfixturevalue(dataset)
    model = model_class(**kwargs).fit(X, y if supervised else None)
    dictionary = json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder))
    loaded = RuleTree.from_dict(dictionary)

    if model_class is not RuleTreeCluster:  # the clusters keep their marker class "NA" and log-odds None
        assert all("log_odds" not in node for node in dictionary["nodes"])
    for node_id, node in model.get_leaf_nodes().items() | model.get_predicates().items():
        loaded_node = loaded.get_node_by_id(node_id)
        assert _same_classes(loaded_node.classes, node.classes)
        assert _same_values(loaded_node.log_odds, node.log_odds)


def test_log_odds_of_a_node_without_instances(iris):
    """A node that no instance reaches after update_statistics has nan log-odds, also once loaded."""
    X, y = iris
    model = RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    model.update_statistics(X[y == 0], y[y == 0])
    empty = [node for node in model.get_leaf_nodes().values() if node.samples == 0]
    assert empty and all(np.isnan(node.log_odds).all() for node in empty)

    loaded = RuleTree.from_dict(json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder)))
    assert all(np.isnan(loaded.get_node_by_id(node.node_id).log_odds).all() for node in empty)


@pytest.mark.parametrize("model_class, kwargs, dataset, supervised", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_nodes_saved_with_classes_and_log_odds_are_loaded(model_class, kwargs, dataset, supervised, request):
    """The dictionaries saved before, with prediction_classes_ and log_odds in every node, still load."""
    X, y = request.getfixturevalue(dataset)
    model = model_class(**kwargs).fit(X, y if supervised else None)
    dictionary = json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder))
    for node in dictionary["nodes"]:
        original = model.get_node_by_id(node["node_id"])
        node["prediction_classes_"] = np.array(original.classes).tolist()
        node["log_odds"] = original.log_odds if original.log_odds is None or isinstance(original.log_odds, float) \
            else np.array(original.log_odds).tolist()
    dictionary = json.loads(json.dumps(dictionary, cls=json_numpy_encoder))

    loaded = RuleTree.from_dict(dictionary)
    assert np.array_equal(loaded.predict(X), model.predict(X))
    for node_id, node in model.get_leaf_nodes().items() | model.get_predicates().items():
        loaded_node = loaded.get_node_by_id(node_id)
        assert np.array_equal(np.array(loaded_node.classes), np.array(node.classes))
        assert np.array_equal(np.array(loaded_node.log_odds, dtype=float), np.array(node.log_odds, dtype=float),
                              equal_nan=True)


def test_parameters_with_tuples_and_classes():
    """JSON has neither tuples nor classes: they are saved so that the parameters come back the same."""
    from RuleTree.stumps.Stump import _params_from_dict, _params_to_dict

    params = {"ngram_range": (1, 2), "dtype": np.float64, "nested": ((1, 2), [3, 4]), "plain": [1, 2]}

    loaded = _params_from_dict(json.loads(json.dumps(_params_to_dict(params), cls=json_numpy_encoder)))

    assert loaded == params and isinstance(loaded["ngram_range"], tuple)


def test_parameters_with_lists_of_estimators():
    """A list of estimators (e.g. the steps of a pipeline) is saved item by item, also inside tuples."""
    from RuleTree.stumps.Stump import _params_from_dict, _params_to_dict
    from RuleTree.stumps.transformers import HouseholderTransformer, TextTransformer

    params = {"steps": [TextTransformer(weighting="count", ngram_range=(1, 2)), HouseholderTransformer(tau=0.1)],
              "nested": ([TextTransformer()], 3)}

    loaded = _params_from_dict(json.loads(json.dumps(_params_to_dict(params), cls=json_numpy_encoder)))

    assert isinstance(loaded["steps"], list) and isinstance(loaded["nested"], tuple)
    assert [type(step) for step in loaded["steps"]] == [TextTransformer, HouseholderTransformer]
    assert loaded["steps"][0].get_params() == params["steps"][0].get_params()
    assert loaded["steps"][1].get_params() == params["steps"][1].get_params()
    assert isinstance(loaded["nested"][0][0], TextTransformer) and loaded["nested"][1] == 3


def test_stump_saves_only_the_text_of_its_rule(iris):
    """The rule of a saved stump is its text: the feature, the threshold, ... are in the state of the splitter."""
    X, y = iris
    model = RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    dictionary = json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder))

    for node in dictionary["nodes"]:
        if node["is_leaf"]:
            continue
        rule = model.get_node_by_id(node["node_id"]).stump.get_rule(float_precision=None)
        assert node["textual_rule"] == rule["textual_rule"]
        assert not {"blob_rule", "not_textual_rule", "not_blob_rule", "feature_name", "feature_idx", "threshold",
                    "is_categorical", "impurity"} & node.keys()
        assert node["splitter"]["feature_"] == rule["feature_idx"] and node["splitter"]["threshold_"] == rule["threshold"]


def test_stumps_saved_with_the_whole_rule_are_loaded(iris):
    """The dictionaries saved before, with all the rule (as get_rule) in every stump, still load."""
    X, y = iris
    model = RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    dictionary = model.to_dict()
    for node in dictionary["nodes"]:
        if not node["is_leaf"]:
            stump = model.get_node_by_id(node["node_id"]).stump
            node |= stump.get_rule(float_precision=None) | {"impurity": stump.impurity}

    loaded = RuleTree.from_dict(json.loads(json.dumps(dictionary, cls=json_numpy_encoder)))
    assert np.array_equal(loaded.predict(X), model.predict(X))
    for node_id, node in model.get_predicates().items():
        assert loaded.get_node_by_id(node_id).stump.get_rule() == node.stump.get_rule()


def test_loaded_xgboost_tree_prunes_as_the_original(diabetes):
    """The gain used by the gamma pruning is gain_, saved by every splitter: a loaded tree prunes as the original."""
    from RuleTree.stumps.regression import XGBoostStumpRegressor
    from RuleTree.tree.RuleTreeXGBoostRegressor import RuleTreeXGBoostRegressor

    X, y = diabetes
    y = y - y.mean()
    model = RuleTreeXGBoostRegressor(max_depth=4, gamma=0, base_stumps=XGBoostStumpRegressor(lam=1),
                                     random_state=0).fit(X, y)
    dictionary = json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder))
    loaded = RuleTree.from_dict(dictionary)

    for node in dictionary["nodes"]:
        if not node["is_leaf"]:
            assert set(node["splitter"]) == {"feature_", "threshold_", "is_categorical_", "gain_", "impurity_"}
    for node_id, node in model.get_predicates().items():
        assert loaded.get_node_by_id(node_id).stump.gain == node.stump.gain == node.stump.splitter_.gain_

    for tree in (model, loaded):
        tree.set_params(gamma=1e4).partial_fit(X, y)
    assert model.get_leaf_nodes().keys() == loaded.get_leaf_nodes().keys()
    assert len(model.get_leaf_nodes()) < 2 ** 4  # the pruning removed some splits


def test_pivot_scaler_saves_only_means_and_scales(iris):
    """The scaler of the pivot stumps saves what transform uses; the dictionaries saved before load too."""
    from RuleTree.stumps.classification import PivotTreeStumpClassifier

    X, y = iris
    model = RuleTreeClassifier(max_depth=2, base_stumps=PivotTreeStumpClassifier(), random_state=0).fit(X, y)
    dictionary = json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder))
    scalers = [node["transformer"]["scaler"] for node in dictionary["nodes"] if not node["is_leaf"]]
    assert scalers and all(set(scaler) == {"mean_", "scale_"} for scaler in scalers)

    loaded = RuleTree.from_dict(dictionary)
    assert np.array_equal(loaded.predict(X), model.predict(X))

    scaler = model.root.stump.transformer_.scaler_
    for node in dictionary["nodes"]:  # as saved before: also the variances and the number of instances
        if not node["is_leaf"]:
            node["transformer"]["scaler"] |= {"var_": scaler.var_.tolist(), "n_samples_seen_": float(scaler.n_samples_seen_)}
    assert np.array_equal(RuleTree.from_dict(dictionary).predict(X), model.predict(X))


def test_xgboost_tree_saved_with_the_similarity_scores_is_loaded(diabetes):
    from RuleTree.stumps.regression import XGBoostStumpRegressor

    X, y = diabetes
    model = RuleTreeRegressor(max_depth=2, base_stumps=XGBoostStumpRegressor(lam=1), random_state=0).fit(X, y)
    dictionary = json.loads(json.dumps(model.to_dict(), cls=json_numpy_encoder))
    for node in dictionary["nodes"]:  # as saved before
        if not node["is_leaf"]:
            splitter = model.get_node_by_id(node["node_id"]).stump.splitter_
            node["splitter"] |= {name: getattr(splitter, name)
                                 for name in ("gain", "root_similarity", "similarity_l", "similarity_r")}

    loaded = RuleTree.from_dict(json.loads(json.dumps(dictionary, cls=json_numpy_encoder)))
    assert np.allclose(loaded.predict(X), model.predict(X))

import numpy as np
import pytest

from RuleTree import RuleTreeClassifier
from RuleTree.tree.RuleTree import RuleTree


@pytest.fixture
def model(iris):
    X, y = iris
    return RuleTreeClassifier(max_depth=3).fit(X, y)


def test_get_node_by_id(model):
    nodes = model.get_predicates() | model.get_leaf_nodes()

    assert len(nodes) > 3
    for node_id, node in nodes.items():
        assert model.get_node_by_id(node_id) is node


def test_get_node_by_id_missing(model):
    assert model.get_node_by_id("Rlllllll") is None


def test_leaves_and_predicates(model):
    leaves = model.get_leaf_nodes()
    predicates = model.get_predicates()

    assert set(leaves).isdisjoint(predicates)
    assert len(leaves) == len(predicates) + 1
    assert all(node.is_leaf() for node in leaves.values())
    assert not any(node.is_leaf() for node in predicates.values())


def test_get_rules(model):
    rules = model.get_rules()

    assert rules["node_id"] == "R"
    assert not rules["is_leaf"]
    assert rules["textual_rule"].startswith("X_")
    assert rules["left_node"]["node_id"] == "Rl"
    assert rules["right_node"]["node_id"] == "Rr"


def test_get_rules_column_names(model):
    names = ["sepal length", "sepal width", "petal length", "petal width"]

    rules = model.get_rules(columns_names=names)

    assert rules["feature_name"] in names


def test_print_rules(model, capsys):
    RuleTree.print_rules(model.get_rules())

    output = capsys.readouterr().out
    assert "|---" in output
    assert "output:" in output


def test_export_graphviz(model):
    pytest.importorskip("graphviz")

    graph = model.export_graphviz()

    assert "R ->" in graph.source


def test_apply(model, iris):
    X, _ = iris

    leaves = model.apply(X)

    assert leaves.shape == (X.shape[0],)
    assert set(leaves) == set(model.get_leaf_nodes())


def test_local_interpretation(model, iris):
    X, _ = iris

    direct_prediction, biases, contributions = model.local_interpretation(X)

    assert contributions.shape == (X.shape[0], X.shape[1], len(model.classes_))
    assert np.allclose(direct_prediction, biases + contributions.sum(axis=1))


def test_update_statistics(model, iris):
    X, y = iris
    subset = np.arange(0, len(y), 2)
    predictions = model.predict(X)

    model.update_statistics(X[subset], y[subset])

    assert model.root.samples == len(subset)
    assert np.array_equal(model.predict(X), predictions)  # same splits, same majority classes


def test_print_rules_digits_in_all_the_leaves(diabetes, capsys):
    from RuleTree import RuleTreeRegressor

    X, y = diabetes
    model = RuleTreeRegressor(max_depth=2, random_state=0).fit(X, y)

    RuleTree.print_rules(model.get_rules(), digits=0)

    outputs = [line.split("output: ")[1] for line in capsys.readouterr().out.splitlines() if "output:" in line]
    assert len(outputs) == 4 and all(output.endswith(".0") for output in outputs)


@pytest.mark.parametrize("joint_contribution", [False, True])
def test_local_interpretation_of_a_regressor(diabetes, joint_contribution):
    from RuleTree import RuleTreeRegressor
    X, y = diabetes
    model = RuleTreeRegressor(max_depth=3, random_state=0).fit(X, y)

    prediction, bias, contributions = model.local_interpretation(X, joint_contribution=joint_contribution)

    assert np.allclose(prediction, model.predict(X))
    totals = [sum(c.values()) for c in contributions] if joint_contribution else contributions.sum(axis=1)
    assert np.allclose(prediction, bias + np.array(totals))


def test_max_leaf_nodes_none_is_unlimited(iris):
    X, y = iris
    model = RuleTreeClassifier(max_depth=3, random_state=0)
    reference = model.fit(X, y).predict(X)
    model.set_params(max_leaf_nodes=None)
    assert model.get_params()["max_leaf_nodes"] is None
    assert np.array_equal(model.fit(X, y).predict(X), reference)


@pytest.mark.parametrize("parameter, value", [("stump_selection", "first"), ("exceptions", "warn")])
def test_invalid_parameters_are_checked_at_fit(iris, parameter, value):
    X, y = iris
    with pytest.raises(ValueError, match=parameter):
        RuleTreeClassifier().set_params(**{parameter: value}).fit(X, y)


@pytest.mark.parametrize("stump_selection", ["random", "best"])
def test_exceptions_ignore_warns_and_makes_a_leaf(iris, stump_selection):
    from RuleTree.stumps.classification import DecisionTreeStumpClassifier

    class FailingStump(DecisionTreeStumpClassifier):
        def fit(self, *args, **kwargs):
            raise RuntimeError("broken stump")

    X, y = iris
    model = RuleTreeClassifier(base_stumps=FailingStump(), stump_selection=stump_selection)
    with pytest.raises(RuntimeError, match="broken stump"):
        model.fit(X, y)
    with pytest.warns(RuntimeWarning, match="broken stump"):
        model.set_params(exceptions="ignore").fit(X, y)
    assert model.root.is_leaf()


def test_every_tree_exposes_exceptions():
    import sklearn

    from RuleTree import RuleTreeCluster, RuleTreeClusterClassifier, RuleTreeClusterRegressor, RuleTreeRegressor
    from RuleTree.tree.RuleTreeXGBoostRegressor import RuleTreeXGBoostRegressor

    for cls in (RuleTreeClassifier, RuleTreeRegressor, RuleTreeCluster, RuleTreeClusterClassifier,
                RuleTreeClusterRegressor, RuleTreeXGBoostRegressor):
        model = cls(exceptions="ignore")
        assert sklearn.clone(model).get_params()["exceptions"] == "ignore", cls.__name__


def test_tree_saved_without_exceptions_is_loaded_with_the_default(iris):
    X, y = iris
    saved = RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y).to_dict()
    del saved["args"]["exceptions"]  # as saved before the parameter was public
    loaded = RuleTree.from_dict(saved)
    assert loaded.exceptions == "raise"

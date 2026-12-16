import json

import numpy as np
import pytest
import sklearn

from RuleTree import RuleTreeClassifier
from RuleTree.exceptions import NoSplitFoundWarning
from RuleTree.stumps.Stump import Stump
from RuleTree.stumps.splitters import ClassificationSplitter
from RuleTree.stumps.transformers import (BivariateTransformer, HouseholderTransformer, MatrixTransformer,
                                          ObliquePivotTransformer, PartialPivotTransformer, PartialProximityTransformer,
                                          PivotTransformer, ProximityPivotTransformer, ProximityTransformer,
                                          ShapeletTransformer)
from RuleTree.stumps.transformers._pivot_selection import PivotSelection
from RuleTree.utils.data_utils import json_numpy_encoder
from RuleTree.utils.define import DATA_TYPE_TABULAR, DATA_TYPE_TS, MODEL_TYPE_CLF, MODEL_TYPE_REG


@pytest.fixture(scope="module")
def time_series():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=40)
    X = rng.normal(scale=0.3, size=(40, 1, 30))
    X[y == 1, 0, 10:20] += 2
    return X, y


def json_round_trip(state):
    return json.loads(json.dumps(state, cls=json_numpy_encoder))


def test_matrix_transformer(iris_mixed, time_series):
    X, y = iris_mixed
    tree = RuleTreeClassifier()  # the context, with the cache

    transformer = MatrixTransformer()
    transformer = transformer.fit(X, y, data_type=DATA_TYPE_TABULAR,
                                  context=tree, node_id="R", cache=tree._stump_cache())

    assert transformer.transform(X) is X  # tabular data are used as they are
    assert (transformer.numerical_, transformer.categorical_) == ([1, 2], [0])
    assert tree.get_cache(transformer.cache_namespace())[("feature_types", DATA_TYPE_TABULAR)] == ([1, 2], [0])

    X_ts, y_ts = time_series
    transformer = MatrixTransformer().fit(X_ts, y_ts, data_type=DATA_TYPE_TS, context=None, node_id=None, cache=None)
    assert transformer.transform(X_ts).shape == (40, 30)  # flattened
    assert transformer.numerical_ == list(range(30))


def test_pivot_transformer(iris):
    X, y = iris
    idx = np.arange(0, len(y), 2)
    tree = RuleTreeClassifier()  # the context, with the cache

    transformer = PivotTransformer(MODEL_TYPE_CLF)
    transformer.fit(X, y, idx, data_type=DATA_TYPE_TABULAR, context=tree, node_id="R", cache=tree._stump_cache())

    candidates = len(transformer.candidates_)
    assert transformer.transform(X[idx]).shape == (len(idx), candidates)
    assert set(transformer.candidate_names_) <= set(idx)  # pivots are instances of the node
    assert ("pivot", DATA_TYPE_TABULAR, "euclidean", True) in tree.get_cache(transformer.cache_namespace())

    name = transformer.feature_id(1)
    distances = transformer.transform(X)[:, 1]
    label = transformer.candidate_labels_[1]
    assert transformer.select(1) == 0
    assert transformer.feature_id(0) == name
    assert np.allclose(transformer.transform(X)[:, 0], distances)
    # only the chosen pivot is kept, also its target
    assert len(transformer.candidates_) == len(transformer.candidate_names_) == len(transformer.candidate_labels_) == 1
    assert transformer.candidate_labels_[0] == label == y[int(name)]

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(X), transformer.transform(X))
    assert loaded.feature_id(0) == name


@pytest.mark.parametrize("transformer_class", [PivotTransformer, ProximityPivotTransformer, ObliquePivotTransformer])
def test_pivot_transformers_use_the_categorical_features(transformer_class):
    """The categorical features are one-hot encoded: a pivot separates the classes of a color."""
    rng = np.random.default_rng(0)
    X = np.empty((200, 2), dtype=object)
    X[:, 0], X[:, 1] = rng.choice(["red", "green", "blue"], 200), rng.normal(size=200)
    y = (X[:, 0] == "red").astype(int)

    transformer = transformer_class().fit(X, y, context=None, node_id=None, cache=None)
    model = RuleTreeClassifier(max_depth=1, random_state=0,
                               base_stumps=Stump(transformer_class(), ClassificationSplitter())).fit(X, y)

    assert transformer.categories_ == [["blue", "green", "red"]]
    assert model.score(X, y) >= 0.95  # about 0.7 (the majority class) without the color

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(X)[:, 0], transformer.transform(X)[:, 0])


def test_pivot_transformer_only_categorical_features(iris_mixed):
    X, y = iris_mixed

    transformer = PivotTransformer().fit(X[:, [0]], y, context=None, node_id=None, cache=None)

    assert transformer.transform(X[:, [0]]).shape == (len(y), len(transformer.candidate_names_))


def test_pivot_transformer_unseen_category(iris_mixed):
    """A value not seen in training is encoded as all zeros: it has a distance, not an error."""
    X, y = iris_mixed
    transformer = PivotTransformer().fit(X, y, context=None, node_id=None, cache=None)

    X_new = X[:3].copy()
    X_new[:, 0] = "purple"

    assert np.isfinite(transformer.transform(X_new)).all()


def test_pivot_transformer_state_without_categories(iris):
    """A state saved before the categorical features were encoded is still loaded."""
    X, y = iris
    transformer = PivotTransformer().fit(X, y, context=None, node_id=None, cache=None)
    state = json_round_trip(transformer.get_state())
    del state["categories"]

    loaded = sklearn.clone(transformer).set_state(state)

    assert np.allclose(loaded.transform(X)[:, 0], transformer.transform(X)[:, 0])


def test_shapelet_transformer(time_series):
    X, y = time_series

    transformer = ShapeletTransformer(n_shapelets=3, sliding_window=10, selection="random")
    transformer = transformer.fit(X, y, context=None, node_id=None, cache=None)

    assert transformer.transform(X).shape == (len(y), 3)
    assert transformer.numerical_ == [0, 1, 2]

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(X), transformer.transform(X))

    # select keeps only the chosen shapelet: the same distances, in the only column left
    distances, chosen = transformer.transform(X)[:, 2], transformer.st_.shapelets[2]
    assert transformer.select(2) == 0
    assert transformer.numerical_ == [0] and transformer.categorical_ == []
    assert transformer.st_.shapelets.shape == (1, *chosen.shape) and np.array_equal(transformer.st_.shapelets[0], chosen)
    assert np.allclose(transformer.transform(X)[:, 0], distances)
    assert len(transformer.get_state()["shapelets"]) == 1

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(X), transformer.transform(X))

    with pytest.warns(UserWarning, match="sample_weight is not supported"):  # ignored, with a warning
        ShapeletTransformer(n_shapelets=3, sliding_window=5, selection="random").fit(
            X, y, sample_weight=np.ones(len(y)), context=None, node_id=None, cache=None)


def test_partial_pivot_transformer(iris):
    X, y = iris

    transformer = PartialPivotTransformer(n_shapelets=3).fit(X, y, context=None, node_id=None, cache=None)
    assert transformer.refit_after_select
    assert transformer.transform(X).shape[1] == len(transformer.st_.shapelets)

    distances = transformer.transform(X)[:, 1]
    assert transformer.select(1) == 0
    assert np.allclose(transformer.transform(X)[:, 0], distances)

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(X), transformer.transform(X))


@pytest.mark.parametrize("transformer, data_types", [
    (MatrixTransformer(), {"tabular", "ts", "image"}),
    (PivotTransformer(), {"tabular", "ts", "image"}),
    (PartialPivotTransformer(), {"tabular"}),
    (ShapeletTransformer(), {"ts"}),
    (HouseholderTransformer(), {"tabular"}),
    (BivariateTransformer(), {"tabular"}),
    (ProximityTransformer(), {"ts"}),
    (PartialProximityTransformer(), {"tabular"}),
    (ProximityPivotTransformer(), {"tabular", "ts", "image"}),
    (ObliquePivotTransformer(), {"tabular", "ts", "image"}),
], ids=["Matrix", "Pivot", "PartialPivot", "Shapelet", "Householder", "Bivariate", "Proximity", "PartialProximity",
        "ProximityPivot", "ObliquePivot"])
def test_supported_data_types(transformer, data_types):
    assert set(transformer.supported_data_types) == data_types
    assert sklearn.clone(transformer).get_params() == transformer.get_params()


@pytest.mark.parametrize("transformer", [HouseholderTransformer(), BivariateTransformer(n_orientations=6),
                                         BivariateTransformer(MODEL_TYPE_REG, n_orientations=6)],
                         ids=["Householder", "Bivariate-clf", "Bivariate-reg"])
def test_oblique_transformer(transformer, iris_mixed):
    """Each column is a linear combination of the numerical features; select keeps one of them."""
    X, y = iris_mixed  # column 0 is categorical: it is not combined
    idx = np.arange(0, len(y), 2)

    transformer.fit(X, y.astype(float) if transformer.get_params().get("ml_task") == MODEL_TYPE_REG else y, idx,
                    data_type=DATA_TYPE_TABULAR, context=None, node_id=None, cache=None)

    X_transformed = transformer.transform(X)
    assert transformer.num_pre_transformed_ == [1, 2]
    for column in range(X_transformed.shape[1]):
        features, coefficients = transformer.combination(column)
        assert set(features) <= {1, 2}
        assert np.allclose(X_transformed[:, column], X[:, features].astype(float) @ coefficients)

    column = X_transformed.shape[1] - 1
    name = transformer.feature_id(column)
    assert transformer.select(column) == 0
    assert transformer.feature_id(0) == name
    assert np.allclose(transformer.transform(X)[:, 0], X_transformed[:, column])

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(X), transformer.transform(X))


@pytest.mark.parametrize("transformer, n_used", [(HouseholderTransformer(), None),
                                                 (BivariateTransformer(n_orientations=6), 2)],
                         ids=["Householder", "Bivariate"])
def test_oblique_select_keeps_only_the_combined_features(transformer, n_used, iris):
    """After select, only the features with a non-zero coefficient in the chosen direction are kept and saved."""
    X, y = iris
    transformer.fit(X, y, context=None, node_id=None, cache=None)
    X_transformed = transformer.transform(X)
    column = X_transformed.shape[1] - 1
    features, coefficients = transformer.combination(column)
    n_nonzero = np.count_nonzero(transformer.coefficients_[:, column])

    transformer.select(column)
    assert len(transformer.num_pre_transformed_) == transformer.coefficients_.shape[0] == (n_used or n_nonzero)
    assert transformer.combination(0) == (features, coefficients)
    assert np.allclose(transformer.transform(X)[:, 0], X_transformed[:, column])
    assert len(json_round_trip(transformer.get_state())["num_pre_transformed"]) == len(transformer.num_pre_transformed_)

    # a state saved before select dropped the features: all of them, with zero coefficients, still loads
    old = {"num_pre_transformed": [0, 1, 2, 3], "coefficients": np.zeros((4, 1)).tolist()}
    for feature, coefficient in zip(features, coefficients):
        old["coefficients"][feature][0] = coefficient
    loaded = sklearn.clone(transformer).set_state(old)
    assert np.allclose(loaded.transform(X), transformer.transform(X))
    assert loaded.feature_id(0) == transformer.feature_id(0)


def test_householder_transformer_reflects_the_principal_component():
    """The reflection maps the principal component of the node onto an axis."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1)) @ np.array([[0.6, 0.8]]) + rng.normal(scale=0.01, size=(200, 2))

    transformer = HouseholderTransformer().fit(X, np.zeros(200), context=None, node_id=None, cache=None)

    projected = transformer.transform(X)
    assert np.isclose(projected.var(axis=0).max(), X.var(axis=0).sum(), rtol=1e-3)  # all the variance on one axis


def test_oblique_transformers_need_numerical_features(iris_mixed):
    X, y = iris_mixed

    with pytest.raises(NoSplitFoundWarning):
        HouseholderTransformer().fit(X[:, [0]], y, context=None, node_id=None, cache=None)
    with pytest.raises(NoSplitFoundWarning, match="two numerical"):
        BivariateTransformer().fit(X[:, [0, 1]], y, context=None, node_id=None, cache=None)


@pytest.mark.parametrize("transformer, dataset", [
    (ProximityTransformer(n_shapelets=4, sliding_window=10, selection="random"), "time_series"),
    (PartialProximityTransformer(n_shapelets=6, random_state=0), "iris"),
], ids=["Proximity", "PartialProximity"])
def test_proximity_transformer(transformer, dataset, request):
    """One 0/1 column per pair of references: 1 where the instance is closer to the second one."""
    X, y = request.getfixturevalue(dataset)

    transformer.fit(X, y, context=None, node_id=None, cache=None)

    distances = transformer.st_.transform(X)
    comparisons = transformer.transform(X)
    assert comparisons.shape == (len(y), len(transformer.pairs_))
    for column, (i, j) in enumerate(transformer.pairs_):
        assert np.array_equal(comparisons[:, column], distances[:, i] > distances[:, j])

    column = len(transformer.pairs_) - 1
    assert transformer.select(column) == 0
    assert len(transformer.st_.shapelets) == 2 and transformer.pairs_ == [(0, 1)]
    assert np.array_equal(transformer.transform(X)[:, 0], comparisons[:, column])

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.array_equal(loaded.transform(X), transformer.transform(X))


def test_partial_proximity_compares_pivots_on_the_same_features(iris):
    X, y = iris

    for same_features in (True, False):
        transformer = PartialProximityTransformer(n_shapelets=6, n_features_strategy=(1, 2), random_state=0,
                                                  proximity_on_same_features=same_features)
        transformer.fit(X, y, context=None, node_id=None, cache=None)
        used = ~np.isnan(transformer.st_.shapelets)
        same = [np.array_equal(used[i], used[j]) for i, j in transformer.pairs_]
        assert all(same) if same_features else len(transformer.pairs_) == 15


def test_proximity_transformer_needs_two_shapelets(time_series):
    X, y = time_series

    with pytest.raises(NoSplitFoundWarning, match="two shapelets"):
        ProximityTransformer(n_shapelets=1, sliding_window=10, selection="random").fit(X, y, context=None,
                                                                                     node_id=None, cache=None)


@pytest.mark.parametrize("discriminative, max_per_class", [("tree", 1), ("householder", 2), ("bivariate", 2)])
def test_pivot_selection_discriminatives(discriminative, max_per_class, iris):
    """The discriminative pivots of each class are instances of the class: one, or the ones of an oblique split."""
    X, y = iris
    distance_matrix = np.linalg.norm(X[:, None] - X[None], axis=2)

    selection = PivotSelection(MODEL_TYPE_CLF, discriminative=discriminative, random_state=0)
    selection.fit(X, y, distance_matrix, np.arange(len(y)))

    labels = y[selection.discriminative_names_]
    assert all(0 < np.sum(labels == label) <= max_per_class for label in np.unique(y))
    assert np.array_equal(selection.candidate_labels_, y[selection.candidate_names_])


def test_pivot_selection_unknown_discriminative(iris):
    X, y = iris

    with pytest.raises(ValueError, match="discriminative"):
        PivotSelection(MODEL_TYPE_CLF, discriminative="forest").fit(X, y, np.ones((len(y), len(y))), np.arange(len(y)))


@pytest.mark.parametrize("ml_task", [MODEL_TYPE_CLF, MODEL_TYPE_REG])
def test_proximity_pivot_transformer(ml_task, iris):
    X, y = iris
    target = y if ml_task == MODEL_TYPE_CLF else X[:, 3]

    transformer = ProximityPivotTransformer(ml_task, tree_params={"random_state": 0})
    transformer = transformer.fit(X, target, context=None, node_id=None, cache=None)

    labels = dict(zip(transformer.candidate_names_, transformer.candidate_labels_))
    distances = PivotTransformer.transform(transformer, X)
    comparisons = transformer.transform(X)
    assert comparisons.shape == (len(y), len(transformer.pairs_))
    for column, (a, b) in enumerate(transformer.pairs_):
        assert np.array_equal(comparisons[:, column], distances[:, a] > distances[:, b])
        if ml_task == MODEL_TYPE_CLF:  # only pivots of different classes
            assert labels[transformer.candidate_names_[a]] != labels[transformer.candidate_names_[b]]

    column = len(transformer.pairs_) - 1
    pair = transformer.feature_id(column)
    assert transformer.select(column) == 0
    assert transformer.feature_id(0) == pair
    assert np.array_equal(transformer.transform(X)[:, 0], comparisons[:, column])

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.array_equal(loaded.transform(X), transformer.transform(X))
    assert loaded.feature_id(0) == pair


@pytest.mark.parametrize("oblique_split_type", ["householder", "bivariate"])
def test_oblique_pivot_transformer(oblique_split_type, iris):
    """Each column is a linear combination of the distances from the candidate pivots."""
    X, y = iris

    transformer = ObliquePivotTransformer(oblique_split_type=oblique_split_type, n_orientations=4,
                                          tree_params={"random_state": 0})
    transformer.fit(X, y, context=None, node_id=None, cache=None)

    distances = PivotTransformer.transform(transformer, X)
    names = list(transformer.candidate_names_)
    X_transformed = transformer.transform(X)
    for column in range(X_transformed.shape[1]):
        pivots, coefficients = transformer.combination(column)
        assert np.allclose(X_transformed[:, column], distances[:, [names.index(p) for p in pivots]] @ coefficients)

    column = X_transformed.shape[1] - 1
    pivots = transformer.feature_id(column)
    assert transformer.select(column) == 0
    assert transformer.feature_id(0) == pivots
    assert np.allclose(transformer.transform(X)[:, 0], X_transformed[:, column])
    # only the pivots combined by the chosen direction are kept (two for a bivariate direction)
    assert sorted(int(name) for name in transformer.candidate_names_) == sorted(pivots)
    assert len(transformer.candidates_) == len(transformer.candidate_labels_) == len(pivots)
    if oblique_split_type == "bivariate":
        assert len(pivots) == 2

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(X), transformer.transform(X))
    assert len(loaded.candidates_) == len(pivots) and loaded.feature_id(0) == pivots


def test_pivots_do_not_depend_on_the_scale_of_the_features():
    """The pivots are chosen on the standardized features, as the distances of the split."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    X_rescaled = X * np.array([1000.0, 1.0, 0.001, 1.0])

    transformer = PivotTransformer(tree_params={"random_state": 0})
    pivots = sklearn.clone(transformer).fit(X, y, context=None, node_id=None, cache=None).pivots_
    pivots_rescaled = sklearn.clone(transformer).fit(X_rescaled, y, context=None, node_id=None, cache=None).pivots_

    assert pivots == pivots_rescaled


@pytest.mark.parametrize("transformer_class", [PivotTransformer, ProximityPivotTransformer, ObliquePivotTransformer])
def test_pivot_transformers_without_standardization(transformer_class, iris):
    """With standardize=False the distances are on the features as they are; the state is saved without scaler."""
    X, y = iris
    transformer = transformer_class(standardize=False).fit(X, y, context=None, node_id=None, cache=None)
    standardized = transformer_class().fit(X, y, context=None, node_id=None, cache=None)

    assert transformer.scaler_ is None
    assert np.allclose(transformer.candidates_, X[transformer.candidate_names_])
    assert not np.allclose(standardized.candidates_, X[standardized.candidate_names_])
    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    # scikit-learn computes euclidean distances as dot products: 0 can become about 1e-8, depending on the BLAS
    assert np.allclose(loaded.transform(X)[:, 0], transformer.transform(X)[:, 0], atol=1e-6)


def test_pivot_distances_without_standardization(iris):
    X, y = iris
    transformer = PivotTransformer(standardize=False).fit(X, y, context=None, node_id=None, cache=None)

    distances = np.linalg.norm(X[:, None, :] - X[transformer.candidate_names_][None], axis=2)

    assert np.allclose(transformer.transform(X), distances, atol=1e-6)  # computed by scikit-learn as a dot product


def test_text_transformer():
    """The TF-IDF weights of scikit-learn, one feature per word; a stump on texts, saved and loaded."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    from RuleTree.stumps.Stump import Stump
    from RuleTree.stumps.splitters import ClassificationSplitter
    from RuleTree.stumps.transformers import TextTransformer
    from RuleTree.tree.RuleTree import RuleTree

    texts = np.array(["the team scored a goal", "a late goal in the final", "the team won the final",
                      "the chef baked bread", "bread with garlic and oil", "the chef cooked the soup"] * 5)
    y = np.array([0, 0, 0, 1, 1, 1] * 5)

    transformer = TextTransformer(ngram_range=(1, 2)).fit(texts, y, data_type="text", context=None, node_id=None,
                                                           cache=None)
    expected = TfidfVectorizer(ngram_range=(1, 2)).fit(texts)
    assert transformer.vocabulary_ == expected.get_feature_names_out().tolist()
    assert np.allclose(transformer.transform(texts[:3]), expected.transform(texts[:3]).toarray())
    assert transformer.supported_data_types == ("text",)

    stump = Stump(TextTransformer(), ClassificationSplitter())
    model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=stump).fit(X_txt=texts, y=y)
    loaded = RuleTree.from_dict(json_round_trip(model.to_dict()))

    assert np.mean(model.predict(X_txt=texts) == y) == 1.0
    assert model.root.stump.feature_original in model.root.stump.transformer_.vocabulary_  # a word
    assert np.array_equal(loaded.predict(X_txt=texts), model.predict(X_txt=texts))


def test_text_transformer_old_name():
    """TfidfTransformer is the old name of TextTransformer: the trees saved with it are still loaded."""
    from RuleTree.stumps.Stump import Stump
    from RuleTree.stumps.splitters import ClassificationSplitter
    from RuleTree.stumps.transformers import TextTransformer, TfidfTransformer
    from RuleTree.tree.RuleTree import RuleTree

    assert TfidfTransformer is TextTransformer
    texts = np.array(["the team scored a goal", "a late goal in the final", "the chef baked bread", "bread and oil"])
    y = np.array([0, 0, 1, 1])
    model = RuleTreeClassifier(max_depth=1, random_state=0,
                               base_stumps=Stump(TextTransformer(), ClassificationSplitter())).fit(X_txt=texts, y=y)

    saved = json.dumps(model.to_dict(), cls=json_numpy_encoder)
    assert "TextTransformer.TextTransformer" in saved
    old = saved.replace("TextTransformer.TextTransformer", "TfidfTransformer.TfidfTransformer")  # as saved before
    loaded = RuleTree.from_dict(json.loads(old))
    assert np.array_equal(loaded.predict(X_txt=texts), model.predict(X_txt=texts))


TEXTS = np.array(["the team scored a goal", "a late goal in the final goal", "the team won the final",
                  "the chef baked bread", "bread with garlic and oil and bread", "the chef cooked the soup"] * 5)
TEXT_LABELS = np.array([0, 0, 0, 1, 1, 1] * 5)


def test_text_transformer_counts_and_frequencies():
    """count: the occurrences of each word (or sequence); frequency: divided by the words of the text."""
    from sklearn.feature_extraction.text import CountVectorizer

    from RuleTree.stumps.transformers import TextTransformer

    texts = np.array(list(TEXTS[:6]) + ["the and a", ""])  # only stop words, no words at all
    kwargs = {"ngram_range": (1, 2), "stop_words": "english"}
    counts = TextTransformer(weighting="count", **kwargs).fit(texts, None, data_type="text", context=None,
                                                              node_id=None, cache=None)
    expected = CountVectorizer(**kwargs).fit(texts)
    assert counts.vocabulary_ == expected.get_feature_names_out().tolist() and counts.idf_ is None
    assert np.array_equal(counts.transform(texts), expected.transform(texts).toarray())

    frequencies = TextTransformer(weighting="frequency", **kwargs).fit(texts, None, data_type="text", context=None,
                                                                       node_id=None, cache=None)
    words = np.array([len(CountVectorizer(stop_words="english").build_analyzer()(text)) for text in texts])
    assert words.tolist() == [3, 4, 3, 3, 4, 3, 0, 0]  # the words without the stop words, not the sequences
    with np.errstate(invalid="ignore", divide="ignore"):
        expected_frequencies = np.nan_to_num(counts.transform(texts) / words[:, None])
    assert np.allclose(frequencies.transform(texts), expected_frequencies)
    assert np.all(frequencies.transform(texts)[-2:] == 0)


@pytest.mark.parametrize("weighting, name", [("count", "count(goal)"), ("frequency", "freq(goal)")])
def test_text_transformer_select_keeps_only_the_word(weighting, name):
    """With counts and frequencies the state after select is the chosen word, and the values do not change."""
    from RuleTree.stumps.transformers import TextTransformer

    transformer = TextTransformer(weighting=weighting).fit(TEXTS, TEXT_LABELS, data_type="text", context=None,
                                                           node_id=None, cache=None)
    column = transformer.vocabulary_.index("goal")
    values = transformer.transform(TEXTS)[:, column]
    assert transformer.feature_id(column) == name

    assert transformer.select(column) == 0
    assert transformer.vocabulary_ == ["goal"] and transformer.numerical_ == [0]
    assert np.allclose(transformer.transform(TEXTS)[:, 0], values)
    assert transformer.get_state() == {"vocabulary": ["goal"]} and transformer.feature_id(0) == name

    loaded = sklearn.clone(transformer).set_state(json_round_trip(transformer.get_state()))
    assert np.allclose(loaded.transform(TEXTS), transformer.transform(TEXTS))


def test_text_transformer_tfidf_keeps_the_vocabulary():
    from RuleTree.stumps.transformers import TextTransformer

    transformer = TextTransformer().fit(TEXTS, TEXT_LABELS, data_type="text", context=None, node_id=None, cache=None)
    vocabulary, values = list(transformer.vocabulary_), transformer.transform(TEXTS)
    assert transformer.select(3) == 3
    assert transformer.vocabulary_ == vocabulary and np.allclose(transformer.transform(TEXTS), values)
    assert set(transformer.get_state()) == {"vocabulary", "idf"}


@pytest.mark.parametrize("weighting", ["tfidf", "count", "frequency"])
def test_text_transformer_in_a_tree(weighting):
    from RuleTree.stumps.Stump import Stump
    from RuleTree.stumps.splitters import ClassificationSplitter
    from RuleTree.stumps.transformers import TextTransformer
    from RuleTree.tree.RuleTree import RuleTree

    stump = Stump(TextTransformer(weighting=weighting), ClassificationSplitter())
    model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=stump).fit(X_txt=TEXTS, y=TEXT_LABELS)
    dictionary = json_round_trip(model.to_dict())
    loaded = RuleTree.from_dict(dictionary)

    assert np.mean(model.predict(X_txt=TEXTS) == TEXT_LABELS) == 1.0
    assert np.array_equal(loaded.predict(X_txt=TEXTS), model.predict(X_txt=TEXTS))
    assert loaded.get_rules()["textual_rule"] == model.get_rules()["textual_rule"]
    states = [node["transformer"] for node in dictionary["nodes"] if not node["is_leaf"]]
    if weighting == "tfidf":
        assert all(len(state["vocabulary"]) > 1 and "idf" in state for state in states)
    else:
        assert all(set(state) == {"vocabulary"} and len(state["vocabulary"]) == 1 for state in states)
        prefix = {"count": "count(", "frequency": "freq("}[weighting]
        assert model.get_rules()["textual_rule"].startswith(prefix)


def test_text_transformer_saved_before_weighting_is_tfidf():
    """A tree saved before the parameter weighting existed is loaded with the TF-IDF weights, as it was fitted."""
    from RuleTree.stumps.Stump import Stump
    from RuleTree.stumps.splitters import ClassificationSplitter
    from RuleTree.stumps.transformers import TextTransformer
    from RuleTree.tree.RuleTree import RuleTree

    stump = Stump(TextTransformer(), ClassificationSplitter())
    model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=stump).fit(X_txt=TEXTS, y=TEXT_LABELS)
    old = json_round_trip(model.to_dict())

    def remove_weighting(value):  # the parameters of the transformers, wherever they are saved
        if isinstance(value, dict):
            if value.get("__estimator__", "").endswith("TextTransformer"):
                assert value["params"].pop("weighting") == "tfidf"
            for item in value.values():
                remove_weighting(item)
        elif isinstance(value, list):
            for item in value:
                remove_weighting(item)

    remove_weighting(old)
    assert '"weighting"' not in json.dumps(old)

    loaded = RuleTree.from_dict(old)
    assert loaded.root.stump.transformer_.weighting == "tfidf"
    assert np.array_equal(loaded.predict(X_txt=TEXTS), model.predict(X_txt=TEXTS))


def test_text_transformer_invalid_weighting():
    from RuleTree.stumps.transformers import TextTransformer

    with pytest.raises(ValueError, match="weighting must be one of"):
        TextTransformer(weighting="bm25").fit(TEXTS, TEXT_LABELS, context=None, node_id=None, cache=None)


def text_pipeline(weighting="frequency", second=None):
    from RuleTree.stumps.transformers import TextTransformer, TransformerPipeline

    return TransformerPipeline([TextTransformer(weighting=weighting),
                                second if second is not None else HouseholderTransformer(random_state=0)])


@pytest.mark.parametrize("weighting, prefix", [("frequency", "freq("), ("count", "count(")])
def test_pipeline_text_oblique_in_a_tree(weighting, prefix):
    """Oblique splits on the weights of words: each node keeps (and saves) only the words of its combination."""
    import pickle

    from RuleTree.tree.RuleTree import RuleTree

    stump = Stump(text_pipeline(weighting), ClassificationSplitter())
    model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=stump).fit(X_txt=TEXTS, y=TEXT_LABELS)
    assert np.mean(model.predict(X_txt=TEXTS) == TEXT_LABELS) == 1.0

    for node in model.get_predicates().values():
        text, oblique = node.stump.transformer_.steps_
        assert prefix in node.stump.get_rule()["textual_rule"]
        assert oblique.num_pre_transformed_ == list(range(len(text.vocabulary_)))
        words = [f"{prefix}{word})" for word in text.vocabulary_]
        assert all(word in node.stump.get_rule()["textual_rule"] for word in words)

    dictionary = json_round_trip(model.to_dict())
    states = [node["transformer"]["steps"][0] for node in dictionary["nodes"] if not node["is_leaf"]]
    assert all(set(state) == {"vocabulary"} and 1 <= len(state["vocabulary"]) <= 3 for state in states)
    new_texts = np.array(["a goal in the last minute", "bread and butter", "the final"])
    for loaded in (RuleTree.from_dict(dictionary), pickle.loads(pickle.dumps(model))):
        assert np.array_equal(loaded.predict(X_txt=TEXTS), model.predict(X_txt=TEXTS))
        assert np.array_equal(loaded.predict(X_txt=new_texts), model.predict(X_txt=new_texts))
        assert loaded.get_rules()["textual_rule"] == model.get_rules()["textual_rule"]


def test_pipeline_select_keeps_the_values():
    """Outside a tree: after select the chosen column is the same, computed from the words kept."""
    pipeline = text_pipeline().fit(TEXTS, TEXT_LABELS, data_type="text", context=None, node_id=None, cache=None)
    column = 3
    values, name = pipeline.transform(TEXTS)[:, column], pipeline.feature_id(column)

    assert pipeline.select(column) == 0
    assert np.allclose(pipeline.transform(TEXTS)[:, 0], values) and pipeline.feature_id(0) == name
    assert pipeline.numerical_ == [0] and pipeline.categorical_ == []


def test_pipeline_tfidf_keeps_the_vocabulary():
    """The TF-IDF weights are normalized over all the words: the whole vocabulary stays."""
    pipeline = text_pipeline("tfidf").fit(TEXTS, TEXT_LABELS, data_type="text", context=None, node_id=None,
                                          cache=None)
    vocabulary, values = list(pipeline.steps_[0].vocabulary_), pipeline.transform(TEXTS)[:, 2]
    pipeline.select(2)
    assert pipeline.steps_[0].vocabulary_ == vocabulary
    assert np.allclose(pipeline.transform(TEXTS)[:, 0], values)


def test_pipeline_bivariate_on_texts():
    from RuleTree.stumps.transformers import TextTransformer, TransformerPipeline

    pipeline = TransformerPipeline([TextTransformer(weighting="count", max_features=8),
                                    BivariateTransformer(tree_params={"random_state": 0})])
    stump = Stump(pipeline, ClassificationSplitter())
    model = RuleTreeClassifier(max_depth=1, random_state=0, base_stumps=stump).fit(X_txt=TEXTS, y=TEXT_LABELS)
    assert len(model.root.stump.transformer_.steps_[0].vocabulary_) <= 2
    assert np.mean(model.predict(X_txt=TEXTS) == TEXT_LABELS) > 0.8


def test_pipeline_first_steps_fitted_once():
    """The steps before the last are fitted once per tree, and each node has its own copy."""
    stump = Stump(text_pipeline(), ClassificationSplitter())
    model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=stump).fit(X_txt=TEXTS, y=TEXT_LABELS)
    pipeline = model.root.stump.transformer_
    cached = [value for key, value in model.get_cache(pipeline.cache_namespace()).items() if key[0] == "step"]
    assert len(cached) == 1
    text, matrix = cached[0]
    assert matrix.shape == (len(TEXTS), len(text.vocabulary_)) and text is not pipeline.steps_[0]
    assert len(text.vocabulary_) > len(pipeline.steps_[0].vocabulary_)  # the copy of the node was reduced


def test_pipeline_of_one_step_is_the_step():
    from RuleTree.stumps.transformers import TextTransformer, TransformerPipeline

    alone = RuleTreeClassifier(max_depth=2, random_state=0,
                               base_stumps=Stump(TextTransformer(weighting="count"), ClassificationSplitter()))
    piped = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=Stump(
        TransformerPipeline([TextTransformer(weighting="count")]), ClassificationSplitter()))
    alone.fit(X_txt=TEXTS, y=TEXT_LABELS)
    piped.fit(X_txt=TEXTS, y=TEXT_LABELS)
    assert piped.get_rules()["textual_rule"] == alone.get_rules()["textual_rule"]
    assert np.array_equal(piped.predict(X_txt=TEXTS), alone.predict(X_txt=TEXTS))


def test_pipeline_names_the_columns_of_tabular_data(iris):
    """The default name of a step: an integer feature id is a column of its input, X_<index> for the data."""
    from RuleTree.stumps.transformers import TransformerPipeline

    X, y = iris
    pipeline = TransformerPipeline([MatrixTransformer(), HouseholderTransformer(random_state=0)])
    model = RuleTreeClassifier(max_depth=2, random_state=0,
                               base_stumps=Stump(pipeline, ClassificationSplitter())).fit(X, y)
    assert model.score(X, y) > 0.9
    assert all("X_" in rule for rule in model.get_rules()["textual_rule"].split("\n") if "<=" in rule)
    assert pipeline.supported_data_types == tuple(MatrixTransformer().supported_data_types)  # the first step


def test_pipeline_parameters():
    from RuleTree.stumps.transformers import TextTransformer, TransformerPipeline

    pipeline = text_pipeline("count")
    clone = sklearn.clone(pipeline)
    assert clone.steps is not pipeline.steps and clone.steps[0] is not pipeline.steps[0]
    assert clone.steps[0].get_params() == pipeline.steps[0].get_params()
    assert pipeline.supported_data_types == ("text",) and not pipeline.refit_after_select
    assert TransformerPipeline([TextTransformer()]).cache_namespace() != TransformerPipeline(
        [TextTransformer(weighting="count")]).cache_namespace()


@pytest.mark.parametrize("steps, message", [([], "at least one step"),
                                            (None, "at least one step"),
                                            ("text-text", "does not take feature matrices")])
def test_pipeline_invalid_steps(steps, message):
    from RuleTree.stumps.transformers import TextTransformer, TransformerPipeline

    if steps == "text-text":
        steps = [TextTransformer(), TextTransformer()]
    with pytest.raises(ValueError, match=message):
        TransformerPipeline(steps).fit(TEXTS, TEXT_LABELS, context=None, node_id=None, cache=None)


def random_texts(n=300, seed=0):
    """Texts of random words, the first ones more frequent (w0 the most), with some stop words."""
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(120)] + ["the", "and", "of", "a"]
    weights = 1 / np.arange(1, len(words) + 1)
    p = weights / weights.sum()
    return np.array([" ".join(rng.choice(words, size=rng.integers(0, 12), p=p)) for _ in range(n)]), rng


@pytest.mark.parametrize("kwargs", [{}, {"max_features": 20}, {"max_features": 15, "min_df": 3},
                                    {"max_features": 40, "min_df": 0.03}, {"ngram_range": (1, 2), "max_features": 30},
                                    {"stop_words": "english", "max_features": 25}])
@pytest.mark.parametrize("weighting", ["tfidf", "count"])
def test_text_transformer_fit_on_node_as_scikit_learn(kwargs, weighting):
    """The vocabulary and the idf of a node are the ones of scikit-learn's vectorizers fitted on its texts alone."""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    from RuleTree.stumps.transformers import TextTransformer

    texts, rng = random_texts()
    cache = {}
    for _ in range(5):  # nodes of the same tree: the counts are computed once
        idx = np.sort(rng.choice(len(texts), size=rng.integers(30, 200), replace=False))
        transformer = TextTransformer(weighting=weighting, fit_on="node", **kwargs).fit(
            texts, None, idx, data_type="text", context=None, node_id=None, cache=cache)
        params = {"max_features": 1000} | kwargs  # the default of TextTransformer
        expected = (TfidfVectorizer if weighting == "tfidf" else CountVectorizer)(**params).fit(texts[idx])
        assert transformer.vocabulary_ == expected.get_feature_names_out().tolist()
        assert np.allclose(transformer.transform(texts), expected.transform(texts).toarray())
        if weighting == "tfidf":
            assert np.allclose(transformer.idf_, expected.idf_)

    (namespace, values), = cache.items()
    assert [key[0] for key in values] == ["counts"]  # no vocabulary of a node in the cache


@pytest.mark.parametrize("kwargs", [{}, {"max_features": 20, "min_df": 2}, {"ngram_range": (1, 2)}])
def test_text_transformer_fit_on_all_as_scikit_learn(kwargs):
    """fit_on='all' (the default): the vocabulary of all the texts, whatever the node."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    from RuleTree.stumps.transformers import TextTransformer

    texts, _ = random_texts()
    cache = {}
    first = TextTransformer(**kwargs).fit(texts, None, np.arange(50), data_type="text", context=None, node_id=None,
                                          cache=cache)
    second = TextTransformer(**kwargs).fit(texts, None, np.arange(50, 80), data_type="text", context=None,
                                           node_id=None, cache=cache)
    expected = TfidfVectorizer(**({"max_features": 1000} | kwargs)).fit(texts)
    assert first.vocabulary_ == expected.get_feature_names_out().tolist() and np.allclose(first.idf_, expected.idf_)
    assert second.vocabulary_ is first.vocabulary_  # shared, not copied


@pytest.mark.parametrize("weighting", ["tfidf", "count", "frequency"])
def test_text_transformer_fit_on_node_in_a_tree(weighting):
    """Each node has the vocabulary of its texts, saved with it."""
    import pickle

    from sklearn.feature_extraction.text import CountVectorizer

    from RuleTree.stumps.transformers import TextTransformer
    from RuleTree.tree.RuleTree import RuleTree

    texts, rng = random_texts(400)
    has = lambda word: np.array([word in text.split() for text in texts])
    y = ((has("w0") & has("w3")) | (~has("w0") & has("w5"))).astype(int)  # w5 matters where w0 is not
    stump = Stump(TextTransformer(weighting=weighting, max_features=10, fit_on="node"), ClassificationSplitter())
    model = RuleTreeClassifier(max_depth=3, random_state=0, base_stumps=stump).fit(X_txt=texts, y=y)

    assert len(model.get_predicates()) > 1
    root, left = model.root, model.root.node_l
    assert not left.is_leaf()
    values = root.stump.transformer_.transform(texts)[:, root.stump.splitter_.feature_]
    texts_left = texts[values <= root.stump.splitter_.threshold_]
    for node, node_texts in ((root, texts), (left, texts_left)):  # the vocabulary of the texts of the node
        expected = CountVectorizer(max_features=10).fit(node_texts).get_feature_names_out().tolist()
        transformer = sklearn.clone(node.stump.transformer_).fit(
            texts, None, np.flatnonzero(np.isin(texts, node_texts)) if node is left else None, data_type="text",
            context=None, node_id=None, cache=None)
        assert transformer.vocabulary_ == expected
        assert set(node.stump.transformer_.vocabulary_) <= set(expected)  # after select: the chosen word(s)

    dictionary = json_round_trip(model.to_dict())
    assert dictionary["args"]["base_stumps"][0][1]["args"]["transformer"]["params"]["fit_on"] == "node"
    new_texts, _ = random_texts(50, seed=1)
    for loaded in (RuleTree.from_dict(dictionary), pickle.loads(pickle.dumps(model))):
        assert np.array_equal(loaded.predict(X_txt=texts), model.predict(X_txt=texts))
        assert np.array_equal(loaded.predict(X_txt=new_texts), model.predict(X_txt=new_texts))
        assert loaded.get_rules()["textual_rule"] == model.get_rules()["textual_rule"]


def test_text_transformer_invalid_fit_on():
    from RuleTree.stumps.transformers import TextTransformer

    with pytest.raises(ValueError, match="fit_on must be one of"):
        TextTransformer(fit_on="leaf").fit(TEXTS, TEXT_LABELS, context=None, node_id=None, cache=None)


@pytest.mark.parametrize("fit_on", ["all", "node"])
def test_text_transformer_without_words(fit_on):
    """Texts without words (only stop words): no split, the node becomes a leaf."""
    from RuleTree.stumps.transformers import TextTransformer

    with pytest.raises(NoSplitFoundWarning):
        TextTransformer(stop_words="english", fit_on=fit_on).fit(np.array(["the and of", "a the"]), None,
                                                                 data_type="text", context=None, node_id=None,
                                                                 cache={})


def test_text_transformer_node_without_words():
    """With fit_on='node', a node whose texts have only stop words has no split; the other nodes have."""
    from RuleTree.stumps.transformers import TextTransformer

    texts, cache = np.array(["the and of", "a the", "goal and bread", "of the"]), {}
    transformer = TextTransformer(stop_words="english", fit_on="node")
    with pytest.raises(NoSplitFoundWarning):
        sklearn.clone(transformer).fit(texts, None, np.array([0, 1, 3]), data_type="text", context=None,
                                       node_id=None, cache=cache)
    fitted = sklearn.clone(transformer).fit(texts, None, np.array([2]), data_type="text", context=None,
                                            node_id=None, cache=cache)
    assert fitted.vocabulary_ == ["bread", "goal"]
    assert TextTransformer(stop_words="english").fit(texts, None, np.array([0, 1, 3]), data_type="text",
                                                     context=None, node_id=None, cache={}).vocabulary_ == ["bread", "goal"]

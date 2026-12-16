"""TransformerPipeline: transformers applied one after the other, e.g. texts -> word frequencies -> oblique directions."""

import copy

import sklearn

from RuleTree.base.RuleTreeBaseTransformer import RuleTreeBaseTransformer
from RuleTree.utils.define import DATA_TYPE_TABULAR


class TransformerPipeline(RuleTreeBaseTransformer):
    """
    Transformers applied one after the other: each step transforms the feature matrix of the previous
    one, and the splitter splits the matrix of the last. Combined with a splitter, it makes a stump,
    e.g. oblique splits on the frequencies of the words of texts::

        Stump(TransformerPipeline([TextTransformer(weighting="frequency"), HouseholderTransformer()]),
              ClassificationSplitter())

    The data types of the pipeline are the ones of the first step; the next steps receive feature
    matrices, so they must support tabular data.

    The steps before the last are fitted on all the instances, not on the ones of the node: they are
    the same in every node, so they are fitted once and their feature matrix of the whole data set is
    cached in the tree. The last step is fitted on the instances of the node, as the transformer of a
    stump.

    After the splitter has chosen a column, the last step keeps only what it needs (``select``); then,
    going back, each step keeps only the columns used by the next one, when both can (see
    ``RuleTreeBaseTransformer.used_inputs`` and ``keep_outputs``): e.g. an oblique direction on the
    frequencies of two words keeps only those two words, and only them are saved with the tree.

    Parameters
    ----------
    steps : list of RuleTreeBaseTransformer
        The transformers, in order; they are cloned at each fit.

    Attributes
    ----------
    steps_ : list of RuleTreeBaseTransformer
        The fitted steps.
    numerical_ : list of int
        Numerical columns of the feature matrix of the last step.
    categorical_ : list of int
        Categorical columns of the feature matrix of the last step.

    Notes
    -----
    In the rules, the features are named by the steps (``RuleTreeBaseTransformer.describe``): e.g. an
    oblique direction as the combination of the names given by the previous step,
    ``0.707 * freq(goal) - 0.707 * freq(bread) <= 0.1``.

    On texts, ``BivariateTransformer`` tries every pair of words: its cost grows with the square of the
    vocabulary, so use it with a small ``max_features``. ``HouseholderTransformer`` depends on the scale
    of the columns, so the weighting of the words (e.g. the inverse document frequency of TF-IDF)
    changes the directions it proposes. With ``"tfidf"`` the whole vocabulary is kept, since the weights
    of a text are normalized over all its words.

    Examples
    --------
    >>> import numpy as np
    >>> from RuleTree import RuleTreeClassifier
    >>> from RuleTree.stumps.Stump import Stump
    >>> from RuleTree.stumps.splitters import ClassificationSplitter
    >>> from RuleTree.stumps.transformers import HouseholderTransformer, TextTransformer, TransformerPipeline
    >>> texts = np.array(["the team scored a goal", "a goal in the final", "the chef baked bread", "bread and oil"])
    >>> pipeline = TransformerPipeline([TextTransformer(weighting="frequency"), HouseholderTransformer(random_state=0)])
    >>> stump = Stump(pipeline, ClassificationSplitter())
    >>> model = RuleTreeClassifier(max_depth=1, random_state=0, base_stumps=stump)
    >>> model = model.fit(X_txt=texts, y=["sport", "sport", "cooking", "cooking"])
    >>> model.root.stump.get_rule()["textual_rule"]
    '0.83 * freq(bread) + 0.483 * freq(goal) <= 0.164'
    >>> model.root.stump.transformer_.get_state()["steps"][0]  # only the words of the combination
    {'vocabulary': ['bread', 'goal']}
    """

    def __init__(self, steps=None):
        """Initialize the TransformerPipeline; see the class documentation for the parameters."""
        self.steps = steps

    @property
    def supported_data_types(self):
        """The data types of the first step."""
        return tuple(self.steps[0].supported_data_types) if self.steps else ()

    @property
    def refit_after_select(self):
        """Whether select changes the feature matrix: as the last step."""
        steps = getattr(self, "steps_", None) or self.steps
        return bool(steps) and steps[-1].refit_after_select

    def _check_steps(self):
        """
        Raise if there is no step, or if a step after the first does not take feature matrices (tabular data).
        """
        if not self.steps:
            raise ValueError("TransformerPipeline needs at least one step")
        for step in self.steps[1:]:
            if DATA_TYPE_TABULAR not in step.supported_data_types:
                raise ValueError(f"{step.__class__.__name__} cannot be a step after the first of a TransformerPipeline: "
                                 f"it does not take feature matrices (tabular data)")

    def _set_feature_types(self):
        """The types of the columns: the ones of the last step."""
        self.numerical_, self.categorical_ = list(self.steps_[-1].numerical_), list(self.steps_[-1].categorical_)

    def fit(self, X, y, idx=None, data_type=None, sample_weight=None, *, context, node_id, cache):
        """
        Fit the steps before the last on all the instances (once, cached in the tree), and the last on the
        instances of the node.

        Parameters
        ----------
        X : numpy.ndarray
            Data of the type of the first step, all the instances.
        y : numpy.ndarray
            Target, all the instances.
        idx : numpy.ndarray, default=None
            Indices of the instances in the node. If None, all the instances.
        data_type : str, default=None
            Type of X, used as key of the cached values.
        sample_weight : numpy.ndarray, default=None
            Sample weights, all the instances.
        context : RuleTree or None
            Tree being built, None outside a tree.
        node_id : str or None
            Identifier of the node, None outside a tree.
        cache : dict or None
            Cache of the tree (namespace -> dictionary of values), None outside a tree.

        Returns
        -------
        self : TransformerPipeline

        Raises
        ------
        ValueError
            If there is no step, or a step after the first does not take tabular data.
        """
        self._check_steps()
        values = self._get_cache(cache)
        self.steps_ = []
        for step in self.steps[:-1]:
            step = sklearn.clone(step)
            key = ("step", data_type, step.cache_namespace())
            if key not in values:  # the same in every node: fitted once, on all the instances
                step.fit(X, y, None, data_type=data_type, sample_weight=sample_weight, context=context,
                         node_id=node_id, cache=cache)
                values[key] = (step, step.transform(X, context=context, node_id=node_id, cache=cache))
            fitted, X = values[key]
            self.steps_.append(copy.deepcopy(fitted))  # select changes it: not the one in the cache
            # the next steps cache their values apart from the ones of the same step on the data
            data_type = f"{data_type} > {step.cache_namespace()}"

        last = sklearn.clone(self.steps[-1])
        last.fit(X, y, idx, data_type=data_type, sample_weight=sample_weight, context=context, node_id=node_id,
                 cache=cache)
        self.steps_.append(last)
        self._set_feature_types()
        return self

    def transform(self, X, context=None, node_id=None, cache=None):
        """
        Feature matrix of the last step: each step transforms the matrix of the previous one.

        Parameters
        ----------
        X : numpy.ndarray
            Data of the type of the first step.
        context : RuleTree, default=None
            The tree, None outside a tree.
        node_id : str, default=None
            Identifier of the node of the stump, None outside a tree.
        cache : dict, default=None
            Cache of the tree, when called by it; None otherwise.

        Returns
        -------
        X_transformed : numpy.ndarray of shape (n_samples, n_features)
        """
        for step in self.steps_:
            X = step.transform(X, context=context, node_id=node_id, cache=cache)
        return X

    def select(self, feature):
        """
        Keep only what is needed by the chosen column: the last step selects it, then each step keeps only
        the columns used by the next one, when both can.

        Parameters
        ----------
        feature : int
            Column chosen by the splitter.

        Returns
        -------
        feature : int
            The column in the feature matrix of the last step from now on.
        """
        feature = self.steps_[-1].select(feature)
        for i in range(len(self.steps_) - 1, 0, -1):
            used = self.steps_[i].used_inputs()
            if used is None or not self.steps_[i - 1].keep_outputs(list(used)):
                break
            self.steps_[i].renumber_inputs(list(used))
        self._set_feature_types()
        return feature

    def feature_id(self, feature):
        """
        Name of a feature in the rules, given by the steps (see RuleTreeBaseTransformer.describe), e.g.
        ``0.707 * freq(goal) - 0.707 * freq(bread)``; the columns of the data are ``X_<index>``.

        Parameters
        ----------
        feature : int
            Column of the feature matrix.

        Returns
        -------
        feature_id : str
        """
        def name(step, column):
            if step < 0:
                return f"X_{column}"
            return self.steps_[step].describe(column, lambda input_column: name(step - 1, input_column))

        return name(len(self.steps_) - 1, feature)

    def get_state(self):
        """
        Fitted state: the state of each step.

        Returns
        -------
        state : dict
            JSON-friendly dictionary, restored by set_state.
        """
        return {"steps": [step.get_state() for step in self.steps_]}

    def set_state(self, state):
        """
        Restore the fitted state saved by get_state.

        Parameters
        ----------
        state : dict
            Dictionary created by get_state.

        Returns
        -------
        self : TransformerPipeline
        """
        self.steps_ = [sklearn.clone(step).set_state(step_state)
                       for step, step_state in zip(self.steps, state["steps"])]
        self._set_feature_types()
        return self

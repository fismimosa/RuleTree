"""ProximityTransformer: which of two shapelets is closer to each time series."""

import itertools

import numpy as np

from RuleTree.exceptions import NoSplitFoundWarning
from RuleTree.stumps.transformers.ShapeletTransformer import ShapeletTransformer


def closer_to_second(distances: np.ndarray, pairs: list) -> np.ndarray:
    """
    For each pair ``(i, j)`` of columns of ``distances``, 1 where ``distances[:, i] > distances[:, j]``
    (the instance is closer to the second one), 0 otherwise.

    A split ``column <= t`` with ``0 <= t < 1`` sends left the instances closer to the first one
    (or at the same distance from both).

    Parameters
    ----------
    distances : numpy.ndarray of shape (n_samples, n_references)
        Distance of each instance from each reference (shapelet, pivot, ...).
    pairs : list of tuple
        Pairs of columns.

    Returns
    -------
    comparisons : numpy.ndarray of shape (n_samples, n_pairs)

    Examples
    --------
    >>> import numpy as np
    >>> from RuleTree.stumps.transformers.ProximityTransformer import closer_to_second
    >>> closer_to_second(np.array([[1.0, 2.0], [3.0, 0.5]]), [(0, 1)])
    array([[0.],
           [1.]])
    """
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    return (distances[:, pairs[:, 0]] > distances[:, pairs[:, 1]]).astype(float)


class ProximityComparisons:
    """
    Mixin of the proximity transformers (ProximityTransformer and PartialProximityTransformer): the
    feature matrix has one 0/1 column for each pair of references (shapelets or partial pivots) of the
    fitted ``st_`` (see :func:`closer_to_second`); after the splitter has chosen a pair, only its two
    references are kept.

    The subclass sets the pairs in fit with :meth:`_set_pairs` and defines :meth:`_keep_references`.
    """

    def _set_pairs(self, pairs: list, error: str):
        """Set the pairs of references compared by the columns of the feature matrix."""
        if not pairs:
            raise NoSplitFoundWarning(error)
        self.pairs_ = pairs
        self.numerical_, self.categorical_ = list(range(len(pairs))), []

    def _keep_references(self, indices: list):
        """Keep only some references in ``st_``."""
        raise NotImplementedError

    def transform(self, X, context=None, node_id=None, cache=None):
        """
        Proximity comparisons of each instance for each pair of references (for the chosen pair, after
        select).

        Parameters
        ----------
        X : numpy.ndarray
            Data of the type of the transformer.
        context : RuleTree, default=None
            The tree, None outside a tree.
        node_id : str, default=None
            Identifier of the node of the stump, None outside a tree.
        cache : dict, default=None
            Cache of the tree, when called by it; None otherwise.

        Returns
        -------
        X_transformed : numpy.ndarray of shape (n_samples, n_pairs)
            1 if the instance is closer to the second reference of the pair, 0 otherwise.
        """
        return closer_to_second(self.st_.transform(X), self.pairs_)

    def select(self, feature):
        """
        Keep only the two references of the chosen pair.

        Parameters
        ----------
        feature : int
            Column chosen by the splitter.

        Returns
        -------
        feature : int
            Always 0: the comparison of the only pair kept.
        """
        self._keep_references(list(self.pairs_[feature]))
        self.pairs_ = [(0, 1)]
        self.numerical_, self.categorical_ = [0], []
        return 0

    def get_state(self):
        """
        Fitted state: the references and the pairs.

        Returns
        -------
        state : dict
            JSON-friendly dictionary, restored by set_state.
        """
        return super().get_state() | {"pairs": [[int(i), int(j)] for i, j in self.pairs_]}

    def set_state(self, state):
        """
        Restore the fitted state saved by get_state.

        Parameters
        ----------
        state : dict
            Dictionary created by get_state.

        Returns
        -------
        self : ProximityComparisons
        """
        super().set_state(state)
        self.pairs_ = [tuple(pair) for pair in state["pairs"]]
        self.numerical_, self.categorical_ = list(range(len(self.pairs_))), []
        return self


class ProximityTransformer(ProximityComparisons, ShapeletTransformer):
    """
    Transformer of time series into proximity comparisons: for each pair of shapelets, whether the
    time series is closer to the second one than to the first.

    The shapelets are selected as in
    :class:`~RuleTree.stumps.transformers.ShapeletTransformer.ShapeletTransformer`; the feature matrix
    has one 0/1 column for each pair of them (see :func:`closer_to_second`), so that a split sends
    left the time series closer to the first shapelet of a pair. After the splitter has chosen a
    pair, only its two shapelets are kept (``select``).

    Parameters
    ----------
    n_shapelets : int, default=8
        Number of shapelets selected at each node (at least 2).
    n_shapelets_for_selection : int, numpy.inf or 'stratified', default=500
        Number of candidate subsequences extracted from the time series, among which the shapelets
        are selected: an int is divided equally among the classes (classification). numpy.inf extracts
        all the subsequences of the sampled time series; 'stratified' extracts sqrt(n_samples)
        candidates, from each class in proportion to its size.
    n_ts_for_selection_per_class : int or numpy.inf, default=100
        Number of time series of each class (of all the time series, in regression) from which the
        candidates are extracted, drawn at random; numpy.inf uses all of them.
    sliding_window : int, default=50
        Length of the shapelets; a window longer than the time series is reduced to their length.
    selection : {'random', 'mi_clf', 'mi_reg', 'cluster'}, default='mi_clf'
        How the shapelets are selected among the candidates: at random, by mutual information with the
        target ('mi_clf' for classification, 'mi_reg' for regression, matching ml_task; single target
        only), or as the medoids of a k-medoids clustering (requires scikit-learn-extra).
    distance : {'euclidean', 'sqeuclidean', 'cosine', 'cityblock'} or callable, default='euclidean'
        Distance between a shapelet and a subsequence.
    mi_n_neighbors : int, default=100
        Number of neighbors used to estimate the mutual information.
    random_state : int or None, default=42
        Seed of the random choices of the candidates and of the shapelets; None is not reproducible.
        Note that fit seeds the global random generators of numpy and of the random module.
    n_jobs : int, default=1
        Number of threads used to compute the distances (-1: all the CPUs).
    ml_task : {MODEL_TYPE_CLF, MODEL_TYPE_REG}, default=MODEL_TYPE_CLF
        Task of the stump: for classification, the candidates are drawn from the time series of each
        class; for regression (also with several targets), from all the time series.

    Attributes
    ----------
    numerical_ : list of int
        Numerical columns of the feature matrix.
    categorical_ : list of int
        Categorical columns of the feature matrix (none).
    st_ : Shapelets
        The fitted shapelet transform (only the two shapelets of the chosen pair after ``select``).
    pairs_ : list of tuple
        Pairs of shapelets of the columns of the feature matrix.

    See Also
    --------
    ProximityTreeStumpClassifier, ProximityTreeStumpRegressor : the stumps that use it.
    PartialProximityTransformer : the same comparisons with partial pivots, for tabular data.

    Examples
    --------
    >>> import numpy as np
    >>> from RuleTree.stumps.transformers import ProximityTransformer
    >>> rng = np.random.default_rng(0)
    >>> X_ts, y = rng.normal(size=(20, 1, 30)), rng.integers(0, 2, size=20)
    >>> transformer = ProximityTransformer(n_shapelets=4, sliding_window=5, selection="random")
    >>> transformer = transformer.fit(X_ts, y, context=None, node_id=None, cache=None)
    >>> transformer.transform(X_ts).shape  # one column for each of the 6 pairs of shapelets
    (20, 6)
    """

    def fit(self, X, y, idx=None, data_type=None, sample_weight=None, *, context, node_id, cache):
        """
        Select the shapelets among the subsequences of the time series in the node.

        Parameters
        ----------
        X : numpy.ndarray
            Time series, all the instances.
        y : numpy.ndarray
            Target, all the instances.
        idx : numpy.ndarray, default=None
            Indices of the instances in the node. If None, all the instances.
        data_type : str, default=None
            Type of X, used as key of the cached values.
        sample_weight : numpy.ndarray, default=None
            Not supported: ignored, with a warning (the selection of the shapelets does not use weights).
        context : RuleTree or None
            Tree being built, None outside a tree.
        node_id : str or None
            Identifier of the node, e.g. ``"Rl"`` (``context.get_node_by_id(node_id)``), None outside a tree.
        cache : dict or None
            Cache of the tree (namespace -> dictionary of values), None outside a tree: the component
            decides whether and how to use it (the ones of the library use ``self._get_cache(cache)``).

        Returns
        -------
        self : ProximityTransformer

        Raises
        ------
        NoSplitFoundWarning
            If fewer than two shapelets are selected.
        """
        super().fit(X, y, idx, data_type=data_type, sample_weight=sample_weight, context=context,
                    node_id=node_id, cache=cache)

        self._set_pairs(list(itertools.combinations(range(len(self.st_.shapelets)), 2)),
                        f"{self.__class__.__name__} needs at least two shapelets")

        return self

    def _keep_references(self, indices):
        """Keep only some shapelets."""
        self.st_.shapelets = self.st_.shapelets[indices]

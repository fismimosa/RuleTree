"""XGBoostSplitter: the best split according to the XGBoost gain."""

import numpy as np

from RuleTree.base.RuleTreeBaseSplitter import RuleTreeBaseSplitter
from RuleTree.exceptions import NoSplitFoundWarning
from RuleTree.utils.data_utils import check_one_target
from RuleTree.utils.define import MODEL_TYPE_REG
from RuleTree.utils.tree_utils import xgboost_cover_regression, xgboost_similarity_score_regression


class XGBoostSplitter(RuleTreeBaseSplitter):
    """
    Splitter for regression that maximizes the XGBoost gain: the similarity scores of the two
    children minus the one of the node, where the target are the residuals of the previous trees.

    Parameters
    ----------
    lam : float
        L2 regularization of the leaf values, required (>= 0): the similarity score of a node is
        ``sum(residuals) ** 2 / (n + lam)``.
    approximation : {None, 'quantile'}, default=None
        With 'quantile', only ``n_quantiles`` thresholds (quantiles) are tested on each numerical
        feature; with sample weights, the quantiles are weighted (see :func:`~RuleTree.stumps.splitters.weighted_quantile`). If
        None, every value halfway between consecutive distinct values is tested.
    n_quantiles : int, default=32
        Number of thresholds tested with approximation='quantile'.
    min_cover : float, default=1
        Minimum cover of each child (number of instances, or sum of their sample weights).
    n_jobs : int, default=1
        Not used.

    Attributes
    ----------
    feature_ : int
        Column of the feature matrix used by the split.
    threshold_ : float
        Threshold of the split.
    is_categorical_ : bool
        Whether the split is categorical.
    gain_ : float
        XGBoost gain of the split.
    impurity_ : list of float or None
        Not computed (None).
    gain : float
        The same as ``gain_``.
    root_similarity, similarity_l, similarity_r : float
        Similarity scores of the node and of the two children.

    Only the attributes of the base splitters (``feature_``, ``threshold_``, ``is_categorical_``, ``gain_``,
    ``impurity_``) are saved by ``get_state``: ``gain`` and the similarity scores, which only describe the
    fit, are not set on a splitter restored by ``set_state``.

    See Also
    --------
    XGBoostStumpRegressor : the stump made of a MatrixTransformer and this splitter.

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from RuleTree.stumps.splitters import XGBoostSplitter
    >>> X, y = load_diabetes(return_X_y=True)
    >>> splitter = XGBoostSplitter(lam=1)
    >>> splitter = splitter.fit(X, y - y.mean(), numerical=list(range(10)), categorical=[],
    ...                         context=None, node_id=None, cache=None)
    >>> splitter.feature_
    8
    """

    task = MODEL_TYPE_REG


    def __init__(self, lam, approximation=None, n_quantiles=32, min_cover=1, n_jobs=1):
        """Initialize the XGBoostSplitter; see the class documentation for the parameters."""
        if approximation is not None and approximation not in ['quantile']:
            raise ValueError('approximation must be None or quantile')

        self.lam = lam
        self.approximation = approximation
        self.n_quantiles = n_quantiles
        self.min_cover = min_cover
        self.n_jobs = n_jobs

    def _get_cover_similarity_fun(self):
        """Cover and similarity functions of regression."""
        return xgboost_cover_regression, xgboost_similarity_score_regression

    def get_threshold_values(self, X, feature_idx, categorical, sample_weight=None):
        """
        Values tested for a feature: its values (categorical), the midpoints between its consecutive values
        (numerical) or, with approximation='quantile', n_quantiles quantiles.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Feature matrix.
        feature_idx : int
            Column of the feature.
        categorical : list of int
            Indices of the categorical columns.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Weights of the instances, for the quantiles (see :func:`~RuleTree.stumps.splitters.weighted_quantile`); if None, every
            instance has weight 1.

        Returns
        -------
        thresholds : numpy.ndarray
        """
        unique_val = np.unique(X[:, feature_idx])
        if feature_idx in categorical:
            return unique_val
        else:
            if self.approximation is None or len(unique_val) <= self.n_quantiles:
                values = np.sort(unique_val)
                return (values[:-1] + values[1:]) / 2
            else:
                return weighted_quantile(X[:, feature_idx], np.linspace(0, 1, self.n_quantiles), sample_weight)

    def fit(self, X, y, numerical, categorical, sample_weight=None, check_input=True, *, context,
            node_id, cache, X_original=None):
        """
        Find the split with the highest XGBoost gain among all the features and thresholds.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Feature matrix of the instances in the node.
        y : numpy.ndarray of shape (n_samples,)
            Target of the instances in the node.
        numerical : list of int
            Indices of the numerical columns of X.
        categorical : list of int
            Indices of the categorical columns of X.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights of the instances in the node: the hessians of the squared loss, so the cover of a
            node is the sum of its weights and its similarity is ``sum(w * residuals) ** 2 / (cover + lam)``.
            If None, every instance has weight 1.
        check_input : bool, default=True
            Not used.
        context : RuleTree or None
            Tree being built, None outside a tree.
        node_id : str or None
            Identifier of the node, e.g. ``"Rl"`` (``context.get_node_by_id(node_id)``), None outside a tree.
        cache : dict or None
            Cache of the tree (namespace -> dictionary of values), None outside a tree: the component
            decides whether and how to use it (the ones of the library use ``self._get_cache(cache)``).
        X_original : numpy.ndarray, default=None
            Data of the instances in the node before the transformer (of the data type of the stump),
            passed by the stump to every splitter; None outside a stump. Most splitters do not use it
            (FairSplitter reads the sensitive attribute from it).

        Returns
        -------
        self : XGBoostSplitter
            The fitted splitter.

        Raises
        ------
        NoSplitFoundWarning
            If no split is found.
        ValueError
            If y has several targets.
        """
        check_one_target(y, self.__class__.__name__)
        cover_fn, sim_fn = self._get_cover_similarity_fun()
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        root_similarity = sim_fn(y, cover_fn(y, w), self.lam, w)

        # The result is the one of the exhaustive search: the first candidate, in the order of the features
        # and of their thresholds, with the highest gain. The gains of all the thresholds of a numerical
        # feature are first computed at once (sorting and cumulative sums), then the exact gain of the
        # candidates close to the best one is computed as the exhaustive search does, so that the rounding
        # of the cumulative sums cannot change the result.
        candidates, approximate_gains = [], []  # (feature, threshold), in the order of the exhaustive search
        for feature_idx in range(X.shape[1]):
            thresholds = self.get_threshold_values(X, feature_idx, categorical, sample_weight)
            if feature_idx in numerical and (cover_fn, sim_fn) == (xgboost_cover_regression,
                                                                   xgboost_similarity_score_regression):
                gains = self._approximate_gains(X[:, feature_idx], y, w, thresholds, root_similarity)
            else:
                gains = [self._gain(X, y, w, feature_idx, threshold, numerical, root_similarity)
                         for threshold in thresholds]
            candidates += [(feature_idx, threshold) for threshold in thresholds]
            approximate_gains = np.concatenate([approximate_gains, gains])

        finite = np.isfinite(approximate_gains)
        if not finite.any():
            raise NoSplitFoundWarning('No split found')
        best_approximate = approximate_gains[finite].max()
        scale = 1 + abs(root_similarity) + np.abs(approximate_gains[finite] + root_similarity).max()
        close = finite & (approximate_gains >= best_approximate - 1e-9 * scale)

        best_gain, best_feature_idx, best_threshold = -np.inf, -1, -1
        for k in np.flatnonzero(close):
            feature_idx, threshold = candidates[k]
            gain = self._gain(X, y, w, feature_idx, threshold, numerical, root_similarity)
            if gain > best_gain:
                best_gain, best_feature_idx, best_threshold = gain, feature_idx, threshold
        best_categorical = best_feature_idx in categorical

        self.feature_ = best_feature_idx
        self.threshold_ = best_threshold
        self.is_categorical_ = best_categorical
        self.impurity_ = None
        self.update_statistics(X, y, sample_weight=sample_weight, context=context, node_id=node_id, cache=cache)

        return self

    def _gain(self, X, y, w, feature_idx, threshold, numerical, root_similarity):
        """Gain of a candidate split (w: sample weights), as the exhaustive search computes it."""
        cover_fn, sim_fn = self._get_cover_similarity_fun()
        cond_l = X[:, feature_idx] <= threshold if feature_idx in numerical else X[:, feature_idx] == threshold
        cover_l, cover_r = cover_fn(y[cond_l], w[cond_l]), cover_fn(y[~cond_l], w[~cond_l])
        if cover_l < self.min_cover or cover_r < self.min_cover:
            return -np.inf
        return (sim_fn(y[cond_l], cover_l, self.lam, w[cond_l]) + sim_fn(y[~cond_l], cover_r, self.lam, w[~cond_l])
                - root_similarity)

    def _approximate_gains(self, x, y, w, thresholds, root_similarity) -> np.ndarray:
        """
        Gains of all the thresholds of a numerical feature at once, from the cumulative sums of the weighted
        residuals and of the weights (the covers) sorted by the feature (regression similarity:
        sum ** 2 / (cover + lam)). They can differ from the exact gains by the rounding of the sums.
        """
        x = np.asarray(x, dtype=float)
        order = np.argsort(x, kind="stable")
        n_left = np.searchsorted(x[order], np.asarray(thresholds, dtype=float), side="right")
        sums = np.concatenate([[0.0], np.cumsum(w[order] * y[order])])
        covers = np.concatenate([[0.0], np.cumsum(w[order])])
        sum_left, cover_left = sums[n_left], covers[n_left]
        sum_right, cover_right = sums[-1] - sum_left, covers[-1] - cover_left
        gains = sum_left ** 2 / (cover_left + self.lam) + sum_right ** 2 / (cover_right + self.lam) - root_similarity
        gains[(cover_left < self.min_cover) | (cover_right < self.min_cover)] = -np.inf
        return gains

    def update_statistics(self, X, y, sample_weight=None, *, context, node_id, cache):
        """
        Recompute the similarity scores and the gain of the split (``gain`` and ``gain_``).

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Feature matrix of the instances in the node.
        y : numpy.ndarray of shape (n_samples,)
            Target of the instances in the node.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights of the instances in the node (see fit); if None, every instance has weight 1.
        context : RuleTree or None
            The tree, None outside a tree.
        node_id : str or None
            Identifier of the node, e.g. ``"Rl"`` (``context.get_node_by_id(node_id)``), None outside a tree.
        cache : dict or None
            Cache of the tree (namespace -> dictionary of values), None outside a tree.
        """
        left = self.apply(X, context=context, node_id=node_id, cache=cache) == 1

        cover_fn, sim_fn = self._get_cover_similarity_fun()
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)

        self.root_similarity = sim_fn(y, cover_fn(y, w), self.lam, w)
        self.similarity_l = sim_fn(y[left], cover_fn(y[left], w[left]), self.lam, w[left])
        self.similarity_r = sim_fn(y[~left], cover_fn(y[~left], w[~left]), self.lam, w[~left])
        self.gain = self.similarity_l + self.similarity_r - self.root_similarity
        self.gain_ = self.gain


def weighted_quantile(values, q, sample_weight=None):
    """
    Quantiles of values with weights: the quantiles of the values repeated as many times as their weight,
    with the linear interpolation of numpy.quantile.

    The values are sorted, and each one covers as many positions as its weight; the quantile q is at
    position ``q * (total weight - 1)``, interpolated between the values at the two closest positions.
    With all the weights equal to 1 it is numpy.quantile; non-integer weights extend the same rule.

    Parameters
    ----------
    values : numpy.ndarray of shape (n_samples,)
        Values.
    q : float or numpy.ndarray
        Quantiles, in [0, 1].
    sample_weight : numpy.ndarray of shape (n_samples,), default=None
        Weights of the values; if None, numpy.quantile.

    Returns
    -------
    quantiles : float or numpy.ndarray

    Examples
    --------
    >>> import numpy as np
    >>> values = np.array([1.0, 2.0, 3.0])
    >>> weighted_quantile(values, [0, .5, 1], np.array([1, 1, 2])).tolist()
    [1.0, 2.5, 3.0]
    >>> np.quantile([1.0, 2.0, 3.0, 3.0], [0, .5, 1]).tolist()
    [1.0, 2.5, 3.0]
    """
    if sample_weight is None:
        return np.quantile(values, q)
    values, weights = np.asarray(values, dtype=float), np.asarray(sample_weight, dtype=float)
    order = np.argsort(values, kind="stable")
    values, end = values[order], np.cumsum(weights[order])  # value k covers the positions [end[k-1], end[k])

    def value_at(position):  # value at a position of the repeated values (0, 1, ..., total weight - 1)
        return values[np.minimum(np.searchsorted(end, position, side="right"), len(values) - 1)]

    position = np.asarray(q, dtype=float) * max(end[-1] - 1, 0)
    below = np.floor(position)
    return value_at(below) + (position - below) * (value_at(below + 1) - value_at(below))

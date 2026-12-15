"""RuleTreeXGBoostRegressor: the trees of XGBoostRegressor."""

import warnings

import numpy as np

from RuleTree import RuleTreeRegressor
from RuleTree.tree.RuleTreeRegressor import check_target
from RuleTree.stumps.regression.XGBoostStumpRegressor import XGBoostStumpRegressor
from RuleTree.tree.RuleTreeNode import RuleTreeNode


class EmptyXGBTreeException(Exception):
    """Raised when the gamma pruning of a RuleTreeXGBoostRegressor removes all the splits."""
    pass


class RuleTreeXGBoostRegressor(RuleTreeRegressor):
    """
    RuleTreeRegressor with the splits and the leaf values of XGBoost, used as base estimator of
    XGBoostRegressor (fitted on the residuals).

    The splits maximize the XGBoost gain (see XGBoostStumpRegressor); after fit and partial_fit, the splits
    with a gain lower than ``gamma`` are pruned and each leaf predicts ``sum(w * y) / (sum(w) + lam)``, where w are the
    sample weights (1 without them).

    Parameters
    ----------
    gamma : float, default=0
        Minimum gain of a split.
    lam : float, default=1
        L2 regularization of the leaf values; also of the similarity scores when the tree builds its
        stump (base_stumps=None). A stump passed in base_stumps keeps its own lam for the gains: give it
        the same value.
    max_depth : int, default=6
        Maximum depth of the tree.
    min_cover : float, default=1
        Minimum cover of each child (number of instances, or sum of their sample weights); used only when the tree builds its stump.
    n_jobs : int, default=1
        Passed to the stump built by the tree.
    base_stumps : XGBoostStumpRegressor or list, default=None
        XGBoost stumps (a stump, or a list as in RuleTree). If None,
        XGBoostStumpRegressor(lam=lam, min_cover=min_cover, n_jobs=n_jobs); if it contains other stumps,
        it is replaced by that stump, with a warning.
    max_leaf_nodes, min_samples_split, prune_useless_leaves, stump_selection, random_state, exceptions
        As in RuleTreeRegressor. leaf_prediction and target_weights are not used: the leaves predict
        ``sum(w * y) / (sum(w) + lam)``.

    Attributes
    ----------
    root : RuleTreeNode
        Root of the fitted tree; the ``prediction`` of each leaf is its XGBoost value.

    See Also
    --------
    RuleTree.ensemble.XGBoostRegressor.XGBoostRegressor : the boosting of these trees.

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from RuleTree.stumps.regression import XGBoostStumpRegressor
    >>> from RuleTree.tree.RuleTreeXGBoostRegressor import RuleTreeXGBoostRegressor
    >>> X, y = load_diabetes(return_X_y=True)
    >>> tree = RuleTreeXGBoostRegressor(max_depth=2, lam=1, base_stumps=XGBoostStumpRegressor(lam=1))
    >>> tree = tree.fit(X, y - y.mean())  # residuals of the mean
    >>> tree.get_rules()["textual_rule"]
    'X_8 <= -0.004'
    """
    def __init__(self, gamma=0, lam=1, max_depth=6, min_cover=1, n_jobs=1, base_stumps=None,
                 max_leaf_nodes=float('inf'), min_samples_split=2, prune_useless_leaves=True,
                 stump_selection='random', random_state=None, exceptions='raise'):
        """Initialize the RuleTreeXGBoostRegressor; see the class documentation for the parameters."""
        # explicit parameters (not **kwargs): get_params, clone and to_dict see only the ones in the signature
        if base_stumps is not None and not _only_xgboost_stumps(base_stumps):
            warnings.warn('base_stumps must be XGBoostStumpRegressor: it is replaced by '
                          'XGBoostStumpRegressor(lam=lam, min_cover=min_cover, n_jobs=n_jobs).', UserWarning)
            base_stumps = None
        if base_stumps is None:
            base_stumps = XGBoostStumpRegressor(lam=lam, n_jobs=n_jobs, min_cover=min_cover)
        super().__init__(max_leaf_nodes=max_leaf_nodes, min_samples_split=min_samples_split, max_depth=max_depth,
                         prune_useless_leaves=prune_useless_leaves, base_stumps=base_stumps,
                         stump_selection=stump_selection, random_state=random_state, exceptions=exceptions)
        self.gamma = gamma
        self.lam = lam
        self.min_cover = min_cover
        self.n_jobs = n_jobs


    def fit(self, X: np.array = None, y: np.array = None,
            X_ts=None, X_img=None, X_txt=None, sample_weight=None):
        """
        Fit the tree, prune the splits with a gain lower than gamma and set the leaf values.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features), default=None
            Tabular data.
        y : numpy.ndarray of shape (n_samples,), default=None
            Target (residuals, in XGBoostRegressor).
        X_ts, X_img, X_txt : default=None
            Other data types, see RuleTree.fit.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights, used by the splits (the stumps) and by the statistics of the nodes
            (predictions, probabilities); an integer weight counts as the instance repeated. If None, all 1.

        Returns
        -------
        self : RuleTreeXGBoostRegressor

        Raises
        ------
        EmptyXGBTreeException
            If the pruning removes all the splits.
        """
        y = check_target(y)  # also used below to compute the leaf values
        super().fit(X=X, y=y, X_ts=X_ts, X_img=X_img, X_txt=X_txt, sample_weight=sample_weight)
        return self._prune_and_set_leaf_values(X, y, X_ts, X_img, X_txt, sample_weight)

    def partial_fit(self, X: np.array = None, y: np.array = None,
                    X_ts=None, X_img=None, X_txt=None, sample_weight=None):
        """
        Continue growing the fitted tree (see RuleTree.partial_fit), then, as in fit, prune the splits with a
        gain lower than gamma (also the ones of the previous fits, e.g. after increasing gamma with set_params)
        and set the leaf values on the given data.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features), default=None
            Tabular data.
        y : numpy.ndarray of shape (n_samples,), default=None
            Target (residuals, in XGBoostRegressor).
        X_ts, X_img, X_txt : default=None
            Other data types, see RuleTree.fit.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights, as in fit.

        Returns
        -------
        self : RuleTreeXGBoostRegressor

        Raises
        ------
        EmptyXGBTreeException
            If the pruning removes all the splits.
        """
        if self.root is None:
            return self.fit(X=X, y=y, X_ts=X_ts, X_img=X_img, X_txt=X_txt, sample_weight=sample_weight)

        y = check_target(y)
        super().partial_fit(X=X, y=y, X_ts=X_ts, X_img=X_img, X_txt=X_txt, sample_weight=sample_weight)
        return self._prune_and_set_leaf_values(X, y, X_ts, X_img, X_txt, sample_weight)

    def _prune_and_set_leaf_values(self, X, y, X_ts, X_img, X_txt, sample_weight):
        """
        End of fit and partial_fit: prune the splits with a gain lower than gamma, then set the value of each
        leaf, ``sum(w * y) / (sum(w) + lam)`` on the instances that reach it.
        """
        if self._gamma_pruning(self.root).is_leaf():
            raise EmptyXGBTreeException('The value of gamma lead to an empty XGBoostTree.')

        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        leafs = self.apply(X=X, X_ts=X_ts, X_img=X_img, X_txt=X_txt)
        for leaf in np.unique(leafs):
            cond = leafs == leaf
            self.get_node_by_id(leaf).prediction = np.dot(weights[cond], y[cond]) / (weights[cond].sum() + self.lam)

        return self

    def _update_node_statistics(self, node, data, y, idx):
        """As in RuleTreeRegressor, but the leaves predict the XGBoost output value, as in fit."""
        super()._update_node_statistics(node, data, y, idx)
        if node.is_leaf() and len(idx) > 0:
            weights = self._node_weights(idx)
            node.prediction = np.dot(weights, y[idx]) / (weights.sum() + self.lam)

    def _gamma_pruning(self, node:RuleTreeNode):
        """Make a leaf of every node whose split has a gain lower than gamma."""
        if node.is_leaf():
            return node
        if node.stump.gain < self.gamma:
            node.make_leaf()
            return node

        self._gamma_pruning(node.node_l)
        self._gamma_pruning(node.node_r)

        return node


def _only_xgboost_stumps(base_stumps) -> bool:
    """Whether base_stumps (a stump, or a list of stumps or of tuples (probability, stump[, data_types])) has
    only XGBoostStumpRegressors."""
    entries = base_stumps if isinstance(base_stumps, (list, tuple)) and not (
        len(base_stumps) and isinstance(base_stumps[0], (int, float))) else [base_stumps]
    stumps = [entry[1] if isinstance(entry, (list, tuple)) else entry for entry in entries]
    return len(stumps) > 0 and all(isinstance(stump, XGBoostStumpRegressor) for stump in stumps)

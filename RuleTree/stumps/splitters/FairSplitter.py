"""FairSplitter: the best regression split under a fairness constraint."""

from typing import Union

import numpy as np

from RuleTree.stumps.splitters.FlatMatrixRegressionSplitter import FlatMatrixRegressionSplitter
from RuleTree.stumps.splitters.FlatMatrixSplitter import candidate_sums
from RuleTree.utils.impurity import information_gain


class FairSplitter(FlatMatrixRegressionSplitter):
    """
    Splitter for regression that maximizes the gain penalized by the unfairness of the split with
    respect to a sensitive attribute.

    The candidates are the thresholds of the numerical features, the sensitive attribute excluded, evaluated
    together as in FlatMatrixRegressionSplitter (the categorical features are not used). The gain of a
    candidate is ``(gain / impurity) * (1 - penalty * penalization_weight)``: the decrease of impurity
    relative to the impurity of the node, in [0, 1] and independent of the scale of the target, reduced by
    the penalty, which measures how unfair the children are.

    .. note::
       FairParTree, the method this splitter comes from, squashes the absolute gain with a sigmoid,
       ``sigmoid(gain) * (1 - penalty * penalization_weight)``. Here the gain is divided by the
       impurity of the node instead: the sigmoid of the absolute gain saturates at 1 as soon as the
       target is not close to 0 in scale (every candidate gets the same gain, so the split is chosen
       by the penalty alone and ties go to the first feature) and depends on the units of the target.

    The sensitive attribute is read from the data of the node before the transformer, which the stump
    passes to the splitter (``X_original``): with MatrixTransformer the columns of the feature matrix are the ones of the data, and
    the column of the sensitive attribute is excluded from the candidates. With transformers that combine
    the columns (e.g. pivots or oblique splits), the attribute is still read from the data, but the
    features they build may depend on it: to keep it out of the splits, use MatrixTransformer.

    Parameters
    ----------
    penalty : {'balance', 'mfc', 'privacy'}, default='balance'
        Fairness criterion, which penalizes the gain of the splits:

        - 'balance': the children should have the same distribution of the sensitive attribute
          (statistical parity); the penalty is 1 - balance_metric of the children;
        - 'mfc': maximum fairness cost with respect to ``ideal_distribution``;
        - 'privacy': the children must satisfy k-anonymity, l-diversity and t-closeness on the
          sensitive attribute (with ``strict=True``, the splits that violate them are discarded).
    sensible_attribute : int, default=-1
        Column of the data with the sensitive attribute (negative indices count from the end, so -1 is
        the last column). It is never used by the splits.
    penalization_weight : float, default=0.3
        Weight of the penalty: 0 ignores the fairness criterion, 1 can bring the gain of the most unfair
        splits to 0.
    ideal_distribution : dict, default=None
        Value of the sensitive attribute -> ideal fraction. Required by penalty='mfc', where it must
        contain every value of the attribute; ignored by the other penalties, so None is allowed only
        with them.
    k_anonymity : int or float, default=2
        Minimum number of instances of each value of the sensitive attribute in each child (a fraction
        of the instances of the child if float, also 2.0); penalty='privacy' only.
    l_diversity : int or float, default=2
        Minimum number of distinct values of the sensitive attribute in each child; penalty='privacy'
        only.
    t_closeness : float, default=0.2
        Maximum distance, in [0, 1], between the distribution of the sensitive attribute in a child and
        in the node (total variation distance if the attribute is categorical, normalized Earth Mover's
        Distance between histograms otherwise); penalty='privacy' only.
    strict : bool, default=True
        Whether the privacy constraints discard the splits that violate them, instead of only
        penalizing them (penalty='privacy' only).
    use_t : bool, default=True
        Whether t-closeness is part of the privacy constraints (penalty='privacy' only).
    criterion : {'squared_error', 'poisson'}, default='squared_error'
        Impurity measure (see FlatMatrixRegressionSplitter).

    Attributes
    ----------
    feature_ : int
        Column of the feature matrix used by the split.
    threshold_ : float
        Threshold of the split.
    is_categorical_ : bool
        Whether the split is categorical (always False).
    gain_ : float
        Penalized relative gain of the split.
    impurity_ : list of float
        Impurity of the node, of the left child and of the right child.

    Notes
    -----
    The penalties of all the candidates are computed together from the (weighted) number of instances of
    each value of the sensitive attribute in each child (see :func:`candidate_sums`): with sample weights,
    every count is a sum of weights, as if an instance of weight 2 appeared twice.

    See Also
    --------
    FairTreeStumpRegressor : the stump made of a MatrixTransformer and this splitter.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.datasets import load_diabetes
    >>> from RuleTree import RuleTreeRegressor
    >>> from RuleTree.stumps.Stump import Stump
    >>> from RuleTree.stumps.splitters import FairSplitter
    >>> from RuleTree.stumps.transformers import MatrixTransformer
    >>> X, y = load_diabetes(return_X_y=True)
    >>> X = np.column_stack([X, X[:, 1] > 0])  # last column: the sensitive attribute
    >>> splitter = FairSplitter(penalty="balance", sensible_attribute=-1)
    >>> model = RuleTreeRegressor(max_depth=2, base_stumps=Stump(MatrixTransformer(), splitter)).fit(X, y)
    """

    _penalties = ("balance", "mfc", "privacy")

    def __init__(self,
                 penalty: str = "balance",
                 sensible_attribute: int = -1,
                 penalization_weight: float = 0.3,
                 ideal_distribution: dict = None,
                 k_anonymity: Union[int, float] = 2,
                 l_diversity: Union[int, float] = 2,
                 t_closeness: float = .2,
                 strict: bool = True,
                 use_t: bool = True,
                 criterion='squared_error'):
        """Initialize the FairSplitter; see the class documentation for the parameters."""
        super().__init__(criterion=criterion)
        self.penalty = penalty
        self.sensible_attribute = sensible_attribute
        self.penalization_weight = penalization_weight
        self.ideal_distribution = ideal_distribution
        self.k_anonymity = k_anonymity
        self.l_diversity = l_diversity
        self.t_closeness = t_closeness
        self.strict = strict
        self.use_t = use_t

    def fit(self, X, y, numerical, categorical, sample_weight=None, check_input=True, *, context,
            node_id, cache, X_original=None):
        """
        Find the split with the highest penalized gain among the thresholds of the numerical features (the
        sensitive attribute excluded); see FlatMatrixSplitter.fit for the other parameters.

        Parameters
        ----------
        X_original : numpy.ndarray of shape (n_samples, n_columns), default=None
            Data of the instances in the node before the transformer, passed by the stump, from which the
            sensitive attribute is read. If None, X is the data (the splitter used on its own).

        Returns
        -------
        self : FairSplitter
            The fitted splitter.

        Raises
        ------
        NoSplitFoundWarning
            If no split is found, e.g. all of them violate the privacy constraints.
        ValueError
            If y has several targets, penalty is not valid, ideal_distribution does not cover the values
            of the sensitive attribute with penalty='mfc', or the data is not a matrix.
        """
        if self.penalty not in self._penalties:
            raise ValueError(f"penalty must be one of {self._penalties}, got {self.penalty!r}")

        source = X if X_original is None else np.asarray(X_original)
        if source.ndim != 2:
            raise ValueError(f"FairSplitter reads the sensitive attribute from a column of tabular data, got data "
                             f"of shape {source.shape}")
        column = self.sensible_attribute % source.shape[1]  # also a negative index, e.g. -1
        self._protected = source[:, column]

        if self.penalty == "mfc":
            if self.ideal_distribution is None:
                raise ValueError("penalty='mfc' requires ideal_distribution")
            missing = [value for value in np.unique(self._protected) if value not in self.ideal_distribution]
            if missing:
                raise ValueError(f"ideal_distribution has no fraction for the values {missing} of the sensitive "
                                 f"attribute")

        if X_original is None:
            excluded = {column}
        else:  # the columns of X that are the sensitive attribute (all of them with MatrixTransformer)
            excluded = {feature for feature in numerical if _same_values(X[:, feature], self._protected)}
        # t-closeness compares categories, or the histograms of a numerical attribute
        self._protected_categorical = (X_original is None and column in set(categorical)) or not _is_numeric(
            self._protected)
        try:
            return super().fit(X, y, [feature for feature in numerical if feature not in excluded], [],
                               sample_weight, check_input, context=context, node_id=node_id, cache=cache,
                               X_original=X_original)
        finally:
            del self._protected, self._protected_categorical

    def _gains(self, impurity, impurity_left, impurity_right, weight_left, weight_right, X, y, features, thresholds,
               is_categorical, sample_weight=None):
        """Information gain relative to the impurity of the node, penalized by the unfairness of each candidate."""
        gains = information_gain(impurity, impurity_left, impurity_right, weight_left, weight_right) / impurity
        if self.penalization_weight == 0:
            return gains

        weights = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        groups, counts = self._child_counts(X, features, thresholds, is_categorical, weights,
                                            np.unique(self._protected, return_inverse=True))
        if self.penalty == "balance":
            penalties = _balance_penalty(counts)
        elif self.penalty == "mfc":
            ideal = np.array([self.ideal_distribution[group] for group in groups], dtype=float)
            penalties = _mfc_penalty(counts, ideal)
        else:
            if self._protected_categorical:
                bins, positions = counts, None
            else:
                positions, bins = self._child_counts(X, features, thresholds, is_categorical, weights,
                                                     _histogram_bins(self._protected))
            penalties = self._privacy_penalty(counts, bins, positions)
        return gains * (1 - penalties * self.penalization_weight)  # nan: a split discarded

    @staticmethod
    def _child_counts(X, features, thresholds, is_categorical, weights, encoding):
        """
        Weighted number of instances of each group in the two children of each candidate.

        ``encoding`` is ``(groups, group of each instance)``; the result is ``(groups, counts)``, where counts
        has shape (n_candidates, 2, n_groups): left child, then right child.
        """
        groups, group_of = encoding
        one_hot = np.zeros((len(weights), len(groups)))
        one_hot[np.arange(len(weights)), np.ravel(group_of)] = weights
        left = candidate_sums(X, features, thresholds, is_categorical, one_hot)
        return groups, np.stack([left, one_hot.sum(axis=0) - left], axis=1)

    def _privacy_penalty(self, counts, bins, positions=None):
        """
        Privacy penalty of each candidate: the largest violation of k-anonymity, l-diversity and t-closeness
        (0 if all are satisfied), nan if strict and a constraint is violated. ``counts`` are the counts of the
        values of the sensitive attribute, ``bins`` the ones of the groups compared by t-closeness: the
        categories, or the histogram bins at ``positions`` (see :func:`_histogram_bins`).
        """
        present = counts > 0
        k = np.where(present, counts, np.inf).min(axis=2)  # the rarest value of each child
        if isinstance(self.k_anonymity, float):
            k = k / counts.sum(axis=2)
        k, l = k.min(axis=1), present.sum(axis=2).min(axis=1)
        t = _distribution_distance(bins, positions) if self.use_t else np.zeros(len(k))

        violated = (k < self.k_anonymity) | (l < self.l_diversity) | (t > self.t_closeness)
        penalty = np.max([np.where(k >= self.k_anonymity, 0, (self.k_anonymity - k) / self.k_anonymity),
                          np.where(l >= self.l_diversity, 0, (self.l_diversity - l) / self.l_diversity),
                          np.where(t <= self.t_closeness, 0, t)], axis=0)
        return np.where(self.strict & violated, np.nan, penalty)


def _proportions(counts):
    """Proportion of each group in each child, and in the node (the two children together)."""
    node = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return counts / counts.sum(axis=2, keepdims=True), node / node.sum(axis=2, keepdims=True)


def _balance_penalty(counts):
    """1 - balance of each candidate (see RuleTree.utils.fairness_metrics.balance_metric)."""
    child, node = _proportions(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(child > 0, np.minimum(node / child, child / node), 0)
    return 1 - ratio.min(axis=(1, 2))


def _mfc_penalty(counts, ideal):
    """Maximum fairness cost of each candidate (see RuleTree.utils.fairness_metrics.max_fairness_cost)."""
    child, _ = _proportions(counts)
    return (np.abs(child - ideal).sum(axis=2) / counts.shape[2]).max(axis=1)


def _distribution_distance(counts, positions=None):
    """
    t of each candidate: the largest distance, over the two children, between the distribution of the groups
    in the child and in the node. With ``positions`` (ordered groups, e.g. histogram bins at those positions in
    [0, 1]), the Earth Mover's Distance: the differences of the cumulative distributions times the gaps between
    consecutive groups. Otherwise the total variation distance.
    """
    child, node = _proportions(counts)
    if positions is None:
        distance = np.abs(child - node).sum(axis=2) / 2
    else:
        distance = (np.abs(np.cumsum(child - node, axis=2))[:, :, :-1] * np.diff(positions)).sum(axis=2)
    return distance.max(axis=1)


def _histogram_bins(values):
    """
    ``(positions, bin of each value)`` for t-closeness of a numerical attribute: max(3, sqrt(n)) uniform bins
    between the minimum and the maximum, as numpy.histogram. Only the bins with values are kept, with their
    positions in [0, 1] (bin index / (n_bins - 1)), so that a few distinct values need a few groups.
    """
    values = values.astype(float)
    low, high = np.nanmin(values), np.nanmax(values)
    if low == high:
        return np.zeros(1), np.zeros(len(values), dtype=int)
    n_bins = max(3, int(len(values) ** .5))
    edges = np.linspace(low, high, n_bins + 1)
    bins = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, n_bins - 1)
    occupied, bin_of = np.unique(bins, return_inverse=True)
    return occupied / (n_bins - 1), bin_of


def _is_numeric(values) -> bool:
    """Whether all the values can be converted to float."""
    try:
        np.asarray(values).astype(float)
    except (TypeError, ValueError):
        return False
    return True


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two columns have the same values (missing values included)."""
    try:
        return np.array_equal(a.astype(float), b.astype(float), equal_nan=True)
    except (TypeError, ValueError):
        return np.array_equal(a, b)

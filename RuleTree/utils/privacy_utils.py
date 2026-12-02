"""k-anonymity, l-diversity and t-closeness of a partition of the data, used by the fairness metrics."""

import numpy as np


def _distribution_distance(values: np.ndarray, subset: np.ndarray, is_categorical: bool) -> float:
    """
    Distance in [0, 1] between the distribution of ``values[subset]`` and the one of ``values``: the total
    variation distance for a categorical attribute, the Earth Mover's Distance between the histograms
    (uniform bins, ordered and normalized by the number of bins - 1) for a numerical one.
    """
    if is_categorical:
        unique, inverse = np.unique(values.astype(str), return_inverse=True)
        p = np.bincount(inverse, minlength=len(unique)) / len(values)
        q = np.bincount(inverse[subset], minlength=len(unique)) / np.count_nonzero(subset)
        return float(np.abs(p - q).sum() / 2)

    values = values.astype(float)
    low, high = np.nanmin(values), np.nanmax(values)
    if low == high:
        return 0.0
    n_bins = max(3, int(len(values) ** .5))
    edges = np.linspace(low, high, n_bins + 1)
    p = np.histogram(values, edges)[0] / len(values)
    q = np.histogram(values[subset], edges)[0] / np.count_nonzero(subset)
    # EMD between two histograms on ordered, equally spaced bins: sum of the differences of the CDFs
    return float(np.abs(np.cumsum(p - q)).sum() / (n_bins - 1))


def compute_k_anonimity(X, X_bool, sensible_attribute):
    """
    Compute the k-anonymity of the left and right partitions of the data.

    Here k is the minimum number of instances with the same value of the sensitive attribute in a
    partition: each value present in the partition is shared by at least k instances.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    X_bool : np.ndarray
        Boolean array indicating the split (True for left partition, False for right)
    sensible_attribute : int
        Index of the sensitive attribute column

    Returns
    -------
    tuple
        (k_left, k_right) representing the k-anonymity values for both partitions
    """
    X_bool = X_bool.copy().reshape(-1)
    k_left = min(np.unique(X[X_bool, sensible_attribute], return_counts=True)[1])
    k_right = min(np.unique(X[~X_bool, sensible_attribute], return_counts=True)[1])

    return k_left, k_right


def compute_l_diversity(X, X_bool, sensible_attribute):
    """
    Compute the l-diversity of the left and right partitions of the data.

    Here l is the number of distinct values of the sensitive attribute in a partition (distinct
    l-diversity): the higher, the harder it is to infer the sensitive attribute of an individual.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    X_bool : np.ndarray
        Boolean array indicating the split (True for left partition, False for right)
    sensible_attribute : int
        Index of the sensitive attribute column

    Returns
    -------
    tuple
        (l_left, l_right) representing the l-diversity values for both partitions
    """
    X_bool = X_bool.copy().reshape(-1)
    l_left = len(np.unique(X[X_bool, sensible_attribute]))
    l_right = len(np.unique(X[~X_bool, sensible_attribute]))

    return l_left, l_right


def compute_t_closeness(X, X_bool, sensible_attribute, categorical):
    """
    Compute the t-closeness of the left and right partitions of the data.

    Here t is the distance, in [0, 1], between the distribution of the sensitive attribute in a
    partition and in the whole of X: the total variation distance if the attribute is categorical,
    otherwise the Earth Mover's Distance between histograms with ``max(3, sqrt(n_samples))`` uniform
    bins, normalized by the number of bins - 1.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    X_bool : np.ndarray
        Boolean array indicating the split (True for left partition, False for right)
    sensible_attribute : int
        Index of the sensitive attribute column
    categorical : list or set
        Indices of the categorical columns of X; a sensitive attribute that is not numerical is
        always treated as categorical.

    Returns
    -------
    tuple
        (t_left, t_right) representing the t-closeness values for both partitions
    """
    X_bool = np.asarray(X_bool, dtype=bool).reshape(-1)
    values = np.asarray(X)[:, sensible_attribute]
    is_categorical = (sensible_attribute % X.shape[1] in {c % X.shape[1] for c in categorical}
                      or not _is_numeric(values))

    return (_distribution_distance(values, X_bool, is_categorical),
            _distribution_distance(values, ~X_bool, is_categorical))


def _is_numeric(values: np.ndarray) -> bool:
    """Whether all the values can be converted to float."""
    try:
        values.astype(float)
    except (TypeError, ValueError):
        return False
    return True

"""The similarity and cover functions of XGBoost (regression)."""

import numpy as np



def xgboost_similarity_score_regression(residuals: np.ndarray, cover: float, _lambda: float = 0,
                                        sample_weight=None) -> float:
    """
    XGBoost similarity score of a node, for regression.

    Parameters
    ----------
    residuals : numpy.ndarray
        Residuals of the instances in the node.
    cover : float
        Cover of the node (see xgboost_cover_regression).
    _lambda : float, default=0
        L2 regularization (0: none; the XGBoost trees and splitters always pass their own lam).
    sample_weight : numpy.ndarray, default=None
        Weights of the instances; if None, every instance has weight 1.

    Returns
    -------
    similarity : float
        ``sum(sample_weight * residuals) ** 2 / (cover + lambda)``.
    """
    weighted_sum = np.sum(residuals) if sample_weight is None else np.dot(sample_weight, residuals)
    return np.square(weighted_sum) / (_lambda + cover)

def xgboost_cover_regression(residuals: np.ndarray, sample_weight=None) -> float:
    """
    XGBoost cover of a node, for regression: the number of instances, or the sum of their weights (the
    hessian of the squared loss).

    Parameters
    ----------
    residuals : numpy.ndarray
        Residuals of the instances in the node.
    sample_weight : numpy.ndarray, default=None
        Weights of the instances; if None, every instance has weight 1.

    Returns
    -------
    cover : float
    """
    return len(residuals) if sample_weight is None else float(np.sum(sample_weight))

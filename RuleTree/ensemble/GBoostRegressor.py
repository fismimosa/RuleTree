"""GBoostRegressor: gradient boosting of RuleTrees for regression."""


import numpy as np
from sklearn.base import RegressorMixin

from RuleTree import RuleTreeRegressor
from RuleTree.tree.RuleTreeRegressor import check_target
from RuleTree.base.RuleTreeBase import RuleTreeBase
from RuleTree.ensemble._boosting import (EarlyStopping, check_loss, seeded_copy, validation_split,
                                         weighted_abs_error)
from RuleTree.tree.RuleTreeXGBoostRegressor import EmptyXGBTreeException


class GBoostRegressor(RegressorMixin, RuleTreeBase):
    """
    Gradient boosting for regression with RuleTrees as base estimators (squared loss).

    Each estimator is fitted on the residuals of the previous ones; the boosting stops early when
    the error on a validation set does not improve for ``patience`` iterations.

    Parameters
    ----------
    base_estimator : RuleTreeRegressor, default=None
        Estimator fitted at each iteration. If None, RuleTreeRegressor(max_depth=3), built at fit time.
    n_estimators : int, default=100
        Maximum number of estimators.
    learning_rate : float, default=0.1
        Shrinkage of the contribution of each estimator.
    loss : 'squared_loss' or callable, default='squared_loss'
        Checked at fit time (any other string raises ValueError) but not used: the loss is always the
        squared loss.
    patience : int, default=5
        Number of iterations without improvement before stopping.
    val_size : float, default=0.15
        Fraction of the training set used for validation.
    random_state : int or None, default=42
        Seed of the split between training and validation, and of the trees whose base estimator has no
        random_state (each tree gets a different seed drawn from it). If None, they change at every fit.

    Attributes
    ----------
    base_prediction_ : float
        Initial prediction (weighted mean of the target).
    estimators_ : list of RuleTreeRegressor
        Fitted estimators.

    See Also
    --------
    XGBoostRegressor : the boosting of the XGBoost trees.
    EBMRegressor : a boosting of trees on single features and pairs of features.

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from RuleTree import RuleTreeRegressor
    >>> from RuleTree.ensemble.GBoostRegressor import GBoostRegressor
    >>> X, y = load_diabetes(return_X_y=True)
    >>> model = GBoostRegressor(base_estimator=RuleTreeRegressor(max_depth=2, random_state=0),
    ...                         n_estimators=20, random_state=0).fit(X, y)
    >>> len(model.estimators_), round(model.score(X, y), 3)
    (20, 0.531)
    """
    def __init__(self, base_estimator=None,
                 n_estimators=100, learning_rate=.1, loss='squared_loss', patience=5, val_size=.15,
                 random_state=42):
        """Initialize the GBoostRegressor; see the class documentation for the parameters."""
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss
        self.patience = patience
        self.random_state = random_state
        self.val_size = val_size

    def _get_base_prediction(self, y, sample_weight=None):
        """Initial prediction of the boosting: the (weighted) mean of the target."""
        return np.average(y, axis=0, weights=sample_weight)

    def _get_base_estimator(self):
        """Estimator copied at each iteration: base_estimator, or the default RuleTreeRegressor."""
        return RuleTreeRegressor(max_depth=3) if self.base_estimator is None else self.base_estimator

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        """
        Fit the boosting.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Tabular data.
        y : numpy.ndarray of shape (n_samples,) or (n_samples, n_targets)
            Target.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights, used by the trees, by the initial prediction and by the validation error of the
            early stopping. If None, every instance has weight 1.

        Returns
        -------
        self : GBoostRegressor
        """
        check_loss(self.loss)
        y = check_target(y)
        X_train, X_val, y_train, y_val, w_train, w_val = validation_split(X, y, self.val_size, self.random_state,
                                                                          sample_weight)

        self.base_prediction_ = self._get_base_prediction(y_train, w_train)
        self.estimators_ = []
        residuals = y_train - self.base_prediction_
        residuals_val = y_val - self.base_prediction_

        base_estimator = self._get_base_estimator()
        rng = np.random.RandomState(self.random_state)
        stopping = EarlyStopping(self.patience)
        for _ in range(self.n_estimators):
            est = seeded_copy(base_estimator, rng)
            try:
                est.fit(X_train, residuals, sample_weight=w_train)
            except EmptyXGBTreeException:  # no split improves the residuals (e.g. gamma too high): stop
                break

            res_delta = self.learning_rate * est.predict(X_train)
            res_delta_val = self.learning_rate * est.predict(X_val)
            residuals -= res_delta
            residuals_val -= res_delta_val

            self.estimators_.append(est)
            if stopping.stop(weighted_abs_error(residuals_val, w_val)):
                # the last patience estimators did not improve the validation error
                self.estimators_ = self.estimators_[:len(self.estimators_) - self.patience]
                break

        return self


    def predict(self, X: np.ndarray):
        """
        Predict the target: the initial prediction plus the contributions of all the estimators.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Tabular data.

        Returns
        -------
        y_pred : numpy.ndarray of shape (n_samples,) or (n_samples, n_targets)
        """
        prediction = np.zeros((X.shape[0],) + np.shape(self.base_prediction_)) + self.base_prediction_

        for est in self.estimators_:
            prediction += self.learning_rate * est.predict(X)

        return prediction
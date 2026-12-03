"""GBoostClassifier: gradient boosting of RuleTrees for classification."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import expit
from sklearn.base import ClassifierMixin

from sklearn.model_selection import train_test_split

from RuleTree import RuleTreeRegressor
from RuleTree.base.RuleTreeBase import RuleTreeBase
from RuleTree.ensemble._boosting import EarlyStopping, check_loss, resolve_n_jobs, seeded_copy


class GBoostClassifier(ClassifierMixin, RuleTreeBase):
    """
    Gradient boosting for classification with RuleTreeRegressors as base estimators (one-vs-rest,
    logistic loss).

    For each class, a boosting of regression trees is fitted on the residuals of the predicted
    probability of the class; each leaf of each tree is given the Newton step of the log-odds of its
    instances (see :func:`~RuleTree.ensemble.GBoostClassifier.newton_leaf_values`).
    The prediction is the class with the highest probability. The classes are fitted in parallel.

    Parameters
    ----------
    base_estimator : RuleTreeRegressor, default=None
        Estimator fitted at each iteration. If None, RuleTreeRegressor(max_depth=4), built at fit time.
    n_estimators : int, default=100
        Maximum number of estimators per class.
    learning_rate : float, default=0.1
        Shrinkage of the contribution of each estimator.
    loss : 'squared_loss' or callable, default='squared_loss'
        Checked at fit time (any other string raises ValueError) but not used.
    patience : int, default=5
        Number of iterations without improvement before stopping.
    val_size : float, default=0.15
        Fraction of the training set used for validation (stratified).
    n_jobs : int or None, default=None
        Number of processes (at most one per class). None or -1 use all the CPUs; with 1, the classes are
        fitted in the current process.
    random_state : int or None, default=42
        Seed of the split between training and validation, and of the trees whose base estimator has no
        random_state (each tree gets a different seed drawn from it). If None, they change at every fit.

    Attributes
    ----------
    classes_ : list
        Classes of the target.
    base_log_odds : numpy.ndarray
        Initial log-odds of each class.
    estimators_ : list of list
        For each class, the fitted estimators with the value of each of their leaves.

    See Also
    --------
    GBoostRegressor : the same boosting for regression.

    Examples
    --------
    >>> from sklearn.datasets import load_breast_cancer
    >>> from RuleTree import RuleTreeRegressor
    >>> from RuleTree.ensemble.GBoostClassifier import GBoostClassifier
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> model = GBoostClassifier(base_estimator=RuleTreeRegressor(max_depth=2, random_state=0),
    ...                          n_estimators=10, n_jobs=1, random_state=0).fit(X, y)
    >>> round(model.score(X, y), 3)
    0.961
    """
    def __init__(self, base_estimator=None, n_estimators=100, learning_rate=.1,
                 loss='squared_loss', patience=5, val_size=.15, n_jobs=None, random_state=42):
        """Initialize the GBoostClassifier; see the class documentation for the parameters."""
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss
        self.patience = patience
        self.n_jobs = n_jobs
        self.val_size = val_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        """
        Fit a boosting for each class.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Tabular data.
        y : numpy.ndarray of shape (n_samples,)
            Target.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights, used by the initial log-odds, by the trees, by the values of their leaves and by
            the validation error of the early stopping. If None, every instance has weight 1.

        Returns
        -------
        self : GBoostClassifier
        """
        check_loss(self.loss)
        n_jobs = resolve_n_jobs(self.n_jobs)
        base_estimator = RuleTreeRegressor(max_depth=4) if self.base_estimator is None else self.base_estimator
        self.classes_ = np.unique(y).tolist()
        n_classes = len(self.classes_)
        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)

        self.base_log_odds = np.zeros(n_classes)
        self.base_prediction_ = np.zeros(n_classes)

        for i, classe in enumerate(self.classes_):
            self.base_log_odds[i] = np.log(weights[y == classe].sum() / weights[y != classe].sum())
            self.base_prediction_[i] = expit(self.base_log_odds[i])

        self.estimators_ = [[] for _ in self.classes_]
        # one seed per class for the trees without random_state, the same whatever the number of processes
        class_seeds = np.random.RandomState(self.random_state).randint(np.iinfo(np.int32).max, size=n_classes)

        args = [
            (
                i,
                classe,
                X,
                y,
                weights,
                base_estimator,
                self.base_prediction_[i],
                self.base_log_odds[i],
                self.learning_rate,
                self.n_estimators,
                self.val_size,
                self.patience,
                self.random_state,
                int(class_seeds[i]),
            )
            for i, classe in enumerate(self.classes_)
        ]

        if n_jobs == 1 or n_classes == 1:  # no new process: works also in scripts without if __name__ == "__main__"
            results = map(_train_one_class, args)
        else:
            with ProcessPoolExecutor(max_workers=min(n_jobs, n_classes)) as ex:
                results = list(ex.map(_train_one_class, args))
        for i, estimators in results:
            self.estimators_[i] = estimators

        return self


    def predict(self, X: np.ndarray):
        """
        Predict the class with the highest probability.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Tabular data.

        Returns
        -------
        y_pred : numpy.ndarray of shape (n_samples,)
        """
        prediction = np.ones((X.shape[0], len(self.classes_)))*self.base_log_odds

        for i, (classe, estimators_el) in enumerate(zip(self.classes_, self.estimators_)):
            for est, gamma_map in estimators_el:
                leafs = est.apply(X)
                leafs = np.vectorize(gamma_map.get)(leafs)
                prediction[:, i] += self.learning_rate * leafs

        prediction = np.argmax(expit(prediction), axis=1)
        prediction = np.asarray(self.classes_)[prediction]

        return prediction

def newton_leaf_values(leafs, residuals, prediction, sample_weight):
    """
    Value of each leaf of a tree: the Newton step of the log-odds of the instances in the leaf.

    For the logistic loss the gradient of an instance is its residual ``y - p`` and its hessian is
    ``p * (1 - p)``, where p is the predicted probability. The step of a leaf is the sum of the weighted
    gradients of its instances divided by the sum of their weighted hessians, both computed only on the
    instances in the leaf (as in Friedman's gradient boosting and scikit-learn). A leaf whose hessians
    sum to (almost) 0, i.e. whose instances are all predicted with certainty, gets 0.

    Parameters
    ----------
    leafs : numpy.ndarray of shape (n_samples,)
        Leaf of each instance.
    residuals : numpy.ndarray of shape (n_samples,)
        ``y - p`` of each instance (y is 1 for the class, 0 otherwise).
    prediction : numpy.ndarray of shape (n_samples,)
        Predicted probability p of each instance.
    sample_weight : numpy.ndarray of shape (n_samples,)
        Weight of each instance.

    Returns
    -------
    gamma_map : dict
        Leaf -> value.

    Examples
    --------
    >>> import numpy as np
    >>> leafs = np.array(["l", "l", "r"])
    >>> prediction = np.array([.5, .5, .25])
    >>> residuals = np.array([1, 0, 1]) - prediction
    >>> values = newton_leaf_values(leafs, residuals, prediction, np.ones(3))
    >>> float(values["l"]), float(values["r"])
    (0.0, 4.0)
    """
    hessians = prediction * (1 - prediction)
    gamma_map = {}
    for leaf_id in np.unique(leafs):
        in_leaf = leafs == leaf_id
        gradient_sum = np.dot(sample_weight[in_leaf], residuals[in_leaf])
        hessian_sum = np.dot(sample_weight[in_leaf], hessians[in_leaf])
        gamma_map[leaf_id] = gradient_sum / hessian_sum if hessian_sum > 1e-150 else 0.0
    return gamma_map


def _train_one_class(args):
    """Fit the boosting of one class (one-vs-rest), run in a separate process."""
    (i, classe, X, y, weights, base_estimator, base_pred, base_log_odds, lr, n_estimators, val_size, patience,
     random_state, trees_seed) = args
    rng = np.random.RandomState(trees_seed)

    X_train, X_val, y_train, y_val, w_train, w_val = train_test_split(X, y, weights, test_size=val_size,
                                                                      random_state=random_state, stratify=y)

    n_samples = len(y_train)
    residuals = (y_train == classe).astype(float) - base_pred
    y_val_bool = (y_val == classe).astype(float)
    prediction = np.ones((n_samples, )) * base_pred
    prediction_val = np.ones((X_val.shape[0], )) * base_pred
    log_odds_prediction = np.ones((n_samples, )) * base_log_odds
    log_odds_prediction_val = np.ones((X_val.shape[0], )) * base_log_odds

    estimators = []

    stopping = EarlyStopping(patience, strict=True,
                             previous=np.average(np.abs(y_val_bool - prediction_val), weights=w_val))
    for _ in range(n_estimators):
        est = seeded_copy(base_estimator, rng)
        est.fit(X_train, residuals, sample_weight=w_train)

        leafs = est.apply(X_train)
        leafs_val = est.apply(X_val)
        gamma_map = newton_leaf_values(leafs, residuals, prediction, w_train)

        gamma = np.vectorize(gamma_map.get)(leafs)
        gamma_val = np.vectorize(gamma_map.get)(leafs_val)
        res_delta = lr * gamma
        res_delta_val = lr * gamma_val

        log_odds_prediction += res_delta
        log_odds_prediction_val += res_delta_val
        new_prediction = expit(log_odds_prediction)
        new_prediction_val = expit(log_odds_prediction_val)
        if stopping.stop(np.average(np.abs(y_val_bool - new_prediction_val), weights=w_val)):
            # the current estimator is not added: the last patience - 1 ones did not improve the error
            estimators = estimators[:len(estimators) - patience + 1]
            break
        prediction = new_prediction
        prediction_val = new_prediction_val
        residuals = (y_train == classe).astype(float) - prediction

        estimators.append((est, gamma_map))

    return i, estimators
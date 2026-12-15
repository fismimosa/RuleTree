"""RuleTreeNode: a node of a RuleTree."""

import importlib
from typing import Union, Optional

import numpy as np
from sklearn.base import TransformerMixin

from RuleTree.base.RuleTreeBaseStump import RuleTreeBaseStump
from RuleTree.utils.data_utils import log_odds

# statistics set during fit (see RuleTree._grow), saved by node_to_dict when present
SAVED_STATISTICS = ("samples",)


class RuleTreeNode:
    """
    A node of a RuleTree: a leaf with a prediction, or an internal node with a stump that splits its
    instances between its two children.

    The identifier of a node is its path from the root: ``"R"`` is the root, ``"Rl"`` and ``"Rr"``
    its left and right children, ``"Rlr"`` the right child of ``"Rl"``, and so on.

    Parameters
    ----------
    node_id : str
        Identifier of the node.
    prediction : int, str or float
        Predicted class, value or cluster label.
    prediction_probability : numpy.ndarray or float
        Class probabilities (classification) or standard deviation of the target (regression).
    log_odds : numpy.ndarray or float
        Log-odds of the classes (classification).
    classes : numpy.ndarray or None
        Classes of the target (classification), None otherwise.
    parent : RuleTreeNode or None
        Parent node (None for the root).
    stump : RuleTreeBaseStump, default=None
        Split of the node (None for a leaf).
    node_l, node_r : RuleTreeNode, default=None
        Left and right children (None for a leaf).
    **kwargs : dict
        Other attributes, e.g. ``samples`` (number of instances).

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from RuleTree import RuleTreeClassifier
    >>> X, y = load_iris(return_X_y=True)
    >>> model = RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    >>> node = model.get_node_by_id("Rr")
    >>> node.get_depth(), node.samples, node.is_leaf()
    (1, 100, False)
    >>> node.stump.get_rule()["textual_rule"], node.node_l.node_id
    ('X_3 <= 1.75', 'Rrl')
    """

    def __init__(self,
                 node_id: str,
                 prediction: Union[int, str, float],
                 prediction_probability: Union[np.ndarray, float],
                 log_odds: Union[np.ndarray, float],
                 classes: np.ndarray,
                 parent: Optional['RuleTreeNode'],
                 stump: RuleTreeBaseStump = None,
                 node_l: 'RuleTreeNode' = None,
                 node_r: 'RuleTreeNode' = None,
                 **kwargs):
        """Initialize the node; see the class documentation for the parameters."""
        self.node_id = node_id
        self.prediction = prediction
        self.prediction_probability = prediction_probability
        self.log_odds = log_odds
        self.classes = classes
        self.parent = parent
        self.stump = stump
        self.node_l = node_l
        self.node_r = node_r

        for name, value in kwargs.items():
            setattr(self, name, value)
            
        
    def is_leaf(self):
        """
        Whether the node is a leaf (it has no children).

        Returns
        -------
        is_leaf : bool
        """
        return self.node_l is None and self.node_r is None

    def make_leaf(self):
        """
        Make the node a leaf by removing its children.

        Returns
        -------
        self : RuleTreeNode
        """
        self.node_l, self.node_r = None, None
        return self

    def simplify(self) -> 'RuleTreeNode':
        """
        Merge the subtrees whose leaves all have the same prediction (see prune_useless_leaves).

        Returns
        -------
        self : RuleTreeNode
            The root of the simplified subtree.
        """
        self._simplify()
        return self

    def _simplify(self):
        """Make a leaf of every node whose leaves all have the same prediction."""
        if self.is_leaf():
            return {_hashable(self.prediction)}
        else:
            all_pred = self.node_l._simplify() | self.node_r._simplify()

            if len(all_pred) == 1:
                prediction = self.node_l.prediction  # the same of all the leaves of the subtree
                self.make_leaf()
                self.prediction = prediction
                return all_pred
            else:
                return all_pred

    def set_stump(self, stump:RuleTreeBaseStump):
        """
        Set the split of the node, and the identifier of the node in the stump (``node_id_``).

        Parameters
        ----------
        stump : RuleTreeBaseStump
            The fitted stump.
        """
        self.stump = stump
        stump.node_id_ = self.node_id

    def get_depth(self):
        """
        Depth of the node, from its identifier (the root has depth 0).

        Returns
        -------
        depth : int
        """
        return len(self.node_id) - 1

    def get_rule(self, columns_names:list=None, scaler:TransformerMixin=None):
        """
        Rules of the subtree, as a nested dictionary (see RuleTree.get_rules).

        Parameters
        ----------
        columns_names : list of str, default=None
            Names of the tabular features.
        scaler : TransformerMixin, default=None
            Scaler used to preprocess the data: the thresholds are shown in the original scale.

        Returns
        -------
        rule : dict
            Statistics of the node (``node_id``, ``is_leaf``, ``prediction``, ``prediction_probability``,
            ``log_odds``, ``prediction_classes_``), the rules of the children (``left_node``,
            ``right_node``) and, for an internal node, the rule of its stump.
        """
        rule = {
            "node_id": self.node_id,
            "is_leaf": self.is_leaf(),
            "prediction": self.prediction,
            "prediction_probability": self.prediction_probability,
            "log_odds": self.log_odds,
            "prediction_classes_": self.classes,
            "left_node": self.node_l.get_rule(columns_names = columns_names, scaler = scaler) if self.node_l is not None else None,
            "right_node": self.node_r.get_rule(columns_names = columns_names, scaler = scaler) if self.node_r is not None else None,
        }
    
        if not self.is_leaf():
            rule |= self.stump.get_rule(columns_names=columns_names, scaler=scaler)
    
        return rule

    def update_statistics(self, data, y, idx=None, context=None, cache=None, sample_weight=None):
        """
        Recompute the statistics of classification of the node (majority class, class probabilities,
        log-odds, number of instances) on the instances ``idx``, and the statistics of its stump.
        A node without instances predicts nan.

        Parameters
        ----------
        data : dict
            Whole data set, as ``{data_type: array}``.
        y : numpy.ndarray
            Target of the whole data set.
        idx : numpy.ndarray, default=None
            Indices of the instances reaching the node. If None, all the instances.
        context : RuleTree, default=None
            The tree, whose ``classes_`` are used when the node has none.
        cache : dict, default=None
            Cache of the tree, passed to the stump.
        sample_weight : numpy.ndarray, default=None
            Sample weights of the whole data set; if None, every instance has weight 1.
        """
        if idx is None:
            idx = slice(None)

        y_local = y[idx]
        weights = np.ones(len(y_local)) if sample_weight is None else np.asarray(sample_weight, dtype=float)[idx]

        classes = None
        if self.classes is not None:
            classes = np.asarray(self.classes)
        elif context is not None and hasattr(context, "classes_") and context.classes_ is not None:
            classes = np.asarray(context.classes_)
        else:
            classes = np.unique(y)

        if classes.ndim == 0:
            classes = classes.reshape(1)

        class_counts = np.array([np.sum(weights[y_local == class_label]) for class_label in classes], dtype=float)

        if y_local.shape[0] > 0 and class_counts.sum() > 0:
            self.prediction = classes[np.argmax(class_counts)]
            self.prediction_probability = class_counts / weights.sum()
            self.log_odds = log_odds(class_counts, weights.sum())
        else:
            self.prediction = np.nan
            self.prediction_probability = np.zeros(len(classes), dtype=float)
            self.log_odds = np.full(len(classes), np.nan, dtype=float)

        self.classes = classes
        self.samples = len(y_local)

        if self.stump is not None and not self.is_leaf():
            self.stump.update_statistics(data, y, idx=idx, sample_weight=sample_weight, context=context,
                                         node_id=self.node_id, cache=cache)
    
    def node_to_dict(self, classes=None):
        """
        Dictionary representation of the node (without its children, referenced by id).

        The values that :meth:`dict_to_node` rebuilds by itself are left out: the classes of the node
        (``prediction_classes_``) when they are the ones of the tree, and the log-odds when they follow
        from the class probabilities (see :func:`derived_log_odds`).

        Parameters
        ----------
        classes : array-like, default=None
            Classes of the tree (``classes_``), None for the trees that are not classifiers.

        Returns
        -------
        node_dict : dict
            JSON-friendly dictionary with the statistics of the node (also ``samples``), the ids of its
            children and, for an internal node, the dictionary of its stump.
        """
        node_as_dict ={
            "node_id": self.node_id,
            "is_leaf": self.is_leaf(),
            "prediction": self.prediction,
            "prediction_probability": self.prediction_probability if isinstance(self.prediction_probability, float) else np.array(self.prediction_probability).tolist(),
            "left_node": self.node_l.node_id if self.node_l is not None else None,
            "right_node": self.node_r.node_id if self.node_r is not None else None,
        }
        if not _same_classes(self.classes, classes):  # e.g. the clusters, marked by the class "NA"
            node_as_dict["prediction_classes_"] = None if self.classes is None else np.array(self.classes).tolist()
        if not _same_values(self.log_odds, derived_log_odds(self.prediction_probability, self.classes)):
            node_as_dict["log_odds"] = self.log_odds if self.log_odds is None or isinstance(self.log_odds, float) \
                else np.array(self.log_odds).tolist()
        node_as_dict |= {name: getattr(self, name) for name in SAVED_STATISTICS if hasattr(self, name)}

        if not self.is_leaf():
            node_as_dict |= self.stump.node_to_dict()
        
        return node_as_dict

    @classmethod
    def dict_to_node(cls, info_dict, classes=None):
        """
        Create a node from a dictionary created by :meth:`node_to_dict` (children not linked).

        Parameters
        ----------
        info_dict : dict
            Dictionary representation of the node.
        classes : array-like, default=None
            Classes of the tree, given to the node when the dictionary has no ``prediction_classes_``.

        Returns
        -------
        node : RuleTreeNode
        """
        prediction = info_dict['prediction']
        node_classes = info_dict.get('prediction_classes_', classes)  # saved for every node before
        node_log_odds = info_dict['log_odds'] if 'log_odds' in info_dict \
            else derived_log_odds(info_dict['prediction_probability'], node_classes)
        node = RuleTreeNode(node_id=info_dict['node_id'],
                            # a multi-target prediction is saved as a list
                            prediction=np.array(prediction) if isinstance(prediction, list) else prediction,
                            prediction_probability=info_dict['prediction_probability'],
                            log_odds=node_log_odds,
                            parent=None,
                            classes=node_classes,
                            **{name: info_dict[name] for name in SAVED_STATISTICS if name in info_dict})
        if not info_dict['is_leaf']:
            node.set_stump(stump_class(info_dict).dict_to_node(info_dict))

        return node

    def predict(self, data, idx:np.ndarray=None, prediction_step=np.inf, context=None, cache=None):
        """
        Predictions, leaves and probabilities of the instances, traversing the subtree.

        Parameters
        ----------
        data : dict or numpy.ndarray
            Data set, as ``{data_type: array}``. A single array is passed as is to the stumps.
        idx : numpy.ndarray, default=None
            Indices of the instances to predict. If None, all the instances.
        prediction_step : int, default=numpy.inf
            Maximum number of splits to traverse: with a finite value, the prediction of the node
            reached after that many splits.
        context : RuleTree, default=None
            The tree, passed to the stumps with the identifier of their node.
        cache : dict, default=None
            Cache of the tree, passed to the stumps.

        Returns
        -------
        labels : numpy.ndarray of shape (n_samples,)
            Prediction of each instance.
        leaves : numpy.ndarray of shape (n_samples,)
            Id of the node reached by each instance.
        proba : numpy.ndarray of shape (n_samples, n_values)
            ``prediction_probability`` of the node reached by each instance.
        """
        if idx is None:
            idx = np.arange(len(next(iter(data.values()))) if isinstance(data, dict) else len(data))
        n = len(idx)

        if self.is_leaf() or prediction_step < 1:
            return np.array([self.prediction] * n), \
                np.array([self.node_id] * n), \
                np.array(np.array([self.prediction_probability] * n).reshape(n, -1))

        else:
            labels, leaves, proba = (
                # isinstance also matches np.str_: a fixed-size string dtype would truncate longer labels;
                # a multi-target prediction gives one row of values per instance
                np.full((n,) + np.shape(self.prediction), fill_value=-1,
                        dtype=object if isinstance(self.prediction, str) else np.asarray(self.prediction).dtype),
                np.zeros(n, dtype=object),
                np.ones((
                    n,
                    1 if type(self.prediction_probability) in [float, int] else len(self.prediction_probability)
                ), dtype=float) * -1
            )

            labels_clf = self.stump.apply(data, idx, context=context, node_id=self.node_id, cache=cache)
            if np.any(labels_clf == 1):
                child_labels, leaves[labels_clf == 1], proba[labels_clf == 1] = (
                    self.node_l.predict(data, idx=idx[labels_clf == 1], prediction_step=prediction_step - 1,
                                        context=context, cache=cache))
                labels = _with_dtype_for(labels, child_labels)
                labels[labels_clf == 1] = child_labels
            if np.any(labels_clf == 2):
                child_labels, leaves[labels_clf == 2], proba[labels_clf == 2] = (
                    self.node_r.predict(data, idx=idx[labels_clf == 2], prediction_step=prediction_step - 1,
                                        context=context, cache=cache))
                labels = _with_dtype_for(labels, child_labels)
                labels[labels_clf == 2] = child_labels

            return labels, leaves, proba

    def get_predicates(self) -> dict:
        """
        Internal nodes of the subtree in depth-first order.

        Returns
        -------
        predicates : dict
            Node id -> RuleTreeNode.
        """
        if self.is_leaf():
            return {}
        else:
            return {self.node_id: self} | self.node_l.get_predicates() | self.node_r.get_predicates()

    def get_node_by_id(self, node_id: str) -> Optional['RuleTreeNode']:
        """
        Node of the subtree with the given identifier.

        Parameters
        ----------
        node_id : str
            Identifier of the node.

        Returns
        -------
        node : RuleTreeNode or None
            The node, or None if not in the subtree.
        """
        if self.node_id == node_id:
            return self

        for child in (self.node_l, self.node_r):
            if child is not None:
                node = child.get_node_by_id(node_id)
                if node is not None:
                    return node

        return None

    def get_leaf_nodes(self) -> dict:
        """
        Leaves of the subtree.

        Returns
        -------
        leaves : dict
            Node id -> RuleTreeNode.
        """
        if self.is_leaf():
            return {self.node_id: self}
        else:
            return self.node_l.get_leaf_nodes() | self.node_r.get_leaf_nodes()


def _hashable(prediction):
    """A prediction that can be put in a set: a tuple for a multi-target prediction."""
    return tuple(np.ravel(prediction).tolist()) if np.ndim(prediction) > 0 else prediction


def _with_dtype_for(labels: np.ndarray, child_labels: np.ndarray) -> np.ndarray:
    """
    ``labels``, converted if needed to a dtype that can hold ``child_labels``: e.g. to float for the nan
    predicted by a node without instances after update_statistics, which an int array would turn into a
    number.
    """
    if np.can_cast(child_labels.dtype, labels.dtype, casting="same_kind"):
        return labels
    try:
        return labels.astype(np.result_type(labels, child_labels))
    except TypeError:  # no common dtype, e.g. strings and nan
        return labels.astype(object)


def stump_class(stump_dict: dict) -> type:
    """
    Class of a stump saved by node_to_dict: ``stump_class`` in module ``stump_type``.

    Parameters
    ----------
    stump_dict : dict
        Dictionary representation of the stump.

    Returns
    -------
    stump_class : type
    """
    return getattr(importlib.import_module(stump_dict['stump_type']), stump_dict['stump_class'])


def derived_log_odds(prediction_probability, classes):
    """
    Log-odds of the classes of a node computed from its class probabilities, as the classification trees
    compute them from the class counts: ``log(p / (1 - p))`` for each class, -inf and +inf for the
    probabilities 0 and 1, nan for a node without instances (all the probabilities 0).

    Parameters
    ----------
    prediction_probability : array-like or float
        Class probabilities of the node (the standard deviation of the target, for regression).
    classes : array-like or None
        Classes of the node.

    Returns
    -------
    log_odds : numpy.ndarray or float
        One value per class; nan when the node has no class probabilities (regression, clustering).

    Examples
    --------
    >>> derived_log_odds([0.5, 0.25, 0.25, 0.0], ["a", "b", "c", "d"]).round(3).tolist()
    [0.0, -1.099, -1.099, -inf]
    >>> derived_log_odds(1.3, None)
    nan
    """
    if classes is None or np.ndim(prediction_probability) != 1 or len(prediction_probability) != len(classes):
        return np.nan
    probabilities = np.asarray(prediction_probability, dtype=float)
    if probabilities.sum() <= 0:  # a node that no instance reaches
        return np.full(len(probabilities), np.nan)
    return log_odds(probabilities, 1.0)


def _same_classes(classes, other) -> bool:
    """Whether two arrays of classes (or None) are the same."""
    if classes is None or other is None:
        return classes is None and other is None
    return np.array_equal(np.asarray(classes), np.asarray(other))


def _same_values(value, other) -> bool:
    """Whether two numbers or arrays (or None) are equal, up to rounding errors; nan equals nan."""
    if value is None or other is None:
        return value is None and other is None
    try:
        value, other = np.asarray(value, dtype=float), np.asarray(other, dtype=float)
    except (TypeError, ValueError):
        return False
    return value.shape == other.shape and np.allclose(value, other, rtol=1e-9, atol=1e-12, equal_nan=True)

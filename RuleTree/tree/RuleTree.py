"""
Base class of the RuleTree models: a decision tree built node by node, where each node is split
by a stump chosen among the base stumps.
"""

import contextlib
import heapq
import importlib
import json
import numbers
import random
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Optional

import numpy as np
import sklearn
from sklearn.base import ClassifierMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_random_state

from RuleTree.base.RuleTreeBase import RuleTreeBase
from RuleTree.exceptions import NoSplitFoundWarning
from RuleTree.tree.RuleTreeNode import RuleTreeNode, stump_class
from RuleTree.base.RuleTreeBaseStump import RuleTreeBaseStump
from RuleTree.utils.data_utils import json_numpy_encoder


class RuleTree(RuleTreeBase, ABC):
    """
    Base class of the RuleTree models.

    A RuleTree is a binary decision tree built best-first: the nodes are split one at a time, in the
    order given by ``queue_push``, until a stopping criterion is met. Each split is a *stump* (see
    :class:`RuleTree.base.RuleTreeBaseStump.RuleTreeBaseStump`) chosen among ``base_stumps``, so the
    same tree can mix different kinds of splits (thresholds on features, distances from pivots,
    shapelets, ...) and different data types (tabular data, time series, images).

    The subclasses define the task: :class:`RuleTreeClassifier`, :class:`RuleTreeRegressor`,
    :class:`RuleTreeCluster` and its variants.

    Parameters
    ----------
    max_leaf_nodes : int, float or None
        Maximum number of leaves. If None or inf, unlimited.
    min_samples_split : int
        Minimum number of instances to split a node.
    max_depth : int, float or None
        Maximum depth of the tree (the root has depth 0). If None or inf, unlimited.
    prune_useless_leaves : bool
        Whether to merge, after fit, the sibling leaves with the same prediction.
    base_stumps : RuleTreeBaseStump or list
        Stumps used to split the nodes. One of:

        - a stump;
        - a list of stumps, chosen with equal probability;
        - a list of tuples ``(probability, stump)`` or ``(probability, stump, data_types)``, where the
          probabilities sum to 1 and ``data_types`` (a data type or a list of data types, see
          :data:`RuleTree.utils.define.DATA_INPUT_TYPES`) restricts the data the stump is used on.
          By default, a stump is used on every data type it supports. The probability of a stump is
          split equally among its data types.
    stump_selection : {'random', 'best'}
        How the stump of each node is chosen: at random according to the probabilities, or the one
        with the highest gain among all the stumps and data types (the probabilities are then ignored).
        Other values raise ValueError at fit time.
    random_state : int, RandomState instance or None
        Seed of the random choice of the stumps, also given to the stumps whose random_state is None
        (so that they do not break ties at random). If None, the choice of the stumps and the stumps
        without a random_state are not reproducible.
    exceptions : {'raise', 'ignore'}, default='raise'
        What to do when a stump raises an error while splitting a node: raise it, or warn
        (RuntimeWarning) and, with stump_selection='random', make the node a leaf; with 'best', skip
        that stump (the node becomes a leaf if no stump is left).

    Attributes
    ----------
    root : RuleTreeNode
        Root of the fitted tree.
    candidate_splits_ : list of tuple
        Pairs (stump, data type) usable on the training data, with their probability:
        ``(probability, stump, data_type)``.
    cache_ : dict
        Values cached by the stumps, e.g. the distance matrix of the pivot stumps (see :meth:`get_cache`).
        Saved by ``pickle``, not by :meth:`to_dict`.

    See Also
    --------
    RuleTreeClassifier, RuleTreeRegressor, RuleTreeCluster : the trees for each task.
    RuleTree.base.RuleTreeBaseStump.RuleTreeBaseStump : the interface of the stumps.
    """
    def __init__(self,
                 max_leaf_nodes,
                 min_samples_split,
                 max_depth,
                 prune_useless_leaves,
                 base_stumps,
                 stump_selection, # ['random', 'best']
                 random_state,
                 exceptions='raise'
                 ):
        """Initialize the RuleTree; see the class documentation for the parameters."""
        self.tiebreaker = 0
        self.root:Optional[RuleTreeNode] = None
        self.queue = []

        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.prune_useless_leaves = prune_useless_leaves

        self.base_stumps = base_stumps
        self.stump_selection = stump_selection

        self.random_state = random_state
        self.exceptions = exceptions

    def _check_parameters(self):
        """Validate the parameters with a fixed set of values; called by fit and partial_fit."""
        if self.exceptions not in ('raise', 'ignore'):
            raise ValueError(f"exceptions must be 'raise' or 'ignore', got {self.exceptions!r}")
        if self.stump_selection not in ('random', 'best'):
            raise ValueError(f"stump_selection must be 'random' or 'best', got {self.stump_selection!r}")

    def _parse_base_stumps(self) -> list[tuple[float, RuleTreeBaseStump, Optional[tuple]]]:
        """Normalize ``base_stumps`` into a list of ``(probability, stump, data_types)``."""
        task = self._get_stumps_task()
        entries = self.base_stumps if isinstance(self.base_stumps, list) else [self.base_stumps]
        if len(entries) == 0:
            raise ValueError("base_stumps is empty.")

        parsed = []
        for entry in entries:
            if isinstance(entry, RuleTreeBaseStump):
                p, stump, data_types = 1 / len(entries), entry, None
            elif isinstance(entry, Sequence) and len(entry) in (2, 3):
                p, stump = entry[0], entry[1]
                data_types = entry[2] if len(entry) == 3 else None
            else:
                raise ValueError(f"Invalid base_stumps entry {entry!r}: expected a stump, (probability, stump) "
                                 f"or (probability, stump, data_types).")

            if not isinstance(stump, RuleTreeBaseStump) or stump.task != task:
                raise TypeError(f"{stump!r} is not a stump for {task} (task {getattr(stump, 'task', None)}).")

            if data_types is not None:
                data_types = (data_types,) if isinstance(data_types, str) else tuple(data_types)
                unsupported = [t for t in data_types if not stump.supports(t)]
                if unsupported:
                    raise ValueError(f"{stump.__class__.__name__} does not support {unsupported} data, "
                                     f"only {list(stump.supported_data_types)}.")

            parsed.append((p, stump, data_types))

        if not np.isclose(sum(p for p, _, _ in parsed), 1.):
            raise ValueError("The probabilities in base_stumps must sum to 1.")

        return parsed

    def _set_candidate_splits(self, data: dict):
        """
        Compute the pairs (stump, data type) that can split ``data``, with their selection probability,
        and store them in ``candidate_splits_``. The stumps receive the seed of the tree (see _seeded).
        """
        candidates = []
        seed = self._seed if hasattr(self, "_seed") else self._stumps_seed()
        for p, stump, data_types in self._parse_base_stumps():
            stump = self._seeded(stump, seed)
            usable = [t for t in (data_types or stump.supported_data_types) if t in data]
            candidates += [(p / len(usable), stump, t) for t in usable]

        if not candidates:
            raise ValueError(f"None of the base stumps supports the provided data ({', '.join(data)}).")

        for data_type in data.keys() - {t for _, _, t in candidates}:
            warnings.warn(f"No base stump uses the {data_type} data: it will be ignored.", UserWarning)

        total = sum(p for p, _, _ in candidates)
        self.candidate_splits_ = [(p / total, stump, t) for p, stump, t in candidates]

    def _stumps_seed(self):
        """Seed of the random choices of the tree and of the stumps without a random_state."""
        if self.random_state is None or isinstance(self.random_state, numbers.Integral):
            return self.random_state
        return int(check_random_state(self.random_state).randint(np.iinfo(np.int32).max))

    @staticmethod
    def _seeded(stump: RuleTreeBaseStump, seed) -> RuleTreeBaseStump:
        """
        The stump, or a copy of it where every random_state left to None (also of its components) is
        set to ``seed``: with the tree's random_state, the stumps do not break ties at random.
        """
        if seed is None:
            return stump

        unset = {name: seed for name, value in stump.get_params(deep=True).items()
                 if (name == "random_state" or name.endswith("__random_state")) and value is None}
        return sklearn.clone(stump).set_params(**unset) if unset else stump

    def _get_random_split(self) -> tuple[RuleTreeBaseStump, str]:
        """Draw a pair (stump, data type) from ``candidate_splits_`` according to their probabilities."""
        _, stump, data_type = self._random.choices(self.candidate_splits_,
                                                    weights=[p for p, _, _ in self.candidate_splits_])[0]
        return sklearn.clone(stump), data_type

    def get_cache(self, namespace: str) -> dict:
        """
        Dictionary where the stumps store values shared among the splits, e.g. the distance matrix of the
        pivot stumps or the embeddings of the instances. The cache is emptied at every :meth:`fit` and
        kept afterwards: :meth:`partial_fit`, :meth:`update_statistics`, :meth:`predict` and :meth:`apply`
        reuse it (the pivot stumps with an embedder add to it the embeddings of the new instances). It
        can be emptied with :meth:`clear_cache`.

        The cache only avoids computing the same values again: a stump must work also without it (in a
        tree loaded with :meth:`from_dict`, after :meth:`clear_cache`, outside a tree). It is not saved
        by :meth:`to_dict`, and it is saved by ``pickle``, so that a pickled tree goes on without
        computing it again (see :doc:`/guides/saving`).

        Parameters
        ----------
        namespace : str
            Name of the cache. Each transformer uses its ``cache_namespace()``: its class name and a hash
            of its hyperparameters, e.g. ``get_cache(transformer.cache_namespace())`` (the same for
            the stumps that implement ``fit`` without a transformer).

        Returns
        -------
        cache : dict
            The cache of the namespace (created if missing).
        """
        return self._stump_cache().setdefault(namespace, {})

    def _stump_cache(self) -> dict:
        """
        Cache of the tree passed to the stumps and to their components (created if missing): a
        dictionary namespace -> dictionary of values (see :meth:`get_cache`).
        """
        if not hasattr(self, "cache_"):
            self.cache_ = {}

        return self.cache_

    def clear_cache(self):
        """
        Remove all the values cached by the stumps (see :meth:`get_cache`): before :meth:`partial_fit` on
        data different from the ones of :meth:`fit`, or before pickling a tree that will not be grown
        further, whose cache can be large (e.g. ``n_samples ** 2`` distances for the pivot stumps).
        """
        self.cache_ = {}

    def _set_classes(self, y):
        """Set ``classes_`` and ``n_classes_``, the classes of the target: only for classification trees."""
        if isinstance(self, ClassifierMixin):
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)

    def fit(self, X:np.ndarray|None=None, y:np.ndarray|None=None,
            X_ts:np.ndarray|None=None, X_img:np.ndarray|None=None, X_txt:np.ndarray|None=None, sample_weight=None):
        """
        Fit the tree on the provided data, starting from an empty tree.

        At least one of X, X_ts, X_img and X_txt must be given; all the inputs refer to the same
        instances. Each argument is a data type (see :data:`RuleTree.utils.define.DATA_INPUT_TYPES`):
        the stumps are used on the data types they support.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features), default=None
            Tabular data.
        y : numpy.ndarray of shape (n_samples,), default=None
            Target (None for clustering).
        X_ts : numpy.ndarray of shape (n_samples, n_signals, length), default=None
            Time series.
        X_img : numpy.ndarray of shape (n_samples, height, width) or (n_samples, height, width, channels), default=None
            Images, with the channels last (e.g. RGB).
        X_txt : array-like of shape (n_samples,), default=None
            Texts.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights, used by the splits (the stumps) and by the statistics of the nodes
            (predictions, probabilities); an integer weight counts as the instance repeated. If None, all 1.

        Returns
        -------
        self : RuleTree
            The fitted tree.

        Raises
        ------
        ValueError
            If no input is given, the inputs have different numbers of instances, or no stump supports
            the provided data.
        """
        self._check_parameters()
        y = self._check_target(y)
        data = self._validate_inputs(X=X, y=y, X_ts=X_ts, X_img=X_img, X_txt=X_txt)

        self.clear_cache()
        self.tiebreaker = 0
        self.queue = []
        self._seed = self._stumps_seed()
        self._random = random.Random(self._seed)
        self._set_classes(y)
        self._set_candidate_splits(data)

        with self._using_sample_weight(sample_weight):
            idx = np.arange(self._n_samples(data))
            self.root = self.prepare_node(y=y, idx=idx, node_id="R")
            self.queue_push(self.root, idx)

            self._grow(data, y, sample_weight)

        return self

    def partial_fit(self, X:np.ndarray|None=None, y:np.ndarray|None=None,
                    X_ts:np.ndarray|None=None, X_img:np.ndarray|None=None, X_txt:np.ndarray|None=None,
                    sample_weight=None):
        """
        Continue growing the fitted tree: the current leaves are split further using the provided data,
        within the limits of max_depth and max_leaf_nodes (e.g. after increasing them with set_params).
        The existing splits are not changed. If the tree is not fitted, this is :meth:`fit`.

        The cache of the stumps (see :meth:`get_cache`) is kept: call :meth:`clear_cache` first if the
        data differ from those used to fill it.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features), default=None
            Tabular data.
        y : numpy.ndarray of shape (n_samples,), default=None
            Target (None for clustering).
        X_ts : numpy.ndarray of shape (n_samples, n_signals, length), default=None
            Time series.
        X_img : numpy.ndarray of shape (n_samples, height, width) or (n_samples, height, width, channels), default=None
            Images, with the channels last (e.g. RGB).
        X_txt : array-like of shape (n_samples,), default=None
            Texts.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights, used by the splits (the stumps) and by the statistics of the nodes
            (predictions, probabilities); an integer weight counts as the instance repeated. If None, all 1.

        Returns
        -------
        self : RuleTree
            The fitted tree.
        """
        if self.root is None:
            return self.fit(X=X, y=y, X_ts=X_ts, X_img=X_img, X_txt=X_txt, sample_weight=sample_weight)

        self._check_parameters()
        y = self._check_target(y)
        data = self._validate_inputs(X=X, y=y, X_ts=X_ts, X_img=X_img, X_txt=X_txt)

        if not hasattr(self, "_seed"):
            self._seed = self._stumps_seed()
        if not hasattr(self, "_random"):
            self._random = random.Random(self._seed)
        if not hasattr(self, "classes_"):
            self._set_classes(y)
        self._set_candidate_splits(data)

        self.queue = []
        self._push_leaves(self.root, data, np.arange(self._n_samples(data)))

        with self._using_sample_weight(sample_weight):
            self._grow(data, y, sample_weight)

        return self

    # sample weights of the current fit, partial_fit or update_statistics (None outside them), read by the
    # nodes through _node_weights
    _sample_weight = None

    @contextlib.contextmanager
    def _using_sample_weight(self, sample_weight):
        """Make sample_weight available to the nodes (see _node_weights) for the duration of a call."""
        self._sample_weight = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        try:
            yield
        finally:
            self._sample_weight = None

    def _node_weights(self, idx) -> np.ndarray:
        """
        Sample weights of the instances ``idx``, to compute the statistics of a node: the ones given to fit,
        partial_fit or update_statistics, or 1 for every instance.
        """
        idx = np.asarray(idx)
        return np.ones(len(idx)) if self._sample_weight is None else self._sample_weight[idx]

    def _push_leaves(self, node: RuleTreeNode, data: dict, idx: np.ndarray):
        """Push the leaves of the subtree rooted at ``node`` into the queue, with the instances reaching them."""
        if node.is_leaf():
            self.queue_push(node, idx)
            return

        labels = node.stump.apply(data, idx, context=self, node_id=node.node_id, cache=self._stump_cache())
        self._push_leaves(node.node_l, data, idx[labels == 1])
        self._push_leaves(node.node_r, data, idx[labels == 2])

    def _grow(self, data: dict, y: np.ndarray|None, sample_weight=None):
        """
        Split the nodes in the queue until a stopping criterion is met, then prune the useless leaves
        (if requested) and call _post_fit_fix.
        """
        nbr_curr_nodes = 0
        y_split = self._split_target(y)  # the target seen by the stumps; the nodes use y
        max_leaf_nodes = float("inf") if self.max_leaf_nodes is None else self.max_leaf_nodes
        while len(self.queue) > 0 and nbr_curr_nodes + len(self.queue) < max_leaf_nodes:
            idx, current_node = self.queue_pop()

            if (len(idx) < self.min_samples_split
                    or nbr_curr_nodes + len(self.queue) + 1 >= max_leaf_nodes
                    or (self.max_depth is not None and current_node.get_depth() >= self.max_depth)
                    or self.check_additional_halting_condition(y=y, curr_idx=idx)):
                self.make_leaf(current_node)
                nbr_curr_nodes += 1
                continue

            try:
                clf = self.make_split(data, y_split, idx, sample_weight=sample_weight,
                                      node_id=current_node.node_id)
                labels = clf.apply(data, idx, context=self, node_id=current_node.node_id, cache=self._stump_cache())
            except NoSplitFoundWarning:
                self.make_leaf(node=current_node)
                nbr_curr_nodes += 1
                continue
            except Exception as e:
                if self.exceptions == 'raise':
                    raise e
                self.make_leaf(node=current_node)
                nbr_curr_nodes += 1
                _warn_ignored(e, current_node.node_id)
                continue

            if self.is_split_useless(data, idx, labels):
                self.make_leaf(current_node)
                nbr_curr_nodes += 1
                continue

            idx_l, idx_r = idx[labels == 1], idx[labels == 2]

            current_node.set_stump(clf)
            current_node.node_l = self.prepare_node(y, idx_l, current_node.node_id + "l", )
            current_node.node_r = self.prepare_node(y, idx_r, current_node.node_id + "r", )
            current_node.node_l.parent, current_node.node_r.parent = current_node, current_node

            self.queue_push(current_node.node_l, idx_l)
            self.queue_push(current_node.node_r, idx_r)

        self.queue = []

        if self.prune_useless_leaves:
            self.root = self.root.simplify()

        self._post_fit_fix()

    def _check_target(self, y):
        """
        The target as an array (None for clustering); called by fit, partial_fit and update_statistics.
        The regression trees also turn a target of shape (n_samples, 1) into (n_samples,), so that they
        predict a vector.
        """
        return None if y is None else np.asarray(y)

    def _split_target(self, y):
        """
        Target given to the stumps to fit the splits. The default implementation is y itself; the
        regression tree weighs its targets (see RuleTreeRegressor's target_weights).
        """
        return y

    def make_split(self, data: dict, y: np.ndarray|None, idx: np.ndarray, sample_weight=None,
                   node_id: Optional[str] = None) -> RuleTreeBaseStump:
        """
        Fit the split of a node, choosing among ``candidate_splits_`` according to ``stump_selection``:
        a random pair (stump, data type), or the pair with the highest gain (``gain_``).

        Parameters
        ----------
        data : dict
            Whole data set, as ``{data_type: array}``.
        y : numpy.ndarray or None
            Target of the whole data set.
        idx : numpy.ndarray
            Indices of the instances in the node.
        sample_weight : numpy.ndarray, default=None
            Sample weights of the whole data set.
        node_id : str, default=None
            Identifier of the node, passed to the stumps.

        Returns
        -------
        stump : RuleTreeBaseStump
            The fitted stump.

        Raises
        ------
        NoSplitFoundWarning
            If no stump can split the node.
        """
        if self.stump_selection == 'random':
            stump, data_type = self._get_random_split()
            stump.fit(data, y, idx=idx, data_type=data_type, sample_weight=sample_weight,
                      context=self, node_id=node_id, cache=self._stump_cache())

            return stump

        elif self.stump_selection == 'best':
            clfs = []
            info_gains = []
            for _, stump, data_type in self.candidate_splits_:
                try:
                    stump = sklearn.clone(stump)
                    stump.fit(data, y, idx=idx, data_type=data_type, sample_weight=sample_weight,
                              context=self, node_id=node_id, cache=self._stump_cache())

                    info_gains.append(stump.gain_)
                    clfs.append(stump)
                except NoSplitFoundWarning:
                    continue
                except Exception as e:
                    if self.exceptions == 'raise':
                        raise e
                    _warn_ignored(e, node_id, stump)
                    continue

            if len(clfs) == 0:
                raise NoSplitFoundWarning('No splits found')

            return clfs[np.argmax(info_gains)]

        else:
            raise ValueError(f"stump_selection must be 'random' or 'best', got {self.stump_selection!r}")

    def is_split_useless(self, data: dict, idx: np.ndarray, labels: np.ndarray) -> bool:
        """
        Whether a split is useless, i.e. all the instances go to the same child.

        Parameters
        ----------
        data : dict
            Whole data set, as ``{data_type: array}``.
        idx : numpy.ndarray
            Indices of the instances in the node.
        labels : numpy.ndarray
            Result of the split on idx (1 left, 2 right).

        Returns
        -------
        useless : bool
        """
        return len(np.unique(labels)) == 1

    def _update_node_statistics(self, node: RuleTreeNode, data: dict, y: np.ndarray, idx: np.ndarray):
        """
        Statistics of a node and of its stump on the instances ``idx`` (see :meth:`update_statistics`).
        By default the ones of classification (majority class, class probabilities, log-odds): see
        RuleTreeNode.update_statistics.
        """
        node.update_statistics(data, y, idx, self, cache=self._stump_cache(), sample_weight=self._sample_weight)

    def predict(self, X: np.ndarray = None, X_ts=None, X_img=None, X_txt=None):
        """
        Predict the output of each instance: the prediction of the leaf it reaches.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features), default=None
            Tabular data.
        X_ts : numpy.ndarray of shape (n_samples, n_signals, length), default=None
            Time series.
        X_img : numpy.ndarray of shape (n_samples, height, width) or (n_samples, height, width, channels), default=None
            Images, with the channels last (e.g. RGB).
        X_txt : array-like of shape (n_samples,), default=None
            Texts.

        Returns
        -------
        y_pred : numpy.ndarray of shape (n_samples,)
            Predicted classes, values or cluster labels.
        """
        labels, _, _ = self.root.predict(self._validate_inputs(X=X, X_ts=X_ts, X_img=X_img, X_txt=X_txt),
                                         context=self, cache=getattr(self, "cache_", None))

        return labels

    def apply(self, X: np.ndarray|None = None, X_ts=None, X_img=None, X_txt=None):
        """
        Leaf reached by each instance.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features), default=None
            Tabular data.
        X_ts : numpy.ndarray of shape (n_samples, n_signals, length), default=None
            Time series.
        X_img : numpy.ndarray of shape (n_samples, height, width) or (n_samples, height, width, channels), default=None
            Images, with the channels last (e.g. RGB).
        X_txt : array-like of shape (n_samples,), default=None
            Texts.

        Returns
        -------
        leaves : numpy.ndarray of shape (n_samples,)
            Identifier (node_id) of the leaf reached by each instance.
        """
        _, leaves, _ = self.root.predict(self._validate_inputs(X=X, X_ts=X_ts, X_img=X_img, X_txt=X_txt),
                                         context=self, cache=getattr(self, "cache_", None))

        return leaves

    def update_statistics(self, X: np.ndarray|None = None, y: np.ndarray|None = None,
                          X_ts=None, X_img=None, X_txt=None, sample_weight=None):
        """
        Recompute the statistics of the nodes (predictions, probabilities, number of instances, ...) and
        of their stumps on new data, without changing the splits. For classification, ``classes_`` become
        the classes of y (e.g. to re-label the tree with a new target). A node reached by no instance
        predicts nan.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features), default=None
            Tabular data.
        y : numpy.ndarray of shape (n_samples,), default=None
            Target (None for clustering).
        X_ts : numpy.ndarray of shape (n_samples, n_signals, length), default=None
            Time series.
        X_img : numpy.ndarray of shape (n_samples, height, width) or (n_samples, height, width, channels), default=None
            Images, with the channels last (e.g. RGB).
        X_txt : array-like of shape (n_samples,), default=None
            Texts.
        sample_weight : numpy.ndarray of shape (n_samples,), default=None
            Sample weights, used by the statistics of the nodes and of the stumps; if None, every instance
            has weight 1.
        """
        y = self._check_target(y)
        data = self._validate_inputs(X=X, y=y, X_ts=X_ts, X_img=X_img, X_txt=X_txt)
        self._set_classes(y)

        with self._using_sample_weight(sample_weight):
            self._update_statistics(data, y, self.root, np.arange(self._n_samples(data)))

    def _update_statistics(self, data: dict, y: np.ndarray, node: RuleTreeNode, idx: np.ndarray):
        """Recompute the statistics of the subtree rooted at ``node`` (see :meth:`update_statistics`)."""
        if node is None:
            return

        node.classes = getattr(self, "classes_", None)

        self._update_node_statistics(node, data, y, idx)
        if node.is_leaf() or node.stump is None:
            return

        labels = node.stump.apply(data, idx, context=self, node_id=node.node_id, cache=self._stump_cache())
        idx_l = idx[labels == 1]
        idx_r = idx[labels == 2]

        self._update_statistics(data, y, node.node_l, idx_l)
        self._update_statistics(data, y, node.node_r, idx_r)

    def get_rules(self, columns_names = None):
        """
        Rules of the tree, as a nested dictionary.

        Parameters
        ----------
        columns_names : list of str, default=None
            Names of the tabular features, used in the rules instead of ``X_<index>``.

        Returns
        -------
        rules : dict
            Rule of the root: the node statistics (``node_id``, ``is_leaf``, ``prediction``, ...), the
            rule of the split (``textual_rule``, ``not_textual_rule``, ...) and the rules of the children
            in ``left_node`` and ``right_node`` (None for a leaf). See :meth:`print_rules`.
        """
        return self.root.get_rule(columns_names = columns_names)

    def make_leaf(self, node: RuleTreeNode) -> RuleTreeNode:
        """
        Hook called when a node becomes a leaf. The default implementation does nothing.

        Parameters
        ----------
        node : RuleTreeNode
            The new leaf.

        Returns
        -------
        node : RuleTreeNode
        """
        return node

    def queue_pop(self):
        """
        Pop the next node to split from the queue.

        Returns
        -------
        idx : numpy.ndarray
            Indices of the instances reaching the node.
        node : RuleTreeNode
        """
        el = heapq.heappop(self.queue)
        return el[-2:]

    def check_additional_halting_condition(self, y, curr_idx: np.ndarray):
        """
        Additional condition to stop splitting a node, defined by the subclasses (e.g. a pure node for
        classification). The default implementation never stops.

        Parameters
        ----------
        y : numpy.ndarray or None
            Target of the whole data set.
        curr_idx : numpy.ndarray
            Indices of the instances in the node.

        Returns
        -------
        halt : bool
        """
        return False

    def _post_fit_fix(self):
        """
        Hook called at the end of fit and partial_fit, e.g. to relabel the clusters. The default
        implementation does nothing.
        """

    @abstractmethod
    def prepare_node(self, y: np.ndarray|None, idx: np.ndarray, node_id: str, node: Optional[RuleTreeNode] = None) -> RuleTreeNode:
        """
        Create a node (or update ``node``) with the statistics of the instances ``idx``: prediction,
        probabilities, number of instances.

        Parameters
        ----------
        y : numpy.ndarray or None
            Target of the whole data set.
        idx : numpy.ndarray
            Indices of the instances reaching the node.
        node_id : str
            Identifier of the node: its path from the root, e.g. ``"Rlr"``.
        node : RuleTreeNode, default=None
            Existing node to update instead of creating a new one.

        Returns
        -------
        node : RuleTreeNode
        """
        pass

    def _next_tiebreaker(self) -> int:
        """
        Increasing number of the nodes pushed into the queue: among the nodes with the same priority,
        the first one pushed is split first. It is a plain int, not an itertools.count, so that the
        tree can be copied and pickled (itertools.count cannot be since Python 3.14).
        """
        self.tiebreaker += 1
        return self.tiebreaker

    def queue_push(self, node: RuleTreeNode, idx: np.ndarray):
        """
        Push a node to split into the queue: the priority defines the order in which the tree grows. By
        default, the shallowest nodes first (breadth-first growth).

        Parameters
        ----------
        node : RuleTreeNode
            The node.
        idx : numpy.ndarray
            Indices of the instances reaching the node.
        """
        heapq.heappush(self.queue, (len(node.node_id), self._next_tiebreaker(), idx, node))

    @abstractmethod
    def _get_stumps_task(self) -> str:
        """
        Task of the stumps of the tree: the tree accepts only base stumps with this task.

        Returns
        -------
        task : str
            MODEL_TYPE_CLF or MODEL_TYPE_REG.
        """

    def _node_value(self, node: RuleTreeNode):
        """The value of a node decomposed by local_interpretation: by default its prediction."""
        return node.prediction

    def local_interpretation(self, X, joint_contribution=False):
        """
        Contribution of each feature to the predictions, as in treeinterpreter: the value of an instance
        (its prediction, or its class probabilities for classification) is the value of the root (bias)
        plus, for each split along its path, the change of value attributed to the feature of the split.

        Parameters
        ----------
        X : numpy.ndarray of shape (n_samples, n_features)
            Tabular data, split by stumps whose ``feature_original`` is a column.
        joint_contribution : bool, default=False
            If True, the change of value of each split is given to the set of the features used so far
            along the path.

        Returns
        -------
        prediction : numpy.ndarray of shape (n_samples,) or (n_samples, n_classes)
            Value of the leaf of each instance.
        bias : numpy.ndarray of shape (n_samples,) or (n_samples, n_classes)
            Value of the root.
        contributions : numpy.ndarray of shape (n_samples, n_features[, n_classes]) or list of dict
            Contribution of each feature, or, with joint_contribution, a dictionary (tuple of features ->
            contribution) for each instance.
        """
        bias = np.asarray(self._node_value(self.root), dtype=float)
        leaves = self.apply(X)
        by_leaf = {}  # leaf -> its value and the contributions along its path
        for leaf_id in np.unique(leaves):
            path = [self.get_node_by_id(leaf_id[:end]) for end in range(1, len(leaf_id) + 1)]  # from the root
            contributions = {} if joint_contribution else np.zeros((X.shape[1],) + bias.shape)
            features = set()
            for parent, child in zip(path, path[1:]):
                change = np.asarray(self._node_value(child), dtype=float) - np.asarray(self._node_value(parent))
                feature = parent.stump.feature_original
                if joint_contribution:
                    features.add(feature)
                    key = tuple(sorted(features))
                    contributions[key] = contributions.get(key, 0) + change
                else:
                    contributions[feature] += change
            by_leaf[leaf_id] = (np.asarray(self._node_value(path[-1]), dtype=float), contributions)

        prediction = np.array([by_leaf[leaf][0] for leaf in leaves])
        contributions = [dict(by_leaf[leaf][1]) for leaf in leaves] if joint_contribution \
            else np.array([by_leaf[leaf][1] for leaf in leaves])
        return prediction, np.tile(bias, (len(leaves),) + (1,) * bias.ndim), contributions

    @classmethod
    def print_rules(cls, rules: dict, digits=2, indent: int = 0, ):
        """
        Print rules as an indented list of conditions and outputs.

        Parameters
        ----------
        rules : dict
            Rules returned by :meth:`get_rules`.
        digits : int, default=2
            Number of decimals of the numerical outputs.
        indent : int, default=0
            Indentation level of the root.
        """
        cls._print_rules(rules, digits, "|   " * indent)

    @classmethod
    def _print_rules(cls, rules: dict, digits: int, prefix: str):
        """Print the rules of a subtree; the bars of ``prefix`` continue the branches still open above it."""
        if rules["is_leaf"]:
            pred = rules['prediction']
            print(f"{prefix} output: "
                  f"{pred if type(pred) in [np.str_, np.bytes_, str] else np.round(pred, digits)}")
        else:
            print(f"{prefix}|--- {rules['textual_rule']}")
            cls._print_rules(rules['left_node'], digits, prefix + "|   ")
            print(f"{prefix}|--- {rules['not_textual_rule']}")
            cls._print_rules(rules['right_node'], digits, prefix + "    ")

    def to_dict(self, filename=None):
        """
        Dictionary representation of the fitted tree, from which :meth:`from_dict` rebuilds it.

        Parameters
        ----------
        filename : str or path-like, default=None
            If given, the dictionary is also saved to this file as JSON.

        Returns
        -------
        dictionary : dict
            JSON-friendly dictionary with the class of the tree, its parameters (``args``, base stumps
            included), the classes for classification trees and the nodes. The values may be NumPy
            scalars: to write it with ``json``, use ``cls=RuleTree.utils.data_utils.json_numpy_encoder``
            (as done with ``filename``). See :doc:`/guides/saving`.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the tree is not fitted.
        """
        if self.root is None:
            raise NotFittedError(f"This {self.__class__.__name__} is not fitted: call fit before to_dict.")

        node_list = [self.root]

        # constructor parameters of the concrete class, so that from_dict can call its __init__
        args = {k: v for k, v in self.get_params(deep=False).items() if k != "base_stumps"}
        args["base_stumps"] = [
            (p, stump.node_to_dict(), data_types) for p, stump, data_types in self._parse_base_stumps()
        ]

        dictionary = {
            "tree_type": self.__class__.__module__,
            "tree_class": self.__class__.__name__,
            "args": args,
            "nodes": [],
        }
        if hasattr(self, "classes_"):
            dictionary["classes_"] = np.array(self.classes_).tolist()
            dictionary["n_classes_"] = self.n_classes_

        while len(node_list) > 0:
            node = node_list.pop()
            dictionary["nodes"].append(node.node_to_dict(classes=getattr(self, "classes_", None)))
            if not node.is_leaf():
                node_list += [node.node_l, node.node_r]

        if filename is not None:
            with open(filename, 'w') as f:
                json.dump(dictionary, f, cls=json_numpy_encoder)

        return dictionary

    @classmethod
    def from_dict(cls, filename):
        """
        Rebuild a tree from a dictionary created by :meth:`to_dict`.

        Parameters
        ----------
        filename : dict, str or path-like
            The dictionary, or the JSON file where it is saved.

        Returns
        -------
        tree : RuleTree
            The tree, of the class it had when saved.
        """
        if not isinstance(filename, dict):
            with open(filename, 'r') as f:
                dictionary = json.load(f)
        else:
            dictionary = filename

        tree_class = getattr(importlib.import_module(dictionary['tree_type']), dictionary['tree_class'])
        args = dictionary['args'] | {'base_stumps': [
            (p, stump_class(stump_dict).dict_to_node(stump_dict), data_types)
            for p, stump_dict, data_types in dictionary['args']['base_stumps']
        ]}

        tree = tree_class(**args)
        if 'classes_' in dictionary:
            tree.classes_ = np.array(dictionary['classes_'])
            tree.n_classes_ = dictionary['n_classes_']

        classes = getattr(tree, "classes_", None)
        nodes = {node["node_id"]: RuleTreeNode.dict_to_node(node, classes=classes) for node in dictionary['nodes']}

        for node_instance, node_info in zip(nodes.values(), dictionary['nodes']):
            if not node_info["is_leaf"]:
                node_instance.node_l = nodes[node_info["left_node"]]
                node_instance.node_r = nodes[node_info["right_node"]]
                nodes[node_info["left_node"]].parent = node_instance
                nodes[node_info["right_node"]].parent = node_instance

        tree.root = nodes['R']

        return tree

    def export_graphviz(self, *, columns_names=None, class_names=None, scaler=None, float_precision=3,
                        max_depth=None, node_ids=True, samples=True, filled=True, colors=None, wrap=None,
                        show_media=False, filename: Optional[str] = None):
        """
        Graphviz graph of the tree (requires graphviz and matplotlib), with the same boxes as
        ``plot_tree``: the id, rule and number of instances of each node, the leaves colored by
        prediction, the arrows ``true`` (to the left child) and ``false``, and the media of the splits,
        e.g. the shapelets, drawn into PNG files of a temporary directory.

        Parameters
        ----------
        columns_names : list of str, default=None
            Names of the tabular features.
        class_names : list of str, default=None
            Names of the classes, in the order of ``classes_`` (classification trees).
        scaler : TransformerMixin, default=None
            Scaler used to preprocess the data: the thresholds are shown in the original scale.
        float_precision : int or None, default=3
            Number of decimals of the thresholds and of the predicted values. If None, they are not
            rounded.
        max_depth : int, default=None
            Maximum depth drawn: the subtrees below are shown as ``(...)``. If None, the whole tree.
        node_ids : bool, default=True
            Whether to show the id of each node.
        samples : bool, default=True
            Whether to show the number of training instances of each node.
        filled : bool, default=True
            Whether to color the leaves by class, cluster or predicted value.
        colors : dict, default=None
            Colors replacing the ones of ``RuleTree.utils.plotting.DEFAULT_COLORS``, as in ``plot_tree``.
        wrap : int, default=None
            Maximum number of characters per line of a rule, as in ``plot_tree``. If None, one line per
            rule.
        show_media : bool, default=False
            Whether to draw the training instances used by the splits, e.g. the pivots, as in
            ``plot_tree``. The shapelets are always drawn.
        filename : str, default=None
            If given, the graph is also rendered to this file (it requires the Graphviz programs).

        Returns
        -------
        graph : graphviz.Digraph
            The graph: ``graph.source`` is its DOT source, and ``graph.render`` draws it.

        Examples
        --------
        >>> from sklearn.datasets import load_iris
        >>> from RuleTree import RuleTreeClassifier
        >>> iris = load_iris()
        >>> model = RuleTreeClassifier(max_depth=2, random_state=0).fit(iris.data, iris.target)
        >>> graph = model.export_graphviz(columns_names=iris.feature_names,
        ...                               class_names=list(iris.target_names))  # doctest: +SKIP
        >>> graph.render("iris_tree", format="png")  # doctest: +SKIP
        """
        from RuleTree.utils.plotting import export_graphviz

        graph = export_graphviz(self.root, columns_names=columns_names, class_names=class_names, scaler=scaler,
                                float_precision=float_precision, max_depth=max_depth, node_ids=node_ids,
                                samples=samples, filled=filled, colors=colors, wrap=wrap, show_media=show_media)
        if filename is not None:
            graph.render(filename=filename)
        return graph

    def plot_tree(self, ax=None, *, columns_names=None, class_names=None, scaler=None, float_precision=3,
                  max_depth=None, node_ids=True, samples=True, filled=True, fontsize=None, colors=None,
                  wrap=None, show_media=False):
        """
        Draw the tree with matplotlib, as ``sklearn.tree.plot_tree`` (requires matplotlib).

        Each internal node shows its id, its rule (for the shapelet and proximity stumps, also the
        shapelets; with ``show_media``, the training instances it uses, e.g. its pivots) and its
        number of training instances; each leaf its prediction. The left child of a node (arrow "true")
        gets the instances for which the rule is true. Unlike ``export_graphviz``, it needs neither the
        Graphviz programs nor files: the drawing is a matplotlib figure, shown in notebooks and saved
        with ``savefig``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, default=None
            Axes to draw on. If None, a new figure, sized on the number of leaves and the depth.
        columns_names : list of str, default=None
            Names of the tabular features.
        class_names : list of str, default=None
            Names of the classes, in the order of ``classes_`` (classification trees).
        scaler : TransformerMixin, default=None
            Scaler used to preprocess the data: the thresholds are shown in the original scale.
        float_precision : int or None, default=3
            Number of decimals of the thresholds and of the predicted values. If None, they are not
            rounded.
        max_depth : int, default=None
            Maximum depth drawn: the subtrees below are shown as ``(...)``. If None, the whole tree.
        node_ids : bool, default=True
            Whether to show the id of each node.
        samples : bool, default=True
            Whether to show the number of training instances of each node.
        filled : bool, default=True
            Whether to color the leaves by class, cluster or predicted value.
        fontsize : float, default=None
            Size of the text. If None, the largest size with which the boxes do not overlap.
        colors : dict, default=None
            Colors replacing the ones of ``RuleTree.utils.plotting.DEFAULT_COLORS`` (e.g. for a dark
            background): ``text``, ``split``, ``split_edge``, ``leaf``, ``leaf_edge``, ``edge``,
            ``classes`` (a list) and ``values`` (a colormap).
        wrap : int, default=None
            Maximum number of characters per line: longer rules are split before their comparison
            operator, then between words, so that the boxes of trees with long feature names are
            narrower. If None, one line per rule.
        show_media : bool, default=False
            Whether to draw the training instances used by the splits, as given to ``fit``: the pivots of
            the pivot stumps on time series, images and texts, below the rule or, for the proximity pivot
            stumps, on the arrows of the children (the first pivot on the left arrow, the one of the
            instances closer to it). They are saved in the stumps, so a loaded tree draws them too. The
            shapelets are always drawn.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axes of the drawing. The box of each node is a text of ``ax.texts`` whose gid is the
            id of the node.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> from sklearn.datasets import load_iris
        >>> from RuleTree import RuleTreeClassifier
        >>> iris = load_iris()
        >>> model = RuleTreeClassifier(max_depth=2, random_state=0).fit(iris.data, iris.target)
        >>> ax = model.plot_tree(columns_names=iris.feature_names, class_names=list(iris.target_names))
        >>> [text.get_text().split("\\n")[1] for text in ax.texts if text.get_gid() in ("R", "Rl")]
        ['petal width (cm) <= 0.8', 'class = setosa']
        """
        from RuleTree.utils.plotting import plot_tree

        return plot_tree(self.root, ax, columns_names=columns_names, class_names=class_names, scaler=scaler,
                         float_precision=float_precision, max_depth=max_depth, node_ids=node_ids, samples=samples,
                         filled=filled, fontsize=fontsize, colors=colors, wrap=wrap, show_media=show_media)

    def get_predicates(self):
        """
        Internal nodes (the ones with a split) in depth-first order.

        Returns
        -------
        predicates : dict
            Node id -> RuleTreeNode.
        """
        return self.root.get_predicates()

    def get_node_by_id(self, node_id):
        """
        Node with the given identifier.

        Parameters
        ----------
        node_id : str
            Identifier of the node: its path from the root, e.g. ``"Rlr"``.

        Returns
        -------
        node : RuleTreeNode or None
            The node, or None if not in the tree.
        """
        return self.root.get_node_by_id(node_id)

    def get_leaf_nodes(self):
        """
        Leaves of the tree.

        Returns
        -------
        leaves : dict
            Node id -> RuleTreeNode.
        """
        return self.root.get_leaf_nodes()


def _warn_ignored(error: Exception, node_id, stump=None):
    """Warn about an error of a stump ignored because of exceptions='ignore'."""
    where = f"node {node_id!r}" + ("" if stump is None else f", stump {stump.__class__.__name__}")
    warnings.warn(f"Error ignored ({where}): {type(error).__name__}: {error}", RuntimeWarning, stacklevel=3)

Extending the library
=====================

New kinds of splits are added to RuleTree by writing new stumps. This guide shows how a stump is
made, and how to write its two components, the *transformer* and the *splitter*, with the
interfaces of :mod:`RuleTree.base`.


How a stump is made
-------------------

A tree is built node by node: at each node, it fits a stump on the instances of the node, and the
stump sends each instance to the left or to the right child. Most stumps of the library are a
:class:`~RuleTree.stumps.Stump.Stump`, the composition of two components:

- a **transformer**
  (:class:`~RuleTree.base.RuleTreeBaseTransformer.RuleTreeBaseTransformer`) turns the data of one
  type (tabular data, time series, images, ...) into a feature matrix: the columns of the data, the
  distances from some pivots, the distances from some shapelets, ...;
- a **splitter** (:class:`~RuleTree.base.RuleTreeBaseSplitter.RuleTreeBaseSplitter`) finds the best
  split of that matrix: a threshold on a numerical feature (``x <= threshold`` goes left) or a
  value of a categorical feature (``x == value`` goes left).

.. themed-figure:: /_static/figures/stump_components.svg
   :alt: The data go through the transformer, which gives a feature matrix, then through the splitter,
         which sends each instance to the left or to the right child.
   :width: 100%

   A :class:`~RuleTree.stumps.Stump.Stump`. ``fit`` fits the transformer on the data of one type and
   the splitter on the feature matrix of the instances of the node; then ``select`` lets the
   transformer keep only what the chosen feature needs (e.g. one pivot).

The two are independent, so any transformer can be combined with any splitter:

.. code-block:: python

   from RuleTree import RuleTreeClassifier, RuleTreeRegressor
   from RuleTree.stumps.Stump import Stump
   from RuleTree.stumps.splitters import ClassificationSplitter, RegressionSplitter
   from RuleTree.stumps.transformers import MatrixTransformer

   decision_tree_stump = Stump(MatrixTransformer(), ClassificationSplitter(criterion="gini"))

The library provides these components:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Transformer
     - Features
   * - :class:`~RuleTree.stumps.transformers.MatrixTransformer`
     - the columns of the data (time series and images are flattened)
   * - :class:`~RuleTree.stumps.transformers.PivotTransformer`
     - the distances from the pivots of the node
   * - :class:`~RuleTree.stumps.transformers.PartialPivotTransformer`
     - the distances from partial pivots, restricted to a few features
   * - :class:`~RuleTree.stumps.transformers.ShapeletTransformer`
     - the distances from shapelets
   * - :class:`~RuleTree.stumps.transformers.HouseholderTransformer`,
       :class:`~RuleTree.stumps.transformers.BivariateTransformer`
     - linear combinations of a few features (oblique directions); both derive from
       :class:`~RuleTree.stumps.transformers.ObliqueTransformer`
   * - :class:`~RuleTree.stumps.transformers.ProximityTransformer`,
       :class:`~RuleTree.stumps.transformers.PartialProximityTransformer`
     - for each pair of shapelets (partial pivots), whether the instance is closer to the second one
   * - :class:`~RuleTree.stumps.transformers.ProximityPivotTransformer`
     - for each pair of pivots, whether the instance is closer to the second one
   * - :class:`~RuleTree.stumps.transformers.TextTransformer`
     - the weights of the words of texts: TF-IDF, counts or frequencies
   * - :class:`~RuleTree.stumps.transformers.TransformerPipeline`
     - transformers applied one after the other, e.g. oblique directions on the weights of words
   * - :class:`~RuleTree.stumps.transformers.ObliquePivotTransformer`
     - linear combinations of the distances from the pivots of the node
   * - **Splitter**
     - **Split**
   * - :class:`~RuleTree.stumps.splitters.ClassificationSplitter`,
       :class:`~RuleTree.stumps.splitters.RegressionSplitter`
     - the split of a scikit-learn decision tree of depth 1
   * - :class:`~RuleTree.stumps.splitters.XGBoostSplitter`
     - the split with the highest XGBoost gain
   * - :class:`~RuleTree.stumps.splitters.FairSplitter`
     - the best split whose children are fair with respect to some sensitive features
   * - :class:`~RuleTree.stumps.splitters.FlatMatrixClassificationSplitter`,
       :class:`~RuleTree.stumps.splitters.FlatMatrixRegressionSplitter`
     - the best split among all the candidates evaluated together, with a gain that can be replaced

A new stump therefore needs only the component that is new: a transformer, to split on new
features; a splitter, to choose the splits in a new way.


A stump on texts
----------------

A transformer and a splitter are enough to split on a new data type. With
:class:`~RuleTree.stumps.transformers.TextTransformer`, which turns texts into the weights of their
words (by default the TF-IDF weights of scikit-learn's ``TfidfVectorizer``), and the splitter of the
decision trees, each split is a threshold on the weight of a word; the texts are given to the tree as
``X_txt``:

.. code-block:: python

   import numpy as np

   from RuleTree.stumps.transformers import TextTransformer

   texts = np.array(["the team scored a goal", "a late goal in the final", "the goal of the season",
                     "the chef baked bread", "bread with garlic and oil", "warm bread for the soup"])
   labels = np.array(["sport", "sport", "sport", "cooking", "cooking", "cooking"])

   tfidf_stump = Stump(TextTransformer(stop_words="english"), ClassificationSplitter())
   model = RuleTreeClassifier(max_depth=1, random_state=0, base_stumps=tfidf_stump).fit(X_txt=texts, y=labels)

   print(model.root.stump.get_rule()["textual_rule"])
   print(model.predict(X_txt=np.array(["a goal in the last minute", "bread and butter"])))

.. code-block:: text
   :caption: Output

   goal <= 0.22
   ['sport' 'cooking']

The vocabulary is learned once, on all the texts given to the tree, and saved with the tree. The
parameters of ``TextTransformer`` (``max_features``, ``ngram_range``, ``stop_words``, ...) are the ones
of ``TfidfVectorizer``.

``weighting`` chooses the weight of a word in a text: ``"tfidf"`` (the default), ``"count"``, the
number of its occurrences, or ``"frequency"``, the occurrences divided by the number of words of the
text. In a split on one word the inverse document frequency does not change the split (it multiplies
all the values of the word by the same number), so the TF-IDF weight differs from the count only by
its normalization over the words of the text, which ``"frequency"`` does too. The TF-IDF weights of a
text are normalized over the whole vocabulary, which each split must save; a count or a frequency needs
only its word, the only one saved:

.. code-block:: python

   for weighting in ("count", "frequency"):
       stump = Stump(TextTransformer(weighting=weighting, stop_words="english"), ClassificationSplitter())
       model = RuleTreeClassifier(max_depth=1, random_state=0, base_stumps=stump).fit(X_txt=texts, y=labels)
       print(model.root.stump.get_rule()["textual_rule"], model.root.stump.transformer_.get_state())

.. code-block:: text
   :caption: Output

   count(goal) <= 0.5 {'vocabulary': ['goal']}
   freq(goal) <= 0.167 {'vocabulary': ['goal']}

The vocabulary and the inverse document frequencies are learned on all the texts given to the tree
(``fit_on="all"``, the default) or on the texts of each node (``fit_on="node"``): then the vocabulary
of a node has the most frequent words of its texts, and a node can split on a word that is not among
the most frequent ones of the whole data set. The counts of all the words in all the texts are computed
once and cached in the tree; the vocabulary of each node is derived from them, as scikit-learn would
learn it on the texts of the node alone. Here with at most two words per vocabulary:

.. code-block:: python

   texts3 = np.concatenate([texts, ["the vote in parliament", "a new law on the vote", "the minister and the vote"]])
   labels3 = np.concatenate([labels, ["politics"] * 3])

   for fit_on in ("all", "node"):
       stump = Stump(TextTransformer(weighting="count", stop_words="english", max_features=2, fit_on=fit_on),
                     ClassificationSplitter())
       model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=stump).fit(X_txt=texts3, y=labels3)
       print(fit_on, [node.stump.get_rule()["textual_rule"] for node in model.get_predicates().values()])

.. code-block:: text
   :caption: Output

   all ['count(goal) <= 0.5', 'count(bread) <= 0.5']
   node ['count(goal) <= 0.5', 'count(vote) <= 0.5']

With ``fit_on="all"`` the vocabulary of the tree is *goal* and *bread*; with ``fit_on="node"`` the
texts not about sport have their own vocabulary, *bread* and *vote*, and the split on *vote* separates
politics from cooking. Each node saves its own vocabulary (with counts and frequencies, only the word of
the split).

Transformers can also be chained with
:class:`~RuleTree.stumps.transformers.TransformerPipeline`: each step transforms the feature matrix of
the previous one. With an oblique transformer after ``TextTransformer``, a split is a linear combination
of the weights of a few words; each split keeps, and saves, only the words of its combination (with
``"tfidf"``, the whole vocabulary, as above). The steps before the last are the same in every node:
they are fitted once, on all the instances. The Householder directions come from the principal
component of the node, without the labels: with few texts they separate the training set but may not
generalize, as any split on so few instances.

.. code-block:: python

   from RuleTree.stumps.transformers import HouseholderTransformer, TransformerPipeline

   pipeline = TransformerPipeline([TextTransformer(weighting="count", stop_words="english"),
                                   HouseholderTransformer(random_state=0)])
   model = RuleTreeClassifier(max_depth=1, random_state=0,
                              base_stumps=Stump(pipeline, ClassificationSplitter())).fit(X_txt=texts, y=labels)

   print(model.root.stump.get_rule()["textual_rule"])
   print(model.root.stump.transformer_.get_state()["steps"][0])
   print(model.predict(X_txt=np.array(["a goal in the last minute", "bread and butter"])))

.. code-block:: text
   :caption: Output

   0.553 * count(bread) + 0.803 * count(goal) <= 0.678
   {'vocabulary': ['bread', 'goal']}
   ['sport' 'cooking']

The steps after the first take feature matrices (tabular data); the rules name the features as the
steps do (``RuleTreeBaseTransformer.describe``). A step can keep only the columns used by the next one
by defining ``used_inputs``, ``keep_outputs`` and ``renumber_inputs`` (see
:class:`~RuleTree.base.RuleTreeBaseTransformer.RuleTreeBaseTransformer`).


A transformer without fitted state
----------------------------------

The simplest transformer computes the features from each instance alone: it defines only
``transform``. This one summarizes each time series with four statistics:

.. code-block:: python

   import numpy as np

   from RuleTree.base.RuleTreeBaseTransformer import RuleTreeBaseTransformer
   from RuleTree.utils.define import DATA_TYPE_TS


   class SummaryTransformer(RuleTreeBaseTransformer):
       """Summary statistics of each time series."""

       supported_data_types = (DATA_TYPE_TS,)
       statistics = {"mean": np.mean, "std": np.std, "min": np.min, "max": np.max}

       def transform(self, X, context=None, node_id=None, cache=None):
           return np.column_stack([f(X[:, 0, :], axis=1) for f in self.statistics.values()])

       def feature_id(self, feature):
           return list(self.statistics)[feature]

- ``supported_data_types`` lists the data types the transformer accepts (by default, only tabular
  data); the stump supports the same types. Here ``X`` has shape (n_samples, n_signals, length).
- ``transform`` returns a 2D feature matrix. The numerical and categorical columns are inferred
  from it.
- ``feature_id`` (optional) gives the identifier of a column in the rules: an integer ``i`` is
  shown as ``X_i``, a string as it is.

Combined with a splitter, the transformer is a stump that any tree can use. The time series of
the example belong to two classes with different levels:

.. code-block:: python

   rng = np.random.default_rng(0)
   y_ts = rng.integers(0, 2, size=100)
   X_ts = rng.normal(scale=0.5, size=(100, 1, 30)) + 2 * y_ts[:, None, None]

   model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=Stump(SummaryTransformer(), ClassificationSplitter()))
   model.fit(X_ts=X_ts, y=y_ts)

   model.print_rules(model.get_rules())

.. code-block:: text
   :caption: Output

   |--- max <= 2.099
   |    output: 0
   |--- max > 2.099
        output: 1


A transformer with fitted state
-------------------------------

A transformer that learns something from the data (pivots, shapelets, ...) also defines ``fit``.
This one draws random projections of the tabular data at each node:

.. code-block:: python

   class RandomProjectionTransformer(RuleTreeBaseTransformer):
       """Random projections of the tabular data, drawn at each node."""

       def __init__(self, n_projections=10, random_state=None):
           self.n_projections = n_projections
           self.random_state = random_state

       def fit(self, X, y, idx=None, data_type=None, sample_weight=None, *, context, node_id, cache):
           rng = np.random.default_rng(self.random_state)
           self.directions_ = rng.normal(size=(X.shape[1], self.n_projections))
           self.numerical_, self.categorical_ = list(range(self.n_projections)), []
           return self

       def transform(self, X, context=None, node_id=None, cache=None):
           return X @ self.directions_

       def select(self, feature):
           self.directions_ = self.directions_[:, [feature]]
           return 0

       def feature_id(self, feature):
           return "projection(" + ", ".join(f"{w:.2f}" for w in self.directions_[:, feature]) + ")"

       def get_state(self):
           return {"directions": self.directions_.tolist()}

       def set_state(self, state):
           self.directions_ = np.array(state["directions"])
           return self

- The parameters are the arguments of ``__init__``, stored with the same names, as in any
  scikit-learn estimator. A ``random_state`` parameter left to None receives the one of the tree.
- ``fit`` receives the data of all the instances (``X``, ``y``) and the indices of the instances
  in the node (``idx``, None for all of them); it sets ``numerical_`` and ``categorical_``, the
  indices of the numerical and categorical columns of the feature matrix. ``context`` and
  ``node_id`` are the tree and the node being split (see `Using the tree and the node`_), and
  ``cache`` is the cache of the tree: every ``fit`` requires the three, as keyword arguments, also
  when it does not use them (outside a tree they are None). Values that are the same for every
  node (e.g. the distances between all the instances) can be computed once and stored in the
  cache; the component decides how: the ones of the library use ``self._get_cache(cache)``, a
  dictionary shared by the transformers of the same class with the same hyperparameters (see
  :doc:`lifecycle`).
- ``transform`` also accepts ``context``, ``node_id`` and ``cache``, optional: the tree passes
  them when it predicts.
- ``select`` (optional) is called after the splitter has chosen a column: the transformer keeps
  only what that column needs and returns its new index. Here, a single projection is kept.
  A transformer whose ``select`` changes the feature matrix in other ways sets
  ``refit_after_select = True``, so that the splitter is fitted again on the new matrix.
- ``get_state`` and ``set_state`` save and restore the fitted state, as a JSON-friendly
  dictionary, when the tree is saved (see :doc:`saving`).

.. code-block:: python

   from sklearn.datasets import load_diabetes

   X, y = load_diabetes(return_X_y=True)
   model = RuleTreeRegressor(max_depth=2, random_state=0,
                             base_stumps=Stump(RandomProjectionTransformer(n_projections=5), RegressionSplitter()))
   model.fit(X, y)

   print(model.root.stump.get_rule(float_precision=2)["textual_rule"])

.. code-block:: text
   :caption: Output

   projection(0.13, 0.36, -0.62, -0.73, -0.13, 0.09, -1.01, 0.36, -1.26, -0.31) <= -0.05


A splitter defined by a gain
----------------------------

The simplest splitter derives from
:class:`~RuleTree.base.RuleTreeBaseGainSplitter.RuleTreeBaseGainSplitter`: it defines its task
(classification or regression) and the gain of a split, and the base class tests every candidate
split (the thresholds between consecutive values of each numerical feature, the values of each
categorical feature) and keeps the one with the highest gain. This one minimizes the number of
errors of the majority classes of the two children:

.. code-block:: python

   from RuleTree.base.RuleTreeBaseGainSplitter import RuleTreeBaseGainSplitter
   from RuleTree.utils.define import MODEL_TYPE_CLF


   class MisclassificationSplitter(RuleTreeBaseGainSplitter):
       """Split minimizing the number of errors of the majority classes of the two sides."""

       task = MODEL_TYPE_CLF

       def __init__(self, min_samples_leaf=1):
           self.min_samples_leaf = min_samples_leaf

       def gain(self, y, left, sample_weight=None):
           def errors(labels):
               return len(labels) - np.unique(labels, return_counts=True)[1].max()

           return errors(y) - errors(y[left]) - errors(y[~left])

``left`` is the boolean mask of the instances that go to the left child. ``min_samples_leaf``,
the minimum number of instances on each side, is used by the base class. The search is
exhaustive, so this interface is meant for experiments on small data sets.

.. code-block:: python

   from sklearn.datasets import load_iris

   iris = load_iris()
   model = RuleTreeClassifier(max_depth=2, random_state=0, base_stumps=Stump(MatrixTransformer(), MisclassificationSplitter()))
   model.fit(iris.data, iris.target)

   print(model.get_rules()["textual_rule"])
   print("accuracy:", round(model.score(iris.data, iris.target), 3))

.. code-block:: text
   :caption: Output

   X_2 <= 2.45
   accuracy: 0.96


A penalized gain
----------------

:class:`~RuleTree.stumps.splitters.FlatMatrixClassificationSplitter` and
:class:`~RuleTree.stumps.splitters.FlatMatrixRegressionSplitter` take a ``gain_function``, called once
per node with all the candidate splits: the impurities and weights of their children, the data of the
node and the conditions of the splits. It returns one gain per candidate; -inf or nan discards a
candidate. The impurity criterion stays fixed: only the choice of the split changes.
:func:`~RuleTree.stumps.splitters.candidate_mask` builds the mask of the candidates, for the functions
that need it: it takes one byte per instance and candidate, so the functions that do not need it save
that memory. This one prefers the splits with children of similar size:

.. code-block:: python

   from RuleTree.stumps.splitters import FlatMatrixClassificationSplitter, candidate_mask, information_gain


   def balanced_gain(impurity, impurity_left, impurity_right, weight_left, weight_right, X, y, features,
                     thresholds, is_categorical, sample_weight=None):
       left_fraction = candidate_mask(X, features, thresholds, is_categorical).mean(axis=0)
       gains = information_gain(impurity, impurity_left, impurity_right, weight_left, weight_right)
       return gains - abs(left_fraction - 0.5)


   model = RuleTreeClassifier(max_depth=1, random_state=0,
                              base_stumps=Stump(MatrixTransformer(), FlatMatrixClassificationSplitter(gain_function=balanced_gain)))
   model.fit(iris.data, iris.target)

   print(model.get_rules()["textual_rule"])

.. code-block:: text
   :caption: Output

   X_2 <= 4.35

To save the tree with :meth:`~RuleTree.tree.RuleTree.RuleTree.to_dict`, the function must be importable
from its module: a lambda raises a ``ValueError``. :doc:`flat_matrix` explains how these splitters
work.


A splitter from scratch
-----------------------

A splitter can also derive directly from
:class:`~RuleTree.base.RuleTreeBaseSplitter.RuleTreeBaseSplitter` and implement ``fit``, which
sets the attributes of the split: ``feature_`` (the column), ``threshold_`` (the threshold or the
categorical value), ``is_categorical_``, ``gain_`` (used to compare stumps with
``stump_selection="best"``) and ``impurity_`` (the impurity of the node and of the two children,
or None). When no split is possible, ``fit`` raises
:class:`~RuleTree.exceptions.NoSplitFoundWarning`, and the node becomes a leaf. As for the
transformers, ``fit`` requires ``context`` and ``node_id``. ``apply`` and the saving of the
split are inherited. This regression splitter splits each feature at its median and
keeps the one that reduces the variance most:

.. code-block:: python

   from RuleTree.base.RuleTreeBaseSplitter import RuleTreeBaseSplitter
   from RuleTree.exceptions import NoSplitFoundWarning
   from RuleTree.utils.define import MODEL_TYPE_REG


   class MedianSplitter(RuleTreeBaseSplitter):
       """Split at the median of the feature that reduces the variance most."""

       task = MODEL_TYPE_REG

       def fit(self, X, y, numerical, categorical, sample_weight=None, check_input=True, *, context,
               node_id, cache, X_original=None):
           self.feature_, self.gain_ = None, -np.inf
           for feature in numerical:
               threshold = float(np.median(X[:, feature]))
               left = X[:, feature] <= threshold
               if left.all() or not left.any():
                   continue
               gain = len(y) * y.var() - left.sum() * y[left].var() - (~left).sum() * y[~left].var()
               if gain > self.gain_:
                   self.feature_, self.threshold_, self.gain_ = feature, threshold, gain

           if self.feature_ is None:
               raise NoSplitFoundWarning("No feature has two distinct sides")
           self.is_categorical_, self.impurity_ = False, None
           return self

.. code-block:: python

   model = RuleTreeRegressor(max_depth=2, random_state=0, base_stumps=Stump(MatrixTransformer(), MedianSplitter()))
   model.fit(X, y)

   model.print_rules(model.get_rules())

.. code-block:: text
   :caption: Output

   |--- X_8 <= -0.002
   |   |--- X_2 <= -0.026
   |   |    output: 94.49
   |   |--- X_2 > -0.026
   |        output: 128.22
   |--- X_8 > -0.002
       |--- X_2 <= 0.012
       |    output: 161.88
       |--- X_2 > 0.012
            output: 224.38

Besides the feature matrix of the transformer, the stump passes to ``fit`` the data of the node before
the transformer, as the keyword argument ``X_original`` (None when the splitter is used on its own): a
splitter that does not need it just accepts it.
:class:`~RuleTree.stumps.splitters.FairSplitter` uses it to read the sensitive attribute whatever the
transformer.


A stump with its own name and parameters
----------------------------------------

``Stump(transformer, splitter)`` is enough to use a new combination. To offer it as a stump of its
own, with its own parameters (like the stumps of the library), subclass
:class:`~RuleTree.stumps.Stump.Stump` and build the two components from the parameters:

.. code-block:: python

   class SummaryStumpClassifier(Stump):
       """Summary statistics of the time series, split as in a decision tree."""

       def __init__(self, criterion="gini", min_samples_leaf=1, random_state=None):
           self.criterion = criterion
           self.min_samples_leaf = min_samples_leaf
           self.random_state = random_state

       def _make_transformer(self):
           return SummaryTransformer()

       def _make_splitter(self):
           return ClassificationSplitter(criterion=self.criterion, min_samples_leaf=self.min_samples_leaf,
                                         random_state=self.random_state)


   model = RuleTreeClassifier(max_depth=2, random_state=0, stump_selection="best",
                              base_stumps=[SummaryStumpClassifier(criterion="entropy"),
                                           Stump(MatrixTransformer(), ClassificationSplitter())])
   model.fit(X_ts=X_ts, y=y_ts)

   for node_id, node in model.get_predicates().items():
       print(node_id, type(node.stump).__name__, node.stump.get_rule()["textual_rule"])

.. code-block:: text
   :caption: Output

   R SummaryStumpClassifier max <= 2.099

The splitters of the library choose at random among splits with the same gain: a ``random_state``
parameter, passed to the splitter, makes the stump reproducible, and lets the tree give it its own
``random_state`` when it is None.

The fitted transformer and splitter of a stump are in ``stump.transformer_`` and
``stump.splitter_``. The stump, the transformer and the splitter all receive the cache of the
tree; the components of the library keep their values under their ``cache_namespace()``, so that
the transformers of the same class with the same hyperparameters share them, also when they
belong to different stumps.

The rule of a split is written by ``get_rule``, with the feature named by ``feature_id`` of the
transformer. A stump with a rule of its own (e.g. ``P_<i> <= t`` for the pivots) overrides
``get_rule``. What a node shows in the drawings, ``plot_tree`` and ``export_graphviz``, comes from
``get_plot_rule`` of the stump (by default, the text of the rule). A stump that draws something in
its node overrides it, returning its *media*: values saved in the stump, ``media_values``, drawn as ``media_kind``
(``"series"``, ``"image"`` or ``"text"``) with their ``media_names`` and optionally ``media_colors``.
The shapelet stumps return their shapelets, always drawn; the pivot stumps their pivots as given to
``fit``, with ``media_optional``, so that they are drawn only with ``plot_tree(show_media=True)``.
With ``media_on_edges``, the two media of a split are drawn on the arrows of the two children
instead of below the rule. Any split defined by series, images or texts (e.g. by patches of images)
can be drawn in the same way.

A component that needs a package that is not a dependency of RuleTree should import it with
:func:`~RuleTree.utils.optional.import_optional` when it is used (e.g. in ``fit``), not at the top
of its module: the library stays importable without it, and the user gets a
:class:`~RuleTree.exceptions.MissingOptionalDependencyError` with the command to install it.

A stump that is not a transformer plus a splitter (e.g. a split on two features at once) can
derive directly from :class:`~RuleTree.base.RuleTreeBaseStump.RuleTreeBaseStump` and implement all
its methods: see the documentation of that class.


Using the tree and the node
---------------------------

A component can also look at the tree it is part of. The ``fit`` of every stump, transformer and
splitter receives two arguments for this: ``context``, the tree being built, and ``node_id``, the
identifier of the node being split (``"R"`` for the root, then ``"l"`` or ``"r"`` for each step to
the left or to the right, e.g. ``"Rlr"``), together with ``cache``, the cache of the tree. Outside
a tree the three are None.
``context.get_node_by_id(node_id)`` is the node: it is still a leaf, while its ancestors
(``node.parent``, ``node.parent.parent``, ...) are already split and have their fitted stump. This
transformer leaves out the features used by the ancestors, so that each path from the root tests
each feature at most once:

.. code-block:: python

   class UnusedFeaturesTransformer(MatrixTransformer):
       """The features not used by the splits of the ancestors of the node."""

       def fit(self, X, y, idx=None, data_type=None, sample_weight=None, *, context, node_id, cache):
           super().fit(X, y, idx, data_type=data_type, sample_weight=sample_weight,
                       context=context, node_id=node_id, cache=cache)

           used = set()
           ancestor = context.get_node_by_id(node_id).parent if context is not None else None
           while ancestor is not None:
               used.add(ancestor.stump.feature_original)
               ancestor = ancestor.parent

           self.numerical_ = [feature for feature in self.numerical_ if feature not in used]
           self.categorical_ = [feature for feature in self.categorical_ if feature not in used]
           if not self.numerical_ and not self.categorical_:
               raise NoSplitFoundWarning("The ancestors use all the features")
           return self

.. code-block:: python

   model = RuleTreeClassifier(max_depth=3, random_state=0,
                              base_stumps=Stump(UnusedFeaturesTransformer(), ClassificationSplitter()))
   model.fit(iris.data, iris.target)

   model.print_rules(model.get_rules(columns_names=iris.feature_names))
   print([node.stump.node_id_ for node in model.get_predicates().values()])

.. code-block:: text
   :caption: Output

   |--- petal width (cm) <= 0.8
   |    output: 0
   |--- petal width (cm) > 0.8
       |--- petal length (cm) <= 4.75
       |    output: 1
       |--- petal length (cm) > 4.75
            output: 2
   ['R', 'Rr']

A decision tree with the same parameters splits ``Rr`` again on petal width.

- In ``fit`` (and in ``update_statistics`` of the stumps and of the splitters, called when the
  tree recomputes the statistics of its nodes on new data) ``context``, ``node_id`` and ``cache``
  are required keyword arguments, also when they are not used; a ``fit`` that calls the one of
  its base class passes them on. Outside a tree they are None:
  ``stump.fit(X, y, context=None, node_id=None, cache=None)``.
- In the methods used by the predictions (``apply`` of the stumps and of the splitters,
  ``transform`` of the transformers) they are optional: the tree passes them, a direct call can
  leave them out.
- The stump keeps ``node_id`` in ``node_id_``: the identifier of its node, also after
  ``from_dict`` (it is the ``node_id`` of the saved node). ``node_id_[:-1]`` is the identifier of the parent, and ``len(node_id_) - 1`` the
  depth of the node.
- The tree is available only during ``fit``: a component must not keep it, since the stump is
  saved with the tree. What it needs later, e.g. the features left out, goes in its state.
- The ancestors may use other stumps: a component that reads their split checks their class
  before using attributes such as ``feature_original``.


Saving trees with new stumps
----------------------------

Trees with new stumps are saved and loaded as any other: the saved tree records the module and
the class of each component, and ``RuleTree.from_dict`` imports them. So the classes must be
defined in an importable module, not in a script run as ``__main__`` or in a notebook. The fitted
state is saved by ``get_state`` (transformers) or by the attributes listed in ``_state``
(splitters). See :doc:`saving` for the details and for a quick check of a new stump.


Testing new components
----------------------

``tests/test_extending.py`` contains the examples of this guide, with tests of their behavior and
of their saving: a good starting point for the tests of a new component. Once a component is part
of the library, add a case to ``tests/reference/cases.py``, so that its trees are saved as
references and any later change of their predictions is detected; the references are
regenerated with ``python -m tests.reference.generate``.

Growing and updating trees
==========================

This guide covers what can change in a tree after ``fit``: growing it further, recomputing its
statistics on new data, and the cache shared by its stumps. Saving a tree and loading it back is
described in :doc:`saving`.

.. code-block:: python

   from sklearn.datasets import load_iris

   from RuleTree import RuleTreeClassifier

   X, y = load_iris(return_X_y=True)
   model = RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y)


Refitting and growing a tree
----------------------------

``fit`` always starts from an empty tree. ``partial_fit`` instead grows the leaves of a fitted
tree further, without changing the existing splits: for example, after increasing ``max_depth``
or ``max_leaf_nodes``:

.. code-block:: python

   print("leaves before:", len(model.get_leaf_nodes()))

   model.set_params(max_depth=4).partial_fit(X, y)

   print("leaves after:", len(model.get_leaf_nodes()))
   print("same tree as fitting from scratch:",
         (model.predict(X) == RuleTreeClassifier(max_depth=4, random_state=0).fit(X, y).predict(X)).all())

.. code-block:: text
   :caption: Output

   leaves before: 3
   leaves after: 8
   same tree as fitting from scratch: True

``partial_fit`` can also receive new data: the leaves are split using the instances that reach
them.


Updating the statistics
-----------------------

``update_statistics`` recomputes the statistics of every node (predictions, class probabilities,
number of instances, impurity of the splits) on new data, keeping the splits. For example, a tree
trained on a data set can be re-labelled with a different target on the same instances:

.. code-block:: python

   model = RuleTreeClassifier(max_depth=2, random_state=0).fit(X, y)
   is_virginica = (y == 2).astype(int)

   model.update_statistics(X, is_virginica)

   print("classes:", model.classes_)
   print("leaf predictions:", {leaf_id: int(leaf.prediction) for leaf_id, leaf in model.get_leaf_nodes().items()})

.. code-block:: text
   :caption: Output

   classes: [0 1]
   leaf predictions: {'Rl': 0, 'Rrl': 0, 'Rrr': 1}

For regression, the nodes get the mean and the standard deviation of the new target; for
clustering, only the number of instances (the clusters keep their labels). A leaf that no
instance reaches predicts ``nan``.


The cache of the stumps
-----------------------

Some stumps compute values on the whole training set that every split can reuse, so that they are
computed once per tree instead of once per node. The tree passes its cache (``cache_``) to every
stump, transformer and splitter, in ``fit``, ``partial_fit``, ``update_statistics``, ``predict``
and ``apply``, and each decides whether and how to use it: the transformers of the library store
the values under their own namespace, ``cache_namespace()`` (the class name and a hash of the
hyperparameters), so that only the transformers of the same class with the same hyperparameters
share cached values, also when they belong to different stumps. The ones of the library cache:

- the types of the features of each data type (the matrix, oblique and pivot transformers);
- the distance matrix of the whole training set, the values of the categorical features and the
  scaler (the pivot stumps): the matrix has ``n_samples ** 2`` values, so it is by far the largest
  value of the cache;
- the embeddings of the instances (the pivot stumps with an ``embedder``), computed once per
  instance: the ones of the training set in ``fit``, and the ones of the new instances given to
  ``predict`` or ``apply``, which are added to the cache;
- the counts of all the words in all the texts and, with ``fit_on="all"``, the vocabulary and the
  inverse document frequencies of the tree (``TextTransformer``).

.. code-block:: python

   from RuleTree.stumps.classification import PivotTreeStumpClassifier

   model = RuleTreeClassifier(max_depth=2, base_stumps=PivotTreeStumpClassifier(), random_state=0).fit(X, y)

   transformer = model.root.stump.transformer_
   print(list(model.cache_) == [transformer.cache_namespace()], transformer.cache_namespace().split("-")[0])
   print(sorted(key[0] for key in model.get_cache(transformer.cache_namespace())))

.. code-block:: text
   :caption: Output

   True PivotTransformer
   ['feature_types', 'pivot']

The cache is emptied by ``fit`` and kept afterwards, so that growing a tree (``partial_fit``),
recomputing its statistics and predicting do not recompute it. Since the embeddings of the new
instances are added to it, the cache of a tree with an ``embedder`` grows with the instances
predicted.

.. warning::

   The cache refers to the training instances: when ``partial_fit`` receives data different from
   the ones of ``fit``, empty it first with ``clear_cache``:

.. code-block:: python

   model.clear_cache()
   print(model.cache_)

.. code-block:: text
   :caption: Output

   {}

The cache is only a way to avoid computing the same values again: a stump must work also
without it, computing what it needs, as it does in a tree loaded with ``from_dict``, after
``clear_cache``, and outside a tree (``cache=None``). So the cache is not saved by ``to_dict``,
whereas ``pickle`` saves it with the rest of the tree, so that a loaded tree goes on without
computing it again; ``clear_cache`` before pickling leaves it out (see :doc:`saving`).

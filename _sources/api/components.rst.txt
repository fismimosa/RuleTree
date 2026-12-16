Transformers and splitters
==========================

A :class:`~RuleTree.stumps.Stump.Stump` is a *transformer*, which turns the data into a feature
matrix, followed by a *splitter*, which finds the best split of that matrix. Any transformer can be
combined with any splitter. See :doc:`/guides/extending`.

.. toctree::
   :maxdepth: 2

   components/transformers
   components/splitters

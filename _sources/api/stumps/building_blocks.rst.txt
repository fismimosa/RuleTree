Building blocks
===============

:class:`~RuleTree.stumps.Stump.Stump` composes a transformer and a splitter (see
:doc:`../components`); the other classes hold what the classification and regression versions of a
stump have in common. See :doc:`/guides/extending`.

.. currentmodule:: RuleTree.stumps

.. autosummary::
   :toctree: ../generated/
   :nosignatures:

   ~DecisionTreeStump.DecisionTreeStump
   ~PivotTreeStump.ObliquePivotTreeStump
   ~ObliqueTreeStump.ObliqueTreeStump
   ~ProximityTreeStump.PartialProximityTreeStump
   ~PivotTreeStump.PivotTreeStump
   ~PivotTreeStump.ProximityPivotTreeStump
   ~ProximityTreeStump.ProximityTreeStump
   ~ShapeletTreeStump.ShapeletTreeStump
   ~Stump.Stump

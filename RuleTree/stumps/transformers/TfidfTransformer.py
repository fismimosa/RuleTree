"""TfidfTransformer: the old name of TextTransformer, kept so that the trees saved with it are still loaded."""

from RuleTree.stumps.transformers.TextTransformer import TextTransformer

# the saved trees refer to the class by module and name: RuleTree.stumps.transformers.TfidfTransformer.TfidfTransformer
TfidfTransformer = TextTransformer

__all__ = ["TfidfTransformer"]

"""TextTransformer: texts as the weights of their words (TF-IDF, counts or frequencies)."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from RuleTree.base.RuleTreeBaseTransformer import RuleTreeBaseTransformer
from RuleTree.utils.define import DATA_TYPE_TEXT

WEIGHTINGS = ("tfidf", "count", "frequency")


class TextTransformer(RuleTreeBaseTransformer):
    """
    Transformer of texts into the weights of their words: one feature per word of the vocabulary, so that
    a split is a threshold on the weight of a word. The weight (``weighting``) is:

    - ``"tfidf"``: the TF-IDF weight of scikit-learn's ``TfidfVectorizer`` (the count of the word times
      its inverse document frequency, normalized so that the weights of each text have L2 norm 1), e.g.
      ``goal <= 0.21``;
    - ``"count"``: the number of occurrences of the word in the text, e.g. ``count(goal) <= 1.5``;
    - ``"frequency"``: the number of occurrences divided by the number of words of the text, e.g.
      ``freq(goal) <= 0.1``. The words of a text are counted as the ones of the vocabulary are found
      (lowercase, stop words), also the ones that are not in the vocabulary (``max_features``); a text
      without words has frequency 0 for every word.

    The vocabulary (and the inverse document frequencies) are learned once, on all the texts given to the
    tree, and cached in it. Combined with a splitter, it makes a stump on texts, e.g.
    ``Stump(TextTransformer(), ClassificationSplitter())``.

    Parameters
    ----------
    weighting : {'tfidf', 'count', 'frequency'}, default='tfidf'
        Weight of a word in a text, see above.
    max_features : int or None, default=1000
        Size of the vocabulary: the most frequent words. None for all the words.
    ngram_range : tuple (min_n, max_n), default=(1, 1)
        Lengths of the sequences of words of the vocabulary. With ``"frequency"``, the occurrences of a
        sequence are divided by the number of words of the text.
    stop_words : {'english'}, list or None, default=None
        Words ignored.
    min_df : int or float, default=1
        Minimum number (or fraction, if float) of texts in which a word occurs to be in the vocabulary.
    lowercase : bool, default=True
        Whether the texts are lowercased.

    Attributes
    ----------
    vocabulary_ : list of str
        The words, one per feature (only the chosen one after ``select``, except with ``"tfidf"``).
    idf_ : numpy.ndarray of shape (n_words,) or None
        Inverse document frequency of each word, with ``"tfidf"``; None otherwise.
    numerical_ : list of int
        Numerical columns of the feature matrix (all of them).
    categorical_ : list of int
        Categorical columns of the feature matrix (none).

    Notes
    -----
    With ``"tfidf"`` the weights of a text are normalized over all its words, so the whole vocabulary and
    its inverse document frequencies are kept (and saved) also after ``select``. A count or a frequency
    depends only on the word (and on the length of the text): after ``select`` only the chosen word is
    kept. In a split on one word, the inverse document frequency does not matter (it multiplies all the
    values of the word by the same number): what the TF-IDF weight adds to the count is only the
    normalization by the length of the text, which ``"frequency"`` does with a single word.

    Examples
    --------
    >>> import numpy as np
    >>> from RuleTree import RuleTreeClassifier
    >>> from RuleTree.stumps.Stump import Stump
    >>> from RuleTree.stumps.splitters import ClassificationSplitter
    >>> from RuleTree.stumps.transformers import TextTransformer
    >>> texts = np.array(["the team scored a goal", "a goal in the final", "the chef baked bread", "bread and oil"])
    >>> labels = ["sport", "sport", "cooking", "cooking"]
    >>> stump = Stump(TextTransformer(), ClassificationSplitter())
    >>> model = RuleTreeClassifier(max_depth=1, random_state=0, base_stumps=stump).fit(X_txt=texts, y=labels)
    >>> model.root.stump.get_rule()["textual_rule"]
    'bread <= 0.227'
    >>> stump = Stump(TextTransformer(weighting="frequency"), ClassificationSplitter())
    >>> model = RuleTreeClassifier(max_depth=1, random_state=0, base_stumps=stump).fit(X_txt=texts, y=labels)
    >>> model.root.stump.get_rule()["textual_rule"], model.root.stump.transformer_.get_state()
    ('freq(bread) <= 0.125', {'vocabulary': ['bread']})
    """

    supported_data_types = (DATA_TYPE_TEXT,)

    def __init__(self, weighting="tfidf", max_features=1000, ngram_range=(1, 1), stop_words=None, min_df=1,
                 lowercase=True):
        """Initialize the TextTransformer; see the class documentation for the parameters."""
        self.weighting = weighting
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.stop_words = stop_words
        self.min_df = min_df
        self.lowercase = lowercase

    def _vectorizer(self, vocabulary=None):
        """
        A new vectorizer with the parameters of the transformer (and a fixed vocabulary, if given): a
        TfidfVectorizer with ``"tfidf"``, a CountVectorizer otherwise.
        """
        vectorizer_class = TfidfVectorizer if self.weighting == "tfidf" else CountVectorizer
        return vectorizer_class(max_features=self.max_features, ngram_range=tuple(self.ngram_range),
                                stop_words=self.stop_words, min_df=self.min_df, lowercase=self.lowercase,
                                vocabulary=vocabulary)

    def _set_vocabulary(self, vocabulary, idf):
        """Use the given vocabulary (and inverse document frequencies, with ``"tfidf"``) in transform."""
        self.vocabulary_ = list(vocabulary)
        self.idf_ = None if self.weighting != "tfidf" else np.asarray(idf)
        self.vectorizer_ = self._vectorizer(self.vocabulary_)
        if self.weighting == "tfidf":
            self.vectorizer_.idf_ = self.idf_
        self.numerical_, self.categorical_ = list(range(len(self.vocabulary_))), []

    def fit(self, X, y, idx=None, data_type=None, sample_weight=None, *, context, node_id, cache):
        """
        Learn the vocabulary (and the inverse document frequencies) on all the texts (cached in the tree).

        Parameters
        ----------
        X : numpy.ndarray of str
            Texts, all the instances.
        y : numpy.ndarray
            Target, all the instances (not used).
        idx : numpy.ndarray, default=None
            Indices of the instances in the node (not used: the vocabulary is the one of all the texts).
        data_type : str, default=None
            Type of X, used as key of the cached values.
        sample_weight : numpy.ndarray, default=None
            Not used.
        context : RuleTree or None
            Tree being built, None outside a tree.
        node_id : str or None
            Identifier of the node, None outside a tree.
        cache : dict or None
            Cache of the tree (namespace -> dictionary of values), None outside a tree.

        Returns
        -------
        self : TextTransformer

        Raises
        ------
        ValueError
            If weighting is not one of 'tfidf', 'count' and 'frequency'.
        """
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {self.weighting!r}")

        cache = self._get_cache(cache)
        if ("tfidf", data_type) not in cache:
            vectorizer = self._vectorizer().fit([str(text) for text in X])
            cache[("tfidf", data_type)] = (vectorizer.get_feature_names_out().tolist(),
                                           getattr(vectorizer, "idf_", None))

        self._set_vocabulary(*cache[("tfidf", data_type)])
        return self

    def transform(self, X, context=None, node_id=None, cache=None):
        """
        Weights of the words of the vocabulary in each text (see ``weighting``).

        Parameters
        ----------
        X : numpy.ndarray of str
            Texts.
        context : RuleTree, default=None
            The tree, None outside a tree.
        node_id : str, default=None
            Identifier of the node of the stump, None outside a tree.
        cache : dict, default=None
            Cache of the tree, when called by it; None otherwise.

        Returns
        -------
        X_transformed : numpy.ndarray of shape (n_samples, n_words)
        """
        texts = [str(text) for text in X]
        weights = self.vectorizer_.transform(texts).toarray().astype(float)
        if self.weighting == "frequency":
            words = CountVectorizer(stop_words=self.stop_words, lowercase=self.lowercase).build_analyzer()
            lengths = np.array([len(words(text)) for text in texts], dtype=float)[:, None]
            weights = np.divide(weights, lengths, out=np.zeros_like(weights), where=lengths > 0)
        return weights

    def select(self, feature):
        """
        Keep only the chosen word, with ``"count"`` and ``"frequency"``; with ``"tfidf"`` the whole
        vocabulary is kept, since the weights of a text are normalized over all its words.

        Parameters
        ----------
        feature : int
            Column chosen by the splitter.

        Returns
        -------
        feature : int
            The column of the word from now on: 0, the only word kept, except with ``"tfidf"``.
        """
        if self.weighting == "tfidf":
            return feature
        self._set_vocabulary([self.vocabulary_[feature]], None)
        return 0

    def keep_outputs(self, columns):
        """
        In a TransformerPipeline, keep only the words used by the next step (e.g. the words combined by an
        oblique direction), with ``"count"`` and ``"frequency"``; with ``"tfidf"`` the whole vocabulary is
        kept, since the weights of a text are normalized over all its words.

        Parameters
        ----------
        columns : list of int
            Columns (words) used by the next step.

        Returns
        -------
        kept : bool
            Whether only those words are kept.
        """
        if self.weighting == "tfidf":
            return False
        self._set_vocabulary([self.vocabulary_[c] for c in columns], None)
        return True

    def feature_id(self, feature):
        """
        The word of a feature, as shown in the rules: the word with ``"tfidf"``, ``count(word)`` and
        ``freq(word)`` with ``"count"`` and ``"frequency"``.

        Parameters
        ----------
        feature : int
            Column of the feature matrix.

        Returns
        -------
        feature_id : str
        """
        word = self.vocabulary_[feature]
        return {"tfidf": word, "count": f"count({word})", "frequency": f"freq({word})"}[self.weighting]

    def get_state(self):
        """
        Fitted state: the vocabulary and, with ``"tfidf"``, the inverse document frequencies.

        Returns
        -------
        state : dict
            JSON-friendly dictionary, restored by set_state.
        """
        if self.weighting != "tfidf":
            return {"vocabulary": list(self.vocabulary_)}
        return {"vocabulary": list(self.vocabulary_), "idf": np.asarray(self.idf_).tolist()}

    def set_state(self, state):
        """
        Restore the fitted state saved by get_state.

        Parameters
        ----------
        state : dict
            Dictionary created by get_state.

        Returns
        -------
        self : TextTransformer
        """
        self._set_vocabulary(state["vocabulary"], state.get("idf"))
        return self

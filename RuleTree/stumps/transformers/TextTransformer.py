"""TextTransformer: texts as the weights of their words (TF-IDF, counts or frequencies)."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from RuleTree.base.RuleTreeBaseTransformer import RuleTreeBaseTransformer
from RuleTree.exceptions import NoSplitFoundWarning
from RuleTree.utils.define import DATA_TYPE_TEXT

WEIGHTINGS = ("tfidf", "count", "frequency")
FIT_ON = ("all", "node")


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

    The vocabulary (and the inverse document frequencies) are learned on all the texts given to the tree,
    once (``fit_on="all"``), or on the texts of each node (``fit_on="node"``): then the vocabulary of a
    node has its most frequent words, and the inverse document frequencies are the ones of its texts.
    Either way, the counts of all the words in all the texts are computed once and cached in the tree,
    and the vocabulary of a node is derived from the counts of its texts. Combined with a splitter, it
    makes a stump on texts, e.g. ``Stump(TextTransformer(), ClassificationSplitter())``.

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
    fit_on : {'all', 'node'}, default='all'
        Texts on which the vocabulary (``max_features``, ``min_df``) and the inverse document frequencies
        are learned: all the texts given to the tree, or the texts of the node. As the embedder of a pivot
        stump or as a step before the last of a TransformerPipeline, the transformer receives all the
        texts, so ``"node"`` is the same as ``"all"``.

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

    With ``fit_on="node"`` each node saves its own vocabulary (with counts and frequencies, only the chosen
    word). The vocabulary and the inverse document frequencies of a node are the ones that scikit-learn's
    vectorizers would learn on its texts alone.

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
                 lowercase=True, fit_on="all"):
        """Initialize the TextTransformer; see the class documentation for the parameters."""
        self.weighting = weighting
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.stop_words = stop_words
        self.min_df = min_df
        self.lowercase = lowercase
        self.fit_on = fit_on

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
        # not copied: with fit_on="all" the nodes share the vocabulary in the cache (also when pickled)
        self.vocabulary_ = vocabulary if isinstance(vocabulary, list) else list(vocabulary)
        self.idf_ = None if self.weighting != "tfidf" else np.asarray(idf)
        self.vectorizer_ = self._vectorizer(self.vocabulary_)
        if self.weighting == "tfidf":
            self.vectorizer_.idf_ = self.idf_
        self.numerical_, self.categorical_ = list(range(len(self.vocabulary_))), []

    def fit(self, X, y, idx=None, data_type=None, sample_weight=None, *, context, node_id, cache):
        """
        Learn the vocabulary (and the inverse document frequencies) on all the texts (cached in the tree), or
        on the texts of the node, from the counts of all the words in all the texts (cached in the tree).

        Parameters
        ----------
        X : numpy.ndarray of str
            Texts, all the instances.
        y : numpy.ndarray
            Target, all the instances (not used).
        idx : numpy.ndarray, default=None
            Indices of the instances in the node, used with ``fit_on="node"``. If None, all the instances.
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
            If weighting is not one of 'tfidf', 'count' and 'frequency', or fit_on not one of 'all' and
            'node'.
        NoSplitFoundWarning
            If no word is left in the vocabulary (e.g. texts made only of stop words).
        """
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {self.weighting!r}")
        if self.fit_on not in FIT_ON:
            raise ValueError(f"fit_on must be one of {FIT_ON}, got {self.fit_on!r}")

        cache = self._get_cache(cache)
        if ("counts", data_type) not in cache:  # all the words of all the texts, for every node
            counter = CountVectorizer(ngram_range=tuple(self.ngram_range), stop_words=self.stop_words,
                                      lowercase=self.lowercase)
            try:
                counts = counter.fit_transform([str(text) for text in X]).tocsr()
                words = counter.get_feature_names_out().tolist()
            except ValueError:  # no word at all
                counts, words = None, []
            cache[("counts", data_type)] = (words, counts)
        words, counts = cache[("counts", data_type)]

        if self.fit_on == "node" and idx is not None:
            vocabulary, idf = self._node_vocabulary(words, counts, idx)
        else:  # all the texts: the same for every node
            if ("tfidf", data_type) not in cache:
                cache[("tfidf", data_type)] = self._node_vocabulary(words, counts, np.arange(len(X)))
            vocabulary, idf = cache[("tfidf", data_type)]

        self._set_vocabulary(vocabulary, idf)
        return self

    def _node_vocabulary(self, words, counts, rows):
        """
        Vocabulary and inverse document frequencies learned on the texts ``rows``, from the counts of all the
        words in all the texts: the ones of scikit-learn's vectorizers fitted on those texts alone.

        Raises
        ------
        NoSplitFoundWarning
            If no word is left.
        """
        vocabulary, idf = _node_vocabulary(words, counts, rows, self.max_features, self.min_df)
        if not vocabulary:
            raise NoSplitFoundWarning(f"{self.__class__.__name__}: no word left in the vocabulary of the texts")
        return vocabulary, idf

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


def _node_vocabulary(words, counts, rows, max_features, min_df):
    """
    Vocabulary and inverse document frequencies of the texts ``rows``, as scikit-learn's ``CountVectorizer``
    and ``TfidfVectorizer`` learn them on those texts alone: the words in at least ``min_df`` of them (a
    fraction of them, if a float), at most the ``max_features`` most frequent ones, in alphabetical order;
    idf ``ln((1 + n) / (1 + df)) + 1`` (smoothed, as by default in scikit-learn).

    Parameters
    ----------
    words : list of str
        All the words of all the texts, in alphabetical order (the columns of counts).
    counts : scipy.sparse.csr_matrix of shape (n_texts, n_words) or None
        Occurrences of each word in each text; None if there is no word.
    rows : numpy.ndarray of int
        The texts.
    max_features : int or None
        Maximum number of words.
    min_df : int or float
        Minimum number (or fraction) of the texts in which a word occurs.

    Returns
    -------
    vocabulary : list of str
    idf : numpy.ndarray of shape (len(vocabulary),)
    """
    if counts is None or len(rows) == 0:
        return [], np.zeros(0)
    node_counts = counts[rows]
    df = np.asarray((node_counts > 0).sum(axis=0)).ravel()
    present = np.flatnonzero(df > 0)  # the words of the texts of the node
    n_texts = len(rows)
    low = min_df if isinstance(min_df, (int, np.integer)) else min_df * n_texts
    mask = df[present] >= low
    if max_features is not None and mask.sum() > max_features:  # as CountVectorizer._limit_features
        frequencies = np.asarray(node_counts.sum(axis=0)).ravel()[present]
        most_frequent = (-frequencies[mask]).argsort()[:max_features]
        limited = np.zeros(len(present), dtype=bool)
        limited[np.flatnonzero(mask)[most_frequent]] = True
        mask = limited
    kept = present[mask]
    idf = np.log((1 + n_texts) / (1 + df[kept])) + 1
    return [words[i] for i in kept], idf

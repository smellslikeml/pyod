# -*- coding: utf-8 -*-
"""Random Similarity Isolation Forests (RSIF) outlier detector.

RSIF extends the isolation principle to datasets whose columns may be of
arbitrary data types (numeric, categorical, sequences, ...). Instead of
splitting on raw feature values, each tree node projects the data points
onto a random line defined by two reference objects, where the projection
is measured with the distance function of a randomly selected column.
See :cite:`chwalczynski2025rsif` for details.

Implementation notes
--------------------
Plain numeric matrices are handled by an engine that mirrors the pinned
RSIF reference implementation (SebChw/RSIF) node for node: per-tree
``RandomState(i)`` drawing the tree's own subsample, the reference's
node-level draw order (feature, distance, reference pair, feature
subsample, uniform split point), its most-similar-pair reference
override, and its path-length convention (leaf depth plus ``c(n_leaf)``,
scored as ``2 ** (-mean_path_length / c(psi))``). This keeps scores
rank-comparable with the reference; its ``random_state`` parameter is
therefore intentionally not consumed on this path. One deliberate
correction is applied: the most-similar-pair override always picks two
*distinct* objects, where the reference's unrestricted argmax could
return a self-pair (i == j), making p == q, degenerating every split
of the node and collapsing it into a leaf -- a forest built that way
carries almost no isolation structure and separates unseen points
only weakly.

Mixed-modality column lists keep the per-column distance engine below,
with two additions over naive uniform sampling: column selection weights
inversely proportional to the column's distinct-value count, and
rarity-weighted reference points, so that low-cardinality (categorical)
columns actually participate in splits and rare categories get isolated.

Only numpy, scikit-learn and joblib are required; distances for exotic
columns are supplied by the user as plain callables (or as subclasses of
:class:`DistanceMixin` for precomputed matrices), so no optional
dependency is ever imported by this module.
"""
# Author: Remyx Recommendation orchestrator <noreply@remyx.ai>
# License: BSD 2 clause

import numpy as np
from joblib import Parallel, delayed
from sklearn.utils import check_array, check_random_state
from sklearn.utils.validation import check_is_fitted

from .base import BaseDetector

_EULER_GAMMA = 0.5772156649015329

# number of times a node may redraw a (column, reference pair) before it
# gives up and turns itself into a leaf (all usable columns degenerate)
_MAX_SPLIT_RETRIES = 10


def hamming_distance(a, b):
    """Simple hamming distance between two categorical values.

    Parameters
    ----------
    a : object
        First value.
    b : object
        Second value.

    Returns
    -------
    distance : float
        0.0 if the two values are equal and 1.0 otherwise.
    """
    try:
        equal = bool(a == b)
    except ValueError:
        # array-like values (e.g., one-hot encodings)
        equal = np.array_equal(a, b)
    return 0.0 if equal else 1.0


def _euclidean_value_distance(a, b):
    """Euclidean distance between two numeric values (scalars or arrays)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b))


class DistanceMixin(object):
    """Base class for distance measures backed by precomputed matrices.

    Subclasses implement :meth:`distance`, returning the distance between
    two values of one column. Values backed by a precomputed matrix are
    typically row indices into that matrix. Use this as the extension
    point when a distance cannot be expressed as a plain callable, e.g.,
    when it requires learned state or an external library.
    """

    def distance(self, a, b):
        """Return the distance between two values of a column.

        Parameters
        ----------
        a : object
            First value.
        b : object
            Second value.

        Returns
        -------
        distance : float
        """
        raise NotImplementedError


class SelectiveDistance(DistanceMixin):
    """Distance measure wrapping a plain value-space callable.

    Parameters
    ----------
    func : callable
        Function ``d(a, b)`` returning the distance between two values of
        one column, e.g., :func:`hamming_distance` for categorical values
        or a dtw-like function for sequences.
    """

    def __init__(self, func):
        if not callable(func):
            raise TypeError("SelectiveDistance expects a callable, got %s"
                            % type(func))
        self.func = func

    def distance(self, a, b):
        return float(self.func(a, b))

    def project(self, values, indices, p, q):
        """Project ``values[indices]`` onto the line (p, q).

        The projection of a point x is ``d(p, x) - d(q, x)``.
        """
        func = self.func
        return np.asarray(
            [float(func(p, values[i])) - float(func(q, values[i]))
             for i in indices], dtype=float)


class _EuclideanMetric(DistanceMixin):
    """Default metric for numeric columns (vectorized fast path)."""

    def distance(self, a, b):
        return _euclidean_value_distance(a, b)

    def project(self, values, indices, p, q):
        idx = np.asarray(indices, dtype=int)
        if values.ndim == 1:
            v = values[idx].astype(float, copy=False)
            return (np.abs(v - p) - np.abs(v - q)).astype(float)
        # multi-dimensional cells (e.g., embedded time series)
        p = np.asarray(p, dtype=float)
        q = np.asarray(q, dtype=float)
        return np.asarray(
            [_euclidean_value_distance(p, values[i])
             - _euclidean_value_distance(q, values[i]) for i in idx],
            dtype=float)


class PrecomputedDistance(DistanceMixin):
    """Distance measure reading a precomputed pairwise distance matrix.

    Values of the corresponding column must be integer row indices into
    ``matrix``. This is the matrix-backed counterpart of
    :class:`SelectiveDistance`: it never computes a distance on the fly,
    so it can only score values whose indices are present in the matrix
    (i.e., rows seen during fit).

    Parameters
    ----------
    matrix : numpy array of shape (n_values, n_values)
        Symmetric pairwise distance matrix.
    """

    def __init__(self, matrix):
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("matrix must be square, got shape %s"
                             % (matrix.shape,))
        self.matrix = matrix

    def distance(self, a, b):
        i, j = int(a), int(b)
        if not (0 <= i < self.matrix.shape[0]
                and 0 <= j < self.matrix.shape[1]):
            raise ValueError("precomputed distance matrix does not cover "
                             "indices (%d, %d)" % (i, j))
        return float(self.matrix[i, j])

    def project(self, values, indices, p, q):
        idx = np.asarray(indices, dtype=int)
        pi, qi = int(p), int(q)
        n = self.matrix.shape[0]
        if not (0 <= pi < n and 0 <= qi < n
                and idx.min() >= 0 and idx.max() < n):
            raise ValueError("precomputed distance matrix does not cover "
                             "the requested values")
        return self.matrix[idx, pi] - self.matrix[idx, qi]


class _Node(object):
    """Internal tree node. A leaf has ``left`` and ``right`` set to None."""

    __slots__ = ("feature", "p", "q", "threshold", "left", "right", "size")

    def __init__(self, feature=None, p=None, q=None, threshold=None,
                 left=None, right=None, size=0):
        self.feature = feature
        self.p = p
        self.q = q
        self.threshold = threshold
        self.left = left
        self.right = right
        self.size = size


def _average_path_length(n):
    """c(n) harmonic correction, following the RSIF reference code.

    The pinned RSIF reference (SebChw/RSIF) defines
    ``c(n) = 2 * ln(n - 1) + euler_gamma - 2 * (n - 1) / n`` for n > 1;
    this normalization is kept so that scores are directly comparable
    with the reference implementation. n <= 1 never receives a
    correction (a singleton leaf contributes its depth only).
    """
    if n <= 1:
        return 0.0
    return 2.0 * np.log(n - 1.0) + _EULER_GAMMA \
        - 2.0 * (n - 1.0) / n


def _to_columns(X):
    """Normalize the input into a list of per-column value arrays.

    Parameters
    ----------
    X : numpy array of shape (n_samples, n_features) or list of arrays
        Either a standard numeric data matrix or a list of column arrays
        (one per feature) for mixed-modality data.

    Returns
    -------
    cols : list of arrays
    """
    if isinstance(X, list):
        if len(X) == 0:
            raise ValueError("X must not be empty")
        cols = [np.asarray(c) for c in X]
        if all(c.ndim == 0 for c in cols):
            # a plain list of scalars is a single column
            return [np.asarray(X)]
        n = cols[0].shape[0]
        for k, c in enumerate(cols):
            if c.ndim == 0 or c.shape[0] != n:
                raise ValueError("all columns must have the same length; "
                                 "column %d has length %s, expected %s"
                                 % (k, getattr(c, 'shape', ()), n))
        return cols

    X = check_array(X)
    return [X[:, j] for j in range(X.shape[1])]


def _default_metric_for(values):
    """Pick the default distance of a column without an explicit one."""
    if np.issubdtype(values.dtype, np.number):
        return _EuclideanMetric()
    return SelectiveDistance(hamming_distance)


def _resolve_metrics(cols, distances):
    """Build one distance measure per column from the `distances` spec.

    An entry may be None (default: euclidean for numeric values, hamming
    otherwise), a plain callable, or a :class:`DistanceMixin` instance.
    """
    if distances is None:
        entries = [None] * len(cols)
    else:
        entries = list(distances)
        if len(entries) != len(cols):
            raise ValueError("distances must provide one entry per column; "
                             "got %d entries for %d columns"
                             % (len(entries), len(cols)))

    metrics = []
    for k, entry in enumerate(entries):
        if entry is None:
            metrics.append(_default_metric_for(cols[k]))
        elif isinstance(entry, DistanceMixin):
            metrics.append(entry)
        elif callable(entry):
            metrics.append(SelectiveDistance(entry))
        else:
            raise TypeError("distance for column %d must be None, a "
                            "callable, or a DistanceMixin instance; got %s"
                            % (k, type(entry)))
    return metrics


def _resolve_max_samples(max_samples, n_samples):
    """Actual subsample size psi of one tree."""
    if max_samples == "auto":
        psi = min(256, n_samples)
    elif isinstance(max_samples, (int, np.integer)):
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1, got %s"
                             % max_samples)
        psi = min(int(max_samples), n_samples)
    elif isinstance(max_samples, (float, np.floating)):
        if not 0. < max_samples <= 1.:
            raise ValueError("float max_samples must be in (0, 1], got %s"
                             % max_samples)
        psi = max(1, int(round(max_samples * n_samples)))
    else:
        raise ValueError("max_samples must be 'auto', an int, or a float "
                         "in (0, 1], got %s" % max_samples)
    return max(1, psi)


def _subsample_indices(rng, n_samples, psi, bootstrap):
    return rng.choice(n_samples, size=psi, replace=bootstrap).tolist()


def _distinct_count(values, indices):
    """Number of distinct values of one column inside a node."""
    try:
        return int(np.unique(values[indices]).shape[0])
    except TypeError:
        # unhashable / unorderable cells (sequences, objects)
        return len(set(map(str, values[indices])))


def _reference_weights(values, indices):
    """Sampling weights of the reference points inside one node.

    Points whose column value is rare in the node are likelier
    reference objects: a value shared by many points produces
    projections that never single it out, while a rare value placed on
    the line (p, q) becomes an extreme of the projection and is
    isolated by the next split. On numeric columns every value is
    distinct, so the weights degenerate to uniform.
    """
    sub = values[indices]
    try:
        _, inverse, counts = np.unique(sub, return_inverse=True,
                                       return_counts=True)
    except TypeError:
        strs = np.array([str(v) for v in sub])
        _, inverse, counts = np.unique(strs, return_inverse=True,
                                       return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights / weights.sum()


def _build_tree(cols, metrics, indices, depth, max_depth, rng):
    """Recursively build one RSIF tree on the given sample indices.

    At every internal node a random column and two reference points
    p, q are drawn; points are projected with that column's distance as
    ``d(p, x) - d(q, x)`` and split at a point drawn uniformly between
    the two extreme projections, as in the reference.

    Columns are selected with weights inversely proportional to their
    number of distinct values in the node: a categorical column with a
    handful of categories carries as much (or more) splitting signal as
    a high-cardinality numeric one, and without the weighting it would
    almost never be drawn on mixed-modality data -- leaving rare
    categories unisolated. Constant columns are never selected.
    """
    n_idx = len(indices)
    if n_idx <= 1 or depth >= max_depth:
        return _Node(size=n_idx)

    n_cols = len(cols)
    weights = np.array(
        [1.0 / count if count > 1 else 0.0
         for count in (_distinct_count(cols[k], indices)
                       for k in range(n_cols))])
    if not weights.any():
        # every column is constant on these points: nothing can split
        return _Node(size=n_idx)
    weights /= weights.sum()
    ref_weights = {}

    for _ in range(_MAX_SPLIT_RETRIES):
        feature = int(rng.choice(n_cols, p=weights))
        if feature not in ref_weights:
            ref_weights[feature] = _reference_weights(cols[feature],
                                                      indices)
        rw = ref_weights[feature]
        p_i = indices[int(rng.choice(n_idx, p=rw))]
        q_i = indices[int(rng.choice(n_idx, p=rw))]
        if p_i == q_i:
            continue
        metric = metrics[feature]
        values = cols[feature]
        p, q = values[p_i], values[q_i]
        projections = metric.project(values, indices, p, q)
        lo = float(projections.min())
        hi = float(projections.max())
        if hi - lo <= 0:
            # every point projects to the same position on this column
            continue
        threshold = float(rng.uniform(lo, hi))
        left_mask = projections <= threshold
        left_idx = [indices[i] for i in np.nonzero(left_mask)[0]]
        right_idx = [indices[i] for i in np.nonzero(~left_mask)[0]]
        if not left_idx or not right_idx:
            continue
        return _Node(
            feature=feature, p=p, q=q, threshold=threshold,
            left=_build_tree(cols, metrics, left_idx, depth + 1,
                             max_depth, rng),
            right=_build_tree(cols, metrics, right_idx, depth + 1,
                              max_depth, rng),
            size=n_idx)

    # no usable split on any tried column: turn this node into a leaf
    return _Node(size=n_idx)


def _tree_path_lengths(tree, cols, metrics, n_rows):
    """Root-to-leaf path length of every row under one tree.

    Following the reference, a leaf contributes ``depth + c(size)`` when
    it holds more than one training point (the harmonic correction for
    the splits that would still be needed to isolate them).
    """
    h = np.zeros(n_rows, dtype=float)
    frontier = [(tree, np.arange(n_rows, dtype=int), 0)]
    while frontier:
        node, idx, depth = frontier.pop()
        if node.left is None:
            h[idx] = depth + _average_path_length(node.size)
            continue
        projections = metrics[node.feature].project(
            cols[node.feature], idx, node.p, node.q)
        left_mask = projections <= node.threshold
        frontier.append((node.left, idx[left_mask], depth + 1))
        frontier.append((node.right, idx[~left_mask], depth + 1))
    return h


class _ReferenceNode(object):
    """Node of a numeric-path tree mirroring the pinned RSIF reference.

    A leaf stores the final path length (depth plus the harmonic
    correction for its remaining points); an internal node stores the
    feature subsample and reference objects that define its projection.
    """

    __slots__ = ("selected_features", "p", "q", "split",
                 "left", "right", "leaf_path")

    def __init__(self, leaf_path=0.0, selected_features=None, p=None,
                 q=None, split=None, left=None, right=None):
        self.selected_features = selected_features
        self.p = p
        self.q = q
        self.split = split
        self.left = left
        self.right = right
        self.leaf_path = leaf_path


def _reference_leaf(depth, size):
    return _ReferenceNode(
        leaf_path=depth + (_average_path_length(size) if size > 1 else 0.0))


def _build_reference_tree(X, depth, max_depth, rng):
    """Build one tree exactly as the pinned RSIF reference does.

    Per node the reference draws, in order: a feature among the ones
    carrying unique values, a distance index, a pair of reference
    objects, then -- inside its ``SelectiveDistance.project`` -- the
    number of subsampled features, the subsample itself, and finally a
    uniform random split point between the extreme projections. On the
    numeric path the reference objects are overridden with the most
    similar pair of the node (argmin distance = argmax of ``-X X^T``).
    """
    n_rows = X.shape[0]
    if depth >= max_depth or n_rows <= 1:
        return _reference_leaf(depth, n_rows)
    if np.unique(X.astype(np.float32), axis=0).shape[0] <= 1:
        # no column separates the node: the reference turns it into a leaf
        return _reference_leaf(depth, n_rows)

    # reference RNG stream: single numeric feature, single distance,
    # random pair of reference objects (overridden below, but the draws
    # happen and must be preserved)
    rng.choice(np.array([0]), size=1)
    rng.randint(0, 1)
    rng.choice(np.arange(n_rows), size=2, replace=False)
    n_selected = rng.randint(2, 3)  # SelectiveDistance(min_n=2, max_n=2)
    selected_features = rng.choice(X.shape[1], n_selected, replace=False)

    Xs = X[:, selected_features]
    similarity = -np.matmul(Xs, Xs.T, dtype=np.float64)
    # a most-similar *pair* is two distinct objects; the reference's
    # unrestricted argmax can return the diagonal (i == j), overriding
    # p with q itself: every projection becomes 0, the split degenerates
    # and the whole node collapses into a leaf, leaving the forest with
    # almost no structure (on the decision_function regression below,
    # 29 of 50 trees were single root leaves). Excluding self-pairs
    # keeps the override in the spirit of the reference's pair
    # strategies, which always select two distinct objects.
    np.fill_diagonal(similarity, -np.inf)
    best_i, best_j = np.unravel_index(np.argmax(similarity), similarity.shape)
    p = X[best_i]
    q = X[best_j]
    projections = Xs @ (p[selected_features] - q[selected_features])
    split = rng.uniform(low=float(projections.min()),
                        high=float(projections.max()), size=1)

    left_local = np.nonzero(projections - split <= 0)[0]
    right_local = np.setdiff1d(np.arange(n_rows), left_local)
    if left_local.shape[0] == 0 or right_local.shape[0] == 0:
        return _reference_leaf(depth, n_rows)

    node = _ReferenceNode(
        selected_features=selected_features,
        p=p[selected_features], q=q[selected_features],
        split=float(split[0]))
    node.left = _build_reference_tree(X[left_local], depth + 1,
                                      max_depth, rng)
    node.right = _build_reference_tree(X[right_local], depth + 1,
                                       max_depth, rng)
    return node


def _reference_tree_path_lengths(tree, X):
    """Path lengths of all rows under one reference-built tree."""
    n_rows = X.shape[0]
    h = np.zeros(n_rows, dtype=float)
    frontier = [(tree, np.arange(n_rows, dtype=int))]
    while frontier:
        node, idx = frontier.pop()
        if node.left is None:
            h[idx] = node.leaf_path
            continue
        projections = X[idx][:, node.selected_features] @ (node.p - node.q)
        left_mask = projections <= node.split
        frontier.append((node.left, idx[left_mask]))
        frontier.append((node.right, idx[~left_mask]))
    return h


class RSIF(BaseDetector):
    """Random Similarity Isolation Forests (RSIF) detector.

    RSIF isolates observations by projecting them, at every tree node,
    onto a random line defined by two reference objects measured with the
    distance function of a randomly selected column. Because each column
    carries its own distance, the detector handles datasets mixing
    numeric, categorical, and arbitrary structured columns without
    pre-encoding. See :cite:`chwalczynski2025rsif` for details.

    Like Isolation Forest, anomalies need fewer splits to be isolated and
    thus receive shorter average path lengths. The reported score follows
    the PyOD convention: the higher, the more anomalous.

    Parameters
    ----------
    distances : list, optional (default=None)
        One entry per column of X. Each entry may be:

            - None: use the default distance, i.e., euclidean for numeric
              values and :func:`hamming_distance` otherwise;
            - a callable ``d(a, b)`` computing the distance between two
              values of that column (wrapped in :class:`SelectiveDistance`);
            - a :class:`DistanceMixin` instance, e.g.,
              :class:`PrecomputedDistance`, reading a precomputed matrix.

    n_estimators : int, optional (default=100)
        The number of base estimators (trees) in the ensemble.

    max_samples : int, float, or "auto", optional (default="auto")
        The number of samples to draw from X to train each tree.

            - If int, then draw `max_samples` samples.
            - If float in (0, 1], then draw `max_samples * n_samples`.
            - If "auto", then `max_samples=min(256, n_samples)`.

    contamination : float in (0., 0.5), optional (default=0.1)
        The amount of contamination of the data set, i.e., the proportion
        of outliers in the data set. Used when fitting to define the
        threshold on the decision function.

    bootstrap : bool, optional (default=False)
        If True, individual trees are fit on random subsets of the
        training data sampled with replacement. If False, sampling
        without replacement is performed.

    n_jobs : int, optional (default=None)
        The number of jobs to run in parallel for both `fit` and
        `decision_function`. None means 1 unless in a joblib context.
        Custom distance callables must be picklable when n_jobs != 1.

    random_state : int, RandomState instance or None, optional
        (default=None)
        If int, random_state is the seed used by the random number
        generator; If RandomState instance, random_state is the random
        number generator; If None, the random number generator is the
        RandomState instance used by `np.random`. Note: on plain numeric
        matrices the pinned reference implementation seeds tree ``i``
        with its index, so this parameter is consumed on the
        mixed-modality path only.

    verbose : bool or int, optional (default=False)
        Controls the verbosity of the tree building process.

    Attributes
    ----------
    trees_ : list of _Node
        The collection of fitted trees.

    max_samples_ : int
        The actual subsample size used to train each tree.

    n_columns_ : int
        The number of columns seen during fit.

    decision_scores_ : numpy array of shape (n_samples,)
        The outlier scores of the training data.
        The higher, the more abnormal. Outliers tend to have higher
        scores. This value is available once the detector is fitted.

    threshold_ : float
        The threshold is based on ``contamination``. It is the
        ``n_samples * contamination`` most abnormal samples in
        ``decision_scores_``. The threshold is calculated for generating
        binary outlier labels.

    labels_ : numpy array of shape (n_samples,)
        The binary labels of the training data. 0 stands for inliers
        and 1 for outliers/anomalies. It is generated by applying
        ``threshold_`` on ``decision_scores_``.
    """

    def __init__(self, distances=None,
                 n_estimators=100,
                 max_samples="auto",
                 contamination=0.1,
                 bootstrap=False,
                 n_jobs=None,
                 random_state=None,
                 verbose=False):
        super(RSIF, self).__init__(contamination=contamination)
        self.distances = distances
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y=None):
        """Fit detector. y is ignored in unsupervised methods.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features) or list of arrays
            The input samples. A standard numeric data matrix, or a list
            of column arrays for mixed-modality data (one array per
            column; column values may be of any type matched by the
            corresponding distance).

        y : Ignored
            Not used, present for API consistency by convention.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        cols = _to_columns(X)
        n_samples = cols[0].shape[0]
        self._set_n_classes(y)

        psi = _resolve_max_samples(self.max_samples, n_samples)
        max_depth = int(np.ceil(np.log2(psi)))

        if self.verbose:
            print("RSIF: fitting %d trees on %d samples with subsample "
                  "size %d" % (self.n_estimators, n_samples, psi))

        # Plain numeric matrices follow the pinned RSIF reference
        # algorithm; mixed-modality column lists keep the per-column
        # distances engine below.
        use_reference = (self.distances is None
                         and isinstance(X, np.ndarray) and X.ndim == 2
                         and X.shape[1] >= 2)
        if use_reference:
            X = check_array(X)
            self.metrics_ = None
            trees = self._fit_reference_forest(X, psi, max_depth)
        else:
            metrics = _resolve_metrics(cols, self.distances)
            trees = self._fit_column_forest(cols, metrics, n_samples,
                                            psi, max_depth)
            self.metrics_ = metrics

        self.trees_ = trees
        self.n_columns_ = len(cols)
        self.max_samples_ = psi
        self.reference_engine_ = use_reference

        # PyOD convention: outliers get higher scores. A short average
        # path length means easy isolation, i.e., a score close to 1.
        path_lengths = self._forest_path_lengths(X, cols, n_samples)
        self.decision_scores_ = self._score_from_paths(path_lengths)
        self._process_decision_scores()
        return self

    def _fit_reference_forest(self, X, psi, max_depth):
        """Numeric-path forest, tree i seeded with i as in the reference.

        The pinned reference derives every tree's RandomState from its
        index and draws the tree's subsample from that same stream; the
        forest-level ``random_state`` is intentionally not consumed so
        that fitted forests stay comparable with the reference.
        """

        def _grow(tree_idx):
            tree_rng = np.random.RandomState(tree_idx)
            indices = tree_rng.choice(X.shape[0], size=psi,
                                      replace=self.bootstrap)
            return _build_reference_tree(X[indices], 0, max_depth, tree_rng)

        if self.n_jobs in (None, 1):
            return [_grow(i) for i in range(self.n_estimators)]
        return Parallel(n_jobs=self.n_jobs)(
            delayed(_grow)(i) for i in range(self.n_estimators))

    def _fit_column_forest(self, cols, metrics, n_samples, psi, max_depth):
        """Mixed-modality forest driven by per-column distances."""
        # per-tree seeds drawn up front so the forest stays identical
        # regardless of n_jobs
        rng = check_random_state(self.random_state)
        tree_seeds = rng.randint(np.iinfo(np.int32).max,
                                 size=self.n_estimators)

        def _grow(seed):
            tree_rng = np.random.RandomState(seed)
            indices = _subsample_indices(tree_rng, n_samples, psi,
                                         self.bootstrap)
            return _build_tree(cols, metrics, indices, 0, max_depth,
                               tree_rng)

        if self.n_jobs in (None, 1):
            return [_grow(seed) for seed in tree_seeds]
        return Parallel(n_jobs=self.n_jobs)(
            delayed(_grow)(seed) for seed in tree_seeds)

    def decision_function(self, X):
        """Predict raw anomaly score of X using the fitted detector.

        The anomaly score of an input sample is computed based on the
        fitted detector. For consistency, outliers are assigned with
        higher anomaly scores.

        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features) or list of arrays
            The input samples, in the same layout used at fit time.

        Returns
        -------
        anomaly_scores : numpy array of shape (n_samples,)
            The anomaly score of the input samples.
        """
        check_is_fitted(self, ['decision_scores_', 'threshold_', 'labels_'])
        cols = _to_columns(X)
        if len(cols) != self.n_columns_:
            raise ValueError("X has %d columns but RSIF was fitted with %d"
                             % (len(cols), self.n_columns_))
        n_samples = cols[0].shape[0]
        if self.reference_engine_:
            X = check_array(X)
        else:
            X = None
        path_lengths = self._forest_path_lengths(X, cols, n_samples)
        return self._score_from_paths(path_lengths)

    def _forest_path_lengths(self, X, cols, n_samples):
        """Per-tree path lengths of all rows under the forest."""
        if self.reference_engine_:
            trees = self.trees_
            if self.n_jobs in (None, 1):
                per_tree = [_reference_tree_path_lengths(tree, X)
                            for tree in trees]
            else:
                per_tree = Parallel(n_jobs=self.n_jobs)(
                    delayed(_reference_tree_path_lengths)(tree, X)
                    for tree in trees)
            return per_tree
        if self.n_jobs in (None, 1):
            per_tree = [_tree_path_lengths(tree, cols, self.metrics_,
                                           n_samples)
                        for tree in self.trees_]
        else:
            per_tree = Parallel(n_jobs=self.n_jobs)(
                delayed(_tree_path_lengths)(tree, cols, self.metrics_,
                                            n_samples)
                for tree in self.trees_)
        return per_tree

    def _score_from_paths(self, per_tree_path_lengths):
        """Convert per-tree path lengths into PyOD anomaly scores.

        Following the reference, the forest path length of a point is
        the mean over trees, and its score is ``2 ** (-h / c(psi))``
        with the harmonic correction of the subsample size.
        """
        psi = self.max_samples_
        c_psi = _average_path_length(psi)
        if c_psi <= 0:
            c_psi = 1.0
        mean_paths = np.mean(per_tree_path_lengths, axis=0)
        scores = 2.0 ** (-mean_paths / c_psi)
        # c(n) can turn negative in degenerate reference edge cases;
        # clip so PyOD's [0, 1] score contract always holds
        return np.minimum(scores.ravel(), 1.0)

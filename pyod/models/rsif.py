# -*- coding: utf-8 -*-
"""Random Similarity Isolation Forests (RSIF) outlier detector.

RSIF extends the isolation principle to datasets whose columns may be of
arbitrary data types (numeric, categorical, sequences, ...). Instead of
splitting on raw feature values, each tree node projects the data points
onto a random line defined by two reference objects, where the projection
is measured with the distance function of a randomly selected column.
See :cite:`chwalczynski2025rsif` for details.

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
    """c(n) adjustment of Isolation Forest (harmonic correction).

    c(n) = 2 * H(n - 1) - 2 * (n - 1) / n, with H(i) ~= ln(i) + Euler's
    constant.
    """
    if n <= 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + _EULER_GAMMA) \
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


def _build_tree(cols, metrics, indices, depth, max_depth, rng):
    """Recursively build one RSIF tree on the given sample indices.

    At every internal node a random column and two random reference
    points p, q are drawn; points are projected with that column's
    distance as ``d(p, x) - d(q, x)`` and split at the midpoint of the
    two extreme projections.
    """
    n_idx = len(indices)
    if n_idx <= 1 or depth >= max_depth:
        return _Node(size=n_idx)

    n_cols = len(cols)
    for _ in range(_MAX_SPLIT_RETRIES):
        feature = rng.randint(n_cols)
        p_i = indices[rng.randint(n_idx)]
        q_i = indices[rng.randint(n_idx)]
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
        threshold = (lo + hi) / 2.0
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
    """Root-to-leaf path length of every row under one tree."""
    h = np.zeros(n_rows, dtype=float)
    frontier = [(tree, np.arange(n_rows, dtype=int), 0)]
    while frontier:
        node, idx, depth = frontier.pop()
        if node.left is None:
            h[idx] = depth
            continue
        projections = metrics[node.feature].project(
            cols[node.feature], idx, node.p, node.q)
        left_mask = projections <= node.threshold
        frontier.append((node.left, idx[left_mask], depth + 1))
        frontier.append((node.right, idx[~left_mask], depth + 1))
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
        RandomState instance used by `np.random`.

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

        metrics = _resolve_metrics(cols, self.distances)
        psi = _resolve_max_samples(self.max_samples, n_samples)
        max_depth = int(np.ceil(np.log2(psi))) if psi > 1 else 0

        # per-tree seeds drawn up front so the forest stays identical
        # regardless of n_jobs
        rng = check_random_state(self.random_state)
        tree_seeds = rng.randint(np.iinfo(np.int32).max,
                                 size=self.n_estimators)

        if self.verbose:
            print("RSIF: fitting %d trees on %d samples with subsample "
                  "size %d" % (self.n_estimators, n_samples, psi))

        def _grow(seed):
            tree_rng = np.random.RandomState(seed)
            indices = _subsample_indices(tree_rng, n_samples, psi,
                                         self.bootstrap)
            return _build_tree(cols, metrics, indices, 0, max_depth,
                               tree_rng)

        if self.n_jobs in (None, 1):
            trees = [_grow(seed) for seed in tree_seeds]
        else:
            trees = Parallel(n_jobs=self.n_jobs)(
                delayed(_grow)(seed) for seed in tree_seeds)

        self.trees_ = trees
        self.metrics_ = metrics
        self.n_columns_ = len(cols)
        self.max_samples_ = psi

        # PyOD convention: outliers get higher scores. A short average
        # path length means easy isolation, i.e., a score close to 1.
        path_lengths = self._forest_path_lengths(cols, n_samples)
        self.decision_scores_ = self._score_from_paths(path_lengths)
        self._process_decision_scores()
        return self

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
        path_lengths = self._forest_path_lengths(cols, n_samples)
        return self._score_from_paths(path_lengths)

    def _forest_path_lengths(self, cols, n_samples):
        """Average per-tree path lengths of all rows under the forest."""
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

        Each tree contributes 2 ** (-h(x) / c(psi)), exactly as in
        Isolation Forest; the forest score is the mean over trees.
        """
        psi = self.max_samples_
        c_psi = _average_path_length(psi)
        scores = np.mean(
            [2.0 ** (-h / c_psi) for h in per_tree_path_lengths], axis=0)
        return scores.ravel()

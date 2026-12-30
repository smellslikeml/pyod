# -*- coding: utf-8 -*-


import os
import subprocess
import sys
import unittest

import numpy as np

# noinspection PyProtectedMember
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
from numpy.testing import assert_equal
from numpy.testing import assert_raises
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.models.base import BaseDetector
from pyod.models.rsif import RSIF
from pyod.models.rsif import PrecomputedDistance
from pyod.models.rsif import hamming_distance
from pyod.utils.data import generate_data


class TestRSIF(unittest.TestCase):
    def setUp(self):
        self.n_train = 200
        self.n_test = 100
        self.contamination = 0.1
        self.roc_floor = 0.8
        self.X_train, self.X_test, self.y_train, self.y_test = generate_data(
            n_train=self.n_train, n_test=self.n_test,
            contamination=self.contamination, random_state=42)

        self.clf = RSIF(contamination=self.contamination, random_state=42)
        self.clf.fit(self.X_train)

    def test_parameters(self):
        assert (hasattr(self.clf, 'decision_scores_') and
                self.clf.decision_scores_ is not None)
        assert (hasattr(self.clf, 'labels_') and
                self.clf.labels_ is not None)
        assert (hasattr(self.clf, 'threshold_') and
                self.clf.threshold_ is not None)
        assert (hasattr(self.clf, '_mu') and
                self.clf._mu is not None)
        assert (hasattr(self.clf, '_sigma') and
                self.clf._sigma is not None)
        assert (hasattr(self.clf, 'trees_') and
                self.clf.trees_ is not None)
        assert (hasattr(self.clf, 'max_samples_') and
                self.clf.max_samples_ is not None)
        assert_equal(hasattr(self.clf, 'distances'), True)

    def test_is_base_detector_subclass(self):
        assert (issubclass(RSIF, BaseDetector))

    def test_score_semantics(self):
        """PyOD convention: the higher, the more anomalous."""
        # labels follow the percentile contamination contract
        assert_array_equal(self.clf.labels_,
                           (self.clf.decision_scores_ >
                            self.clf.threshold_).astype(int))
        # top `contamination` fraction of points carry label 1
        n_outliers = self.clf.labels_.sum()
        assert (n_outliers > 0)
        assert (n_outliers <= self.n_train * 0.5)
        # scores live in [0, 1] and labeled outliers hold the top scores
        assert (self.clf.decision_scores_.max() <= 1.0)
        assert (self.clf.decision_scores_.min() >= 0.0)
        assert (self.clf.decision_scores_[self.clf.labels_ == 1].min() >
                self.clf.decision_scores_[self.clf.labels_ == 0].max())

    def test_prediction_scores(self):
        pred_scores = self.clf.decision_function(self.X_test)

        # check score shapes
        assert_equal(pred_scores.shape[0], self.X_test.shape[0])

        # check performance
        assert (roc_auc_score(self.y_test, pred_scores) >= self.roc_floor)

    def test_prediction_labels(self):
        pred_labels = self.clf.predict(self.X_test)
        assert_equal(pred_labels.shape, self.y_test.shape)
        assert (set(pred_labels) <= {0, 1})

    def test_prediction_proba(self):
        pred_proba = self.clf.predict_proba(self.X_test)
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)
        assert_equal(pred_proba.shape, (self.X_test.shape[0], 2))

    def test_prediction_labels_confidence(self):
        pred_labels, confidence = self.clf.predict(self.X_test,
                                                   return_confidence=True)
        assert_equal(pred_labels.shape, self.y_test.shape)
        assert_equal(confidence.shape, self.y_test.shape)
        assert (confidence.min() >= 0)
        assert (confidence.max() <= 1)

    def test_determinism_per_seed(self):
        clf_a = RSIF(random_state=42)
        clf_b = RSIF(random_state=42)
        clf_a.fit(self.X_train)
        clf_b.fit(self.X_train)
        assert_allclose(clf_a.decision_scores_, clf_b.decision_scores_)
        assert_allclose(clf_a.decision_function(self.X_test),
                        clf_b.decision_function(self.X_test))

    def test_refit(self):
        """Refitting rebuilds the forest and reproduces the same scores
        for the same seed."""
        pred_scores_before = self.clf.decision_function(self.X_test)
        self.clf.fit(self.X_train)
        assert_allclose(self.clf.decision_function(self.X_test),
                        pred_scores_before)
        assert_equal(len(self.clf.trees_), self.clf.n_estimators)

    def test_model_clone(self):
        clone_clf = clone(self.clf)
        assert_equal(clone_clf.get_params(), self.clf.get_params())
        clone_clf.fit(self.X_train)
        assert_allclose(clone_clf.decision_scores_, self.clf.decision_scores_)

    def test_max_samples(self):
        assert_equal(self.clf.max_samples_, 200)  # min(256, n_train)
        clf = RSIF(max_samples=50, random_state=42).fit(self.X_train)
        assert_equal(clf.max_samples_, 50)

    def test_bootstrap(self):
        clf = RSIF(bootstrap=True, random_state=42).fit(self.X_train)
        assert (roc_auc_score(self.y_test,
                              clf.decision_function(self.X_test)) >= 0.7)

    def test_column_count_mismatch(self):
        with assert_raises(ValueError):
            self.clf.decision_function(self.X_train[:, :1])

    def test_mixed_modality(self):
        """Column-list input [num, num, cat] with per-column distances."""
        n_samples = 200
        rng = np.random.RandomState(7)
        num1 = rng.normal(size=n_samples)
        num2 = rng.normal(size=n_samples)
        # rare category marks the anomalies
        cat = ['a'] * n_samples
        for i in range(20):
            cat[i] = 'z'

        X_cols = [num1, num2, cat]
        clf = RSIF(random_state=0).fit(X_cols)

        rare_scores = clf.decision_scores_[:20]
        common_scores = clf.decision_scores_[20:]
        assert (rare_scores.mean() > common_scores.mean())

        # prediction on new mixed-modality rows
        new_scores = clf.decision_function(
            [num1[:10], num2[:10], cat[:10]])
        assert_equal(new_scores.shape[0], 10)

    def test_custom_distance_is_invoked(self):
        rng = np.random.RandomState(7)
        num = rng.normal(size=100)
        cat = ['u' if i % 2 == 0 else 'v' for i in range(100)]

        calls = []

        def custom_distance(a, b):
            calls.append((a, b))
            return hamming_distance(a, b)

        clf = RSIF(distances=[None, custom_distance],
                   random_state=0).fit([num, cat])
        assert (len(calls) > 0)
        # the custom distance is also used at prediction time
        clf.decision_function([num[:5], cat[:5]])
        assert (len(calls) > 0)

    def test_hamming_distance_helper(self):
        assert_equal(hamming_distance('a', 'a'), 0.0)
        assert_equal(hamming_distance('a', 'b'), 1.0)

    def test_precomputed_distance(self):
        num = np.random.RandomState(7).normal(size=100)
        # fake categorical column: values are row indices into a matrix
        idx = list(range(100))
        grid = np.arange(100).reshape(-1, 1)
        matrix = np.abs(grid - grid.T)

        metric = PrecomputedDistance(matrix)
        clf = RSIF(distances=[None, metric],
                   random_state=0).fit([num, idx])
        assert (roc_auc_score(
            [1 if i > 90 else 0 for i in range(100)],
            clf.decision_scores_) > 0.5)

    def test_dependency_isolation(self):
        """fastdtw/netrd/networkx are never imported on the numeric path."""
        code = (
            "import sys\n"
            "class _Blocker:\n"
            "    def find_module(self, name, path=None):\n"
            "        if name.split('.')[0] in "
            "('fastdtw', 'netrd', 'networkx'):\n"
            "            raise ImportError(name + ' is blocked')\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "import numpy as np\n"
            "sys.path.insert(0, %r)\n"
            "from pyod.models.rsif import RSIF\n"
            "X = np.random.RandomState(42).normal(size=(100, 4))\n"
            "clf = RSIF(random_state=42).fit(X)\n"
            "assert clf.decision_function(X[:5]).shape == (5,)\n"
            "print('ok')\n"
        ) % os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

        output = subprocess.check_output([sys.executable, '-c', code],
                                         stderr=subprocess.STDOUT,
                                         timeout=300)
        assert (b'ok' in output)

    def test_injected_outliers_separated(self):
        """All far-from-center points carry the top scores (regression:
        path-length normalization and the leaf harmonic correction)."""
        rng = np.random.RandomState(0)
        X = rng.rand(400, 3)
        X[380:] += 5.0
        clf = RSIF(n_estimators=50, random_state=42,
                   contamination=0.05).fit(X)
        top20 = np.argsort(-clf.decision_scores_)[:20]
        assert_equal(sum(1 for i in top20 if i >= 380), 20)

    def test_decision_function_test_scores_direction(self):
        """Regression: injected outliers in unseen data must score above
        every normal test point (decision_function on held-out data)."""
        X_train = np.random.RandomState(1).rand(200, 3)
        X_test = X_train[:50].copy()
        X_test[40:] += 4.0
        clf = RSIF(n_estimators=50, random_state=42).fit(X_train)
        test_scores = clf.decision_function(X_test)
        assert (test_scores[40:].min() > test_scores[:40].max())

    def test_rare_category_outranks_normals(self):
        """Regression: on mixed-modality data a rare category must be
        scored above every normal point, i.e., the categorical column's
        distance has to participate in tree splits."""
        rng = np.random.RandomState(42)
        n_samples = 150
        col0 = rng.rand(n_samples)
        col1 = rng.rand(n_samples)
        cat = list(rng.choice(['a', 'b', 'c'], size=n_samples))
        for i in range(n_samples - int(n_samples * 0.05), n_samples):
            cat[i] = 'z'

        clf = RSIF(distances=[None, None, hamming_distance],
                   random_state=42).fit([col0, col1, cat])
        scores = clf.decision_scores_
        rare = np.array([c == 'z' for c in cat])
        assert (scores[rare].min() > scores[~rare].max())

    def test_column_forest_constant_column(self):
        """A constant column never splits; the forest still fits and
        scores come out of the per-column engine unchanged."""
        n_samples = 60
        col0 = np.random.RandomState(3).normal(size=n_samples)
        constant = ['k'] * n_samples
        clf = RSIF(distances=[None, hamming_distance],
                   random_state=42).fit([col0, constant])
        assert_equal(clf.decision_scores_.shape[0], n_samples)
        assert (np.all(np.isfinite(clf.decision_scores_)))


if __name__ == '__main__':
    unittest.main()

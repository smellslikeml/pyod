# -*- coding: utf-8 -*-


import os
import sys
import unittest

import numpy as np
from numpy.testing import assert_equal
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.metrics import roc_auc_score

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.models.iforest import IForest
from pyod.models.copod import COPOD
from pyod.models.rpca_forest import RPCAForest
from pyod.utils.data import generate_data
from pyod.utils.utility import standardizer


def _collect_leaves(root):
    """Walk a fitted RPCA tree and return its leaves."""
    leaves = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_leaf:
            leaves.append(node)
        else:
            stack.append(node.left)
            stack.append(node.right)
    return leaves


class TestRPCAForest(unittest.TestCase):
    def setUp(self):
        self.n_train = 200
        self.n_test = 100
        self.contamination = 0.1
        self.roc_floor = 0.6
        self.X_train, self.X_test, self.y_train, self.y_test = generate_data(
            n_train=self.n_train, n_test=self.n_test,
            contamination=self.contamination, random_state=42)

        self.clf = RPCAForest(n_estimators=20,
                              contamination=self.contamination,
                              random_state=42)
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
                len(self.clf.trees_) == self.clf.n_estimators)
        assert (hasattr(self.clf, 'max_depths_') and
                len(self.clf.max_depths_) == self.clf.n_estimators)

    def test_train_scores(self):
        assert_equal(len(self.clf.decision_scores_), self.X_train.shape[0])

    def test_prediction_scores(self):
        pred_scores = self.clf.decision_function(self.X_test)

        # check score shapes
        assert_equal(pred_scores.shape[0], self.X_test.shape[0])

        # check performance
        assert (roc_auc_score(self.y_test, pred_scores) >= self.roc_floor)

    def test_prediction_labels(self):
        pred_labels = self.clf.predict(self.X_test)
        assert_equal(pred_labels.shape, self.y_test.shape)

    def test_prediction_proba(self):
        pred_proba = self.clf.predict_proba(self.X_test)
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)

    def test_prediction_proba_linear(self):
        pred_proba = self.clf.predict_proba(self.X_test, method='linear')
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)

    def test_prediction_proba_unify(self):
        pred_proba = self.clf.predict_proba(self.X_test, method='unify')
        assert (pred_proba.min() >= 0)
        assert (pred_proba.max() <= 1)

    def test_prediction_proba_parameter(self):
        from numpy.testing import assert_raises
        with assert_raises(ValueError):
            self.clf.predict_proba(self.X_test, method='something')

    def test_fit_predict(self):
        pred_labels = self.clf.fit_predict(self.X_train)
        assert_equal(pred_labels.shape, self.y_train.shape)

    def test_fit_predict_score(self):
        self.clf.fit_predict_score(self.X_test, self.y_test)
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='roc_auc_score')
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='prc_n_score')
        from numpy.testing import assert_raises
        with assert_raises(NotImplementedError):
            self.clf.fit_predict_score(self.X_test, self.y_test,
                                       scoring='something')

    def test_model_clone(self):
        clone_clf = clone(self.clf)

    def test_contamination_labels(self):
        """labels_ threshold consistent with contamination."""
        expected_outliers = int(self.n_train * self.contamination)
        n_outliers = int(np.sum(self.clf.labels_))
        # percentile threshold yields at least the contamination fraction
        assert (n_outliers >= expected_outliers)
        assert (n_outliers <= expected_outliers + 1)
        assert (self.clf.decision_scores_[self.clf.labels_ == 1].min()
                >= self.clf.threshold_)

    def test_injected_outliers_monotonicity(self):
        """Smoke test: injected outliers score higher than blob median."""
        rng = np.random.RandomState(42)
        blobs = rng.normal(loc=0.0, scale=1.0, size=(300, 5))
        outliers = rng.normal(loc=12.0, scale=1.0, size=(30, 5))
        X = np.vstack([blobs, outliers])

        clf = RPCAForest(n_estimators=20, random_state=42)
        clf.fit(blobs)
        scores = clf.decision_function(X)

        assert_equal(scores.shape, (330,))
        blob_median = np.median(clf.decision_scores_)
        assert (np.mean(scores[300:] > blob_median) > 0.9)
        assert (np.median(scores[300:]) > np.median(scores[:300]))

    def test_single_tree_manual_partition_and_depth_term(self):
        """A single tree with leaf_size=2 partitions all points and the
        depth term equals 1 - depth / max_depth by manual count."""
        X = np.random.RandomState(7).normal(size=(12, 4))
        clf = RPCAForest(n_estimators=1, n_components=3, leaf_size=2,
                         random_state=7)
        clf.fit(X)

        tree = clf.trees_[0]
        max_depth = clf.max_depths_[0]
        leaves = _collect_leaves(tree)

        # every training point is stored in exactly one leaf, i.e. the
        # leaves partition all points
        stored = np.vstack([leaf.points for leaf in leaves])
        assert_equal(np.sort(stored, axis=0), np.sort(X, axis=0))
        assert (sum(leaf.points.shape[0] for leaf in leaves) == X.shape[0])

        # score matches P(q) * mu_dist(q) for a single tree, with the depth
        # and the reached leaf recounted by walking each query down the tree
        for i in range(X.shape[0]):
            node = tree
            depth = 0
            while not node.is_leaf:
                projected = (X[i] - node.mean) @ node.components.T
                below = np.count_nonzero(projected < node.thresholds)
                node = node.left if 2 * below > len(node.thresholds) \
                    else node.right
                depth += 1
            expected_p = 1.0 - depth / max_depth
            if node.points.shape[0] >= 2:
                expected_mu = np.mean(
                    np.linalg.norm(node.points - X[i], axis=1))
            else:
                expected_mu = 0.0
            assert abs(expected_p * expected_mu
                       - clf.decision_scores_[i]) < 1e-12

    def test_random_state_determinism(self):
        clf1 = RPCAForest(n_estimators=5, random_state=42)
        clf1.fit(self.X_train)
        clf2 = RPCAForest(n_estimators=5, random_state=42)
        clf2.fit(self.X_train)
        assert (np.allclose(clf1.decision_scores_, clf2.decision_scores_))


class TestRPCAForestBenchmark(unittest.TestCase):
    """Slow benchmark: compare ROC-AUC against IForest and COPOD on
    sklearn datasets. Skipped unless PYOD_RUN_SLOW_TESTS is set; the fast
    suite above does not depend on it."""

    @unittest.skipIf(not os.environ.get('PYOD_RUN_SLOW_TESTS'),
                     'slow benchmark; set PYOD_RUN_SLOW_TESTS=1 to run')
    def test_benchmark_against_iforest_copod(self):
        datasets = [load_wine(), load_breast_cancer()]
        for dataset in datasets:
            X = standardizer(dataset.data)
            rng = np.random.RandomState(42)
            outliers = rng.normal(loc=3.0, scale=1.0,
                                  size=(max(10, X.shape[0] // 20), X.shape[1]))
            X = np.vstack([X, outliers])
            y = np.hstack([np.zeros(X.shape[0] - outliers.shape[0]),
                           np.ones(outliers.shape[0])])

            auc_rpca = roc_auc_score(y, RPCAForest(
                n_estimators=20, random_state=42).fit(X).decision_scores_)
            auc_if = roc_auc_score(y, IForest(
                random_state=42).fit(X).decision_scores_)
            auc_copod = roc_auc_score(y, COPOD().fit(X).decision_scores_)

            # informational comparison, not a gate on the fast tests
            print('RPCAForest AUC=%.3f vs IForest=%.3f COPOD=%.3f' %
                  (auc_rpca, auc_if, auc_copod))
            assert (auc_rpca > 0.5)


if __name__ == '__main__':
    unittest.main()

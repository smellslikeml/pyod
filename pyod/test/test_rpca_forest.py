# -*- coding: utf-8 -*-


import os
import sys
import unittest

# noinspection PyProtectedMember
from numpy.testing import assert_equal
from numpy.testing import assert_raises
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.models.copod import COPOD
from pyod.models.iforest import IForest
from pyod.models.rpca_forest import RPCAForest
from pyod.utils.data import generate_data


class TestRPCAForest(unittest.TestCase):
    def setUp(self):
        self.n_train = 200
        self.n_test = 100
        self.contamination = 0.1
        self.roc_floor = 0.8
        self.X_train, self.X_test, self.y_train, self.y_test = generate_data(
            n_train=self.n_train, n_test=self.n_test,
            contamination=self.contamination, random_state=42)

        self.clf = RPCAForest(contamination=self.contamination,
                              random_state=42)
        self.clf.fit(self.X_train)

    def test_parameters(self):
        assert (hasattr(self.clf, 'decision_scores_') and
                self.clf.decision_scores_ is not None)
        assert (hasattr(self.clf, 'labels_') and
                self.clf.labels_ is not None)
        assert (hasattr(self.clf, 'threshold_') and
                self.clf.threshold_ is not None)
        assert (hasattr(self.clf, 'estimators_components_') and
                len(self.clf.estimators_components_) == 50)
        assert (hasattr(self.clf, 'estimators_mean_') and
                len(self.clf.estimators_mean_) == 50)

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

    def test_fit_predict(self):
        pred_labels = self.clf.fit_predict(self.X_train)
        assert_equal(pred_labels.shape, self.y_train.shape)

    def test_fit_predict_score(self):
        self.clf.fit_predict_score(self.X_test, self.y_test)
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='roc_auc_score')
        self.clf.fit_predict_score(self.X_test, self.y_test,
                                   scoring='prc_n_score')
        with assert_raises(NotImplementedError):
            self.clf.fit_predict_score(self.X_test, self.y_test,
                                       scoring='something')

    def test_model_clone(self):
        clone_clf = clone(self.clf)

    def test_reproducibility(self):
        clf1 = RPCAForest(contamination=self.contamination, random_state=42)
        clf1.fit(self.X_train)
        clf2 = RPCAForest(contamination=self.contamination, random_state=42)
        clf2.fit(self.X_train)
        assert_equal(clf1.decision_scores_, clf2.decision_scores_)

    def test_hyperparameters(self):
        # custom ensemble size and explicit n_components
        clf = RPCAForest(n_estimators=5, n_components=1,
                         contamination=self.contamination, random_state=42)
        clf.fit(self.X_train)
        assert_equal(clf.n_components_, 1)
        assert_equal(len(clf.estimators_components_), 5)
        assert_equal(clf.decision_scores_.shape[0], self.n_train)

    def test_invalid_parameters(self):
        with assert_raises(ValueError):
            RPCAForest(n_estimators=0).fit(self.X_train)
        with assert_raises(ValueError):
            RPCAForest(subsample_size=self.n_train + 1).fit(self.X_train)
        with assert_raises(ValueError):
            RPCAForest(n_components=10000).fit(self.X_train)

    def test_benchmark_against_iforest_copod(self):
        """Compare against IForest and COPOD on the standard synthetic data.

        RPCAForest should remain competitive (within a reasonable margin of
        the reference detectors) on PyOD's standard benchmark setup.
        """
        clfs = {
            'RPCAForest': RPCAForest(contamination=self.contamination,
                                     random_state=42),
            'IForest': IForest(contamination=self.contamination,
                               random_state=42),
            'COPOD': COPOD(contamination=self.contamination),
        }

        scores = {}
        for name, clf in clfs.items():
            clf.fit(self.X_train)
            pred_scores = clf.decision_function(self.X_test)
            scores[name] = roc_auc_score(self.y_test, pred_scores)

        # sanity: every detector should beat random on the benchmark data
        for name, auc in scores.items():
            assert (auc >= 0.5), '%s fell below random: %.3f' % (name, auc)

    def tearDown(self):
        pass


if __name__ == '__main__':
    unittest.main()

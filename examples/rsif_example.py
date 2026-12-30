# -*- coding: utf-8 -*-
"""Example of using Random Similarity Isolation Forests (RSIF)
for outlier detection on numeric and mixed-modality data
"""
from __future__ import division
from __future__ import print_function

import os
import sys

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname("__file__"), '..')))

from pyod.models.rsif import RSIF, hamming_distance
from pyod.utils.data import evaluate_print, generate_data

if __name__ == "__main__":
    contamination = 0.1  # percentage of outliers

    # # [#1] numeric data: a standard 2D matrix, euclidean per column
    X_train, X_test, y_train, y_test = generate_data(
        n_train=200, n_test=100, n_features=2,
        contamination=contamination, random_state=42)

    clf = RSIF(random_state=42)
    clf.fit(X_train)

    print("\nRSIF on Training Data (numeric):")
    evaluate_print('RSIF', y_train, clf.decision_scores_)
    print("\nRSIF on Test Data (numeric):")
    evaluate_print('RSIF', y_test, clf.decision_function(X_test))

    # # [#2] mixed-modality data: list of column arrays [num, num, cat];
    # # categorical values are compared with hamming_distance
    rng = __import__('numpy').random.RandomState(7)
    X_mixed = [rng.normal(size=200),
               rng.normal(size=200),
               ['rare' if i < 20 else 'common' for i in range(200)]]

    clf_mixed = RSIF(distances=[None, None, hamming_distance],
                     random_state=42).fit(X_mixed)
    print("\nRSIF on Mixed-Modality Data:")
    print("mean score of rare-category points:",
          clf_mixed.decision_scores_[:20].mean())
    print("mean score of common-category points:",
          clf_mixed.decision_scores_[20:].mean())

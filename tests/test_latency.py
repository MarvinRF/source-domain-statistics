import numpy as np

from experiments.granularity import latency as L


def test_merge_max_keeps_each_id_at_its_best_score():
    scores = np.array([[0.9, 0.5, 0.1], [0.8, 0.7, 0.0]])
    ids = np.array([[1, 2, -1], [2, 3, 1]])
    np.testing.assert_array_equal(L.merge_max(scores, ids, k=3), [1, 2, 3])
    np.testing.assert_array_equal(L.top(np.array([0.1, 0.9, 0.5]), k=2), [1, 2])

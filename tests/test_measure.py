import numpy as np

from embedding_tax.measure import bootstrap_ci, paired_diff, per_query, ranks


def test_ranks_basic():
    s = np.array([[0.9, 0.1, 0.5], [0.2, 0.3, 0.8]])
    assert ranks(s, np.array([0, 1])).tolist() == [1, 2]


def test_ties_are_pessimistic():
    s = np.ones((1, 4))
    assert ranks(s, np.array([2])).tolist() == [4]


def test_metrics():
    m = per_query(np.array([1, 3, 12]))
    assert m["hit1"].tolist() == [1, 0, 0]
    assert m["hit5"].tolist() == [1, 1, 0]
    assert np.allclose(m["mrr10"], [1, 1 / 3, 0])


def test_bootstrap_constant_and_paired():
    x = np.ones(50)
    assert bootstrap_ci(x) == (1.0, 1.0, 1.0)
    d, lo, hi = paired_diff(np.zeros(50), x)
    assert d == lo == hi == -1.0

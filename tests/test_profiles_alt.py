import numpy as np

from acw.corrections import l2_normalize
from acw.evaluation.ranking import top_k
from experiments.granularity import profiles_alt as P


def _unit(n):
    return l2_normalize(np.random.default_rng(n).normal(size=(n, 8)) + 0.3)


def test_recency_with_a_huge_half_life_is_the_mean_and_a_small_one_the_last_book():
    x = _unit(6)
    np.testing.assert_allclose(P.recency_mean(x, 1e9), x.mean(0), atol=1e-6)
    np.testing.assert_allclose(P.recency_mean(x, 1e-3), x[-1], atol=1e-6)


def test_maxsim_and_kcent_with_one_book_are_cosine():
    items, q = _unit(40), _unit(3)
    ref = top_k(q, items, 10)
    np.testing.assert_array_equal(P.max_rank([v[None] for v in q], items, 10), ref)
    cents = [P.centroids(v[None]) for v in q]
    np.testing.assert_array_equal(P.max_rank(cents, items, 10), ref)


def test_max_rank_takes_the_best_vector_of_each_user():
    items, books = _unit(40), _unit(5)
    got = P.max_rank([books[:2], books[2:]], items, 5)
    for row, v in zip(got, (books[:2], books[2:]), strict=True):
        np.testing.assert_array_equal(row, np.argsort(-(v @ items.T).max(0))[:5])
    assert P.centroids(books).shape == (3, 8)


def test_score_pooling_limits():
    S = (_unit(6) @ _unit(40).T).astype(np.float32)
    np.testing.assert_allclose(P.pool_lme(S, 1e-5), S.max(0), atol=1e-4)
    np.testing.assert_allclose(P.pool_lme(S, 1e3), S.mean(0), atol=1e-3)
    np.testing.assert_array_equal(P.pool_topm(S, 1), S.max(0))
    np.testing.assert_allclose(P.pool_topm(S, 2), np.sort(S, axis=0)[-2:].mean(0), atol=1e-6)
    np.testing.assert_array_equal(P.pool_topm(S, 9), S.mean(0))
    items, books = _unit(40), _unit(5)
    sets = [books[:2], books[2:]]
    got = P.pool_rank(sets, items, 5, {"t": lambda s: P.pool_topm(s, 1)})["t"]
    np.testing.assert_array_equal(got, P.max_rank(sets, items, 5))

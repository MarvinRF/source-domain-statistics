import numpy as np

from acw.corrections import l2_normalize
from experiments.granularity import hubness as H


def _data():
    rng = np.random.default_rng(0)
    return [l2_normalize(rng.normal(size=(n, 8)) + 0.5) for n in (5, 30, 20)]  # q, items, bank


def _order(x):
    return np.argsort(-x, axis=1, kind="stable")


def test_item_stats_match_the_direct_computation():
    _, items, bank = _data()
    st = H.item_stats(items, bank, chunk=7)
    S = (items @ bank.T).astype(np.float64)
    np.testing.assert_allclose(st["r"][5], np.sort(S, axis=1)[:, -5:].mean(1), atol=1e-6)
    np.testing.assert_allclose(st["mu"], S.mean(1), atol=1e-6)
    np.testing.assert_allclose(st["sd"], S.std(1), atol=1e-6)
    np.testing.assert_allclose(st["lse"][10], np.log(np.exp(10 * S).sum(1)), rtol=1e-5)


def test_csls_with_k_equal_to_the_bank_ranks_like_s_minus_half_the_item_mean():
    q, items, bank = _data()
    st = H.item_stats(items, bank)  # k = 50 is clipped to the 20 bank rows
    S = q @ items.T
    ref = S - (items @ bank.T).mean(1) / 2
    np.testing.assert_array_equal(_order(H.csls(S, st["r"][50])), _order(ref))


def test_inverted_softmax_at_small_beta_ranks_like_s_minus_the_item_mean():
    # beta -> 0: lse = log|B| + beta * mean_b s(b,i), so the item mean does not vanish
    q, items, bank = _data()
    S = (q @ items.T).astype(np.float64)
    mean = (items @ bank.T).astype(np.float64).mean(1)
    lse = np.log(np.exp(1e-4 * (items @ bank.T).astype(np.float64)).sum(1))
    np.testing.assert_array_equal(_order(H.qbnorm(S, 1e-4, lse)), _order(S - mean))


def test_mutual_proximity_is_monotone_in_s_for_equal_item_statistics():
    q, items, _ = _data()
    S = q @ items.T
    mp = H.mutual_proximity(S, np.full(30, 0.2, np.float32), np.full(30, 0.3, np.float32))
    np.testing.assert_array_equal(_order(mp), _order(S))

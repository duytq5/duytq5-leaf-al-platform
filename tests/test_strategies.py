import numpy as np
import pytest

from selection import STRATEGIES, LabeledStats, PoolData, get_strategy

EMPTY = LabeledStats.empty(3)
PROBS = np.array(
    [
        [0.98, 0.01, 0.01],  # a: confident
        [0.40, 0.35, 0.25],  # b: low top-1, small margin, high entropy
        [0.50, 0.495, 0.005],  # c: smallest margin
        [0.34, 0.33, 0.33],  # d: most uncertain overall
        [0.70, 0.20, 0.10],  # e
    ]
)
POOL = PoolData(ids=list("abcde"), probs=PROBS)


def test_exactly_the_thesis_strategies_are_registered():
    assert set(STRATEGIES) == {
        "random",
        "least_confidence",
        "margin",
        "entropy",
        "class_balanced",
        "h_times_ce",
    }


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("least_confidence", ["d", "b"]),
        ("margin", ["c", "d"]),
        ("entropy", ["d", "b"]),
    ],
)
def test_uncertainty_ranking(name, expected):
    assert get_strategy(name).select(POOL, EMPTY, k=2) == expected


@pytest.mark.parametrize(
    "name", ["least_confidence", "margin", "entropy", "class_balanced", "h_times_ce"]
)
def test_uncertainty_edge_cases(name):
    s = get_strategy(name)
    assert s.select(POOL, EMPTY, k=0) == []
    assert sorted(s.select(POOL, EMPTY, k=99)) == sorted(POOL.ids)
    assert "a" not in s.select(POOL, EMPTY, k=4)  # most confident image is picked last
    with pytest.raises(ValueError, match="probs"):
        s.select(PoolData(ids=["x"]), EMPTY, k=1)


def test_uncertainty_ties_keep_pool_order():
    pool = PoolData(ids=["x", "y", "z"], probs=np.full((3, 2), 0.5))
    assert get_strategy("entropy").select(pool, LabeledStats.empty(2), k=2) == ["x", "y"]


def _labeled(*counts):
    return LabeledStats(class_counts=np.array(counts))


def test_class_balanced_matches_formula():
    labeled = _labeled(4, 1, 0)  # class 0: 4, class 1: 1, class 2: 0
    n = np.array([4, 1, 0])
    freq = (n + 1) / (n.sum() + 3)
    p = np.clip(PROBS, 1e-12, 1.0)
    h = -(p * np.log(p)).sum(axis=1)
    expected = h * (PROBS / freq).sum(axis=1)
    order = [POOL.ids[i] for i in np.argsort(-expected, kind="stable")]
    assert get_strategy("class_balanced").select(POOL, labeled, k=5) == order


def test_class_balanced_prefers_rare_class_at_equal_entropy():
    # Same entropy, different predicted class: the rare class should win.
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    pool = PoolData(ids=["common", "rare"], probs=probs)
    labeled = _labeled(20, 5, 0)
    assert get_strategy("entropy").select(pool, EMPTY, k=1) == ["common"]
    assert get_strategy("class_balanced").select(pool, labeled, k=1) == ["rare"]


def test_class_balanced_without_labels_is_uniform_entropy():
    # Nothing labeled: freq is uniform, so the order equals plain entropy.
    assert get_strategy("class_balanced").select(POOL, EMPTY, k=5) == get_strategy(
        "entropy"
    ).select(POOL, EMPTY, k=5)


def test_class_balanced_checks_class_count():
    with pytest.raises(ValueError, match="class_counts has 2 classes"):
        get_strategy("class_balanced").select(POOL, _labeled(1, 2), k=1)


def test_h_times_ce_matches_formula():
    labeled = _labeled(4, 1, 0)
    n = np.array([4, 1, 0])
    r = (n + 1) / (n.sum() + 3)
    p = np.clip(PROBS, 1e-12, 1.0)
    h = -(p * np.log(p)).sum(axis=1)
    ce = -(PROBS * np.log(r)).sum(axis=1)
    order = [POOL.ids[i] for i in np.argsort(-(h * ce), kind="stable")]
    assert get_strategy("h_times_ce").select(POOL, labeled, k=5) == order


def test_h_times_ce_prefers_rare_class_at_equal_entropy():
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    pool = PoolData(ids=["common", "rare"], probs=probs)
    assert get_strategy("h_times_ce").select(pool, _labeled(20, 5, 0), k=1) == ["rare"]


def test_h_times_ce_prefers_rare_runner_up():
    # Same top class and entropy; the image whose runner-up is the rare class
    # wins, because CE weighs every class by p, not only the top one.
    r = np.array([0.6, 0.3, 0.1])
    labeled = _labeled(59, 29, 9)  # (n + 1) / (n + C) = r
    pool = PoolData(ids=["mite2nd", "rust2nd"], probs=np.array([[0.5, 0.1, 0.4], [0.5, 0.4, 0.1]]))
    assert np.allclose((labeled.class_counts + 1) / (labeled.total + 3), r)
    assert get_strategy("h_times_ce").select(pool, labeled, k=1) == ["mite2nd"]


def test_h_times_ce_without_labels_is_uniform_entropy():
    assert get_strategy("h_times_ce").select(POOL, EMPTY, k=5) == get_strategy("entropy").select(
        POOL, EMPTY, k=5
    )


def test_h_times_ce_checks_class_count():
    with pytest.raises(ValueError, match="class_counts has 2 classes"):
        get_strategy("h_times_ce").select(POOL, _labeled(1, 2), k=1)

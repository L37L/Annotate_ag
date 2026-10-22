"""数据集划分测试。

重点验证三件事（对应参考实现的三个缺陷）：
  1. 可复现：同 seed 两次划分必须完全一致；
  2. 不丢图：各 split 数量之和 == 总数（向下取整很容易丢几张）；
  3. 能分层：稀有类别要出现在每个 split 里，否则 val 集可能完全没有目标。
"""

from __future__ import annotations

from collections import Counter

from annotate_ag.services.exporters.split import (
    SplitOptions,
    assign_splits,
    class_distribution,
)


def _items(n_images: int, classes_per_image: list[list[int]]) -> list[tuple[int, list[int]]]:
    return [(i, classes_per_image[i]) for i in range(n_images)]


def test_deterministic_with_same_seed():
    items = _items(100, [[1] if i % 3 else [1, 2] for i in range(100)])
    opts = SplitOptions(mode="ratios", ratios=(0.8, 0.1, 0.1), seed=42)

    a = assign_splits(items, opts).assignment
    b = assign_splits(items, opts).assignment
    assert a == b, "同 seed 两次划分结果必须一致，否则实验无法复现"


def test_different_seed_gives_different_split():
    items = _items(200, [[1] for _ in range(200)])
    a = assign_splits(items, SplitOptions(seed=1)).assignment
    b = assign_splits(items, SplitOptions(seed=2)).assignment
    assert a != b


def test_no_images_lost():
    """各 split 之和必须等于总数——向下取整会让图凭空消失。"""
    for total in (7, 10, 33, 100, 999):
        items = _items(total, [[1] for _ in range(total)])
        res = assign_splits(items, SplitOptions(mode="ratios", ratios=(0.8, 0.1, 0.1)))
        counts = Counter(res.assignment.values())
        assert sum(counts.values()) == total, f"total={total} 时丢了图片"
        assert len(res.assignment) == total


def test_stratification_keeps_rare_class_in_all_splits():
    """稀有类别只在 5 张图里出现，分层后 train/val/test 都应有它。"""
    commons = [[1] for _ in range(95)]
    rares = [[2] for _ in range(5)]
    items = _items(100, commons + rares)

    res = assign_splits(items, SplitOptions(mode="ratios", ratios=(0.8, 0.1, 0.1),
                                            stratified=True))
    dist = class_distribution(items, res.assignment)

    for split in ("train", "val", "test"):
        assert dist[split].get(2, 0) > 0, f"{split} 里没有稀有类别，val 将无法评估该类"


def test_ratios_roughly_respected():
    items = _items(1000, [[1] for _ in range(1000)])
    res = assign_splits(items, SplitOptions(mode="ratios", ratios=(0.8, 0.1, 0.1)))
    counts = Counter(res.assignment.values())
    assert abs(counts["train"] - 800) <= 5
    assert abs(counts["val"] - 100) <= 5
    assert abs(counts["test"] - 100) <= 5


def test_small_dataset_does_not_starve_val():
    """小数据集上 val 不能为空。

    这是端到端测试里真实踩到的 bug：6 张图按 0.7/0.15/0.15 划分，
    「向下取整 + 余数全给 train」得到 4/0/2 —— val 是空集，
    而用户正是为了要 val 才做的划分。最大余数法应给出 4/1/1。
    """
    items = _items(6, [[1] for _ in range(6)])
    res = assign_splits(items, SplitOptions(mode="ratios", ratios=(0.7, 0.15, 0.15),
                                            stratified=True))
    counts = Counter(res.assignment.values())
    assert sum(counts.values()) == 6
    assert counts["val"] >= 1, f"val 被饿死了：{dict(counts)}"
    assert counts["test"] >= 1, f"test 被饿死了：{dict(counts)}"


def test_target_counts_largest_remainder():
    from annotate_ag.services.exporters.split import _target_counts

    assert _target_counts(6, (0.7, 0.15, 0.15)) == (4, 1, 1)
    assert _target_counts(10, (0.8, 0.1, 0.1)) == (8, 1, 1)
    assert _target_counts(1000, (0.8, 0.1, 0.1)) == (800, 100, 100)
    # 无论怎么分，三者之和必须等于总数（不能丢图、也不能多出图）
    for total in (1, 2, 3, 5, 7, 9, 11, 99, 101):
        for ratios in ((0.8, 0.1, 0.1), (0.7, 0.15, 0.15), (0.6, 0.2, 0.2),
                       (1.0, 0.0, 0.0), (0.9, 0.05, 0.05)):
            assert sum(_target_counts(total, ratios)) == total, (total, ratios)


def test_mode_none_single_folder():
    items = _items(10, [[1] for _ in range(10)])
    res = assign_splits(items, SplitOptions(mode="none"))
    assert set(res.assignment.values()) == {""}


def test_mode_quantities():
    items = _items(50, [[1] for _ in range(50)])
    res = assign_splits(items, SplitOptions(mode="quantities", quantities=(30, 10, 10)))
    counts = Counter(res.assignment.values())
    assert counts["train"] == 30 and counts["val"] == 10 and counts["test"] == 10


def test_quantities_exceeding_total_raises():
    import pytest

    items = _items(5, [[1] for _ in range(5)])
    with pytest.raises(ValueError):
        assign_splits(items, SplitOptions(mode="quantities", quantities=(10, 10, 10)))


def test_empty_input():
    res = assign_splits([], SplitOptions())
    assert res.assignment == {}


def test_signature_groups_by_class_set_not_count():
    """分层是按「类别集合」分组，不是按实例数——否则每张图都可能自成一格。"""
    from annotate_ag.services.exporters.split import class_signature

    assert class_signature([1, 1, 1]) == class_signature([1])
    assert class_signature([2, 1]) == class_signature([1, 2])
    assert class_signature([]) == "__empty__"

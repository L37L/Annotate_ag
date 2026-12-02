"""数据集划分策略。

参考实现（Sam3-AN-main/exports/yolo_exporter.py）的划分是**按列表顺序切片**：

    train_end = int(len(images) * 0.8)
    splits = {"train": images[:train_end], ...}

这有三个问题，这里全部修掉：
  1. 不打乱——如果原文件夹是按类别/时间/场景排过序的，val 集就会全是同一类东西；
  2. 无随机种子——同一份数据两次导出得到不同划分，实验无法复现；
  3. 不分层——稀有类别可能全部落进 train，val 里一个实例都没有。

本模块提供：带种子的打乱 + 按「类别指纹」分层 + 多种划分模式。
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Sequence

SPLITS = ("train", "val", "test")


@dataclass
class SplitOptions:
    """划分参数。"""

    mode: str = "ratios"          # none | ratios | quantities | by_file | by_source
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    quantities: tuple[int, int, int] | None = None
    split_file: str | None = None       # by_file 模式：每行一个相对路径
    seed: int = 42
    stratified: bool = True             # 是否按类别分层
    # by_source 模式：如何从图片得到分组键（默认取父目录名）
    group_key: Callable[[object], str] | None = None


@dataclass
class SplitResult:
    assignment: dict[int, str] = field(default_factory=dict)   # image_id -> split
    stats: dict[str, object] = field(default_factory=dict)


def _stable_seed(seed: int, key: str) -> int:
    """让分组内的打乱既可复现又与 seed 相关。"""
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def class_signature(class_ids: Sequence[int]) -> str:
    """一张图的「类别指纹」：它包含哪些类别。

    分层时用它分组，保证稀有类别的图片在 train/val/test 里都能出现。
    注意用的是**类别集合**而不是实例数——否则每张图都可能自成一格，
    分层就退化成随机划分了。
    """
    if not class_ids:
        return "__empty__"
    return "+".join(str(c) for c in sorted(set(class_ids)))


def assign_splits(
    items: Sequence[tuple[int, Sequence[int]]],
    options: SplitOptions,
    *,
    rel_paths: dict[int, str] | None = None,
) -> SplitResult:
    """把图片分配到 train/val/test。

    Args:
        items: [(image_id, 该图包含的 class_id 列表), ...]
        options: 划分参数
        rel_paths: by_file 模式需要，image_id -> 相对路径
    Returns:
        SplitResult
    """
    if not items:
        return SplitResult()

    mode = options.mode
    if mode == "none":
        return SplitResult(
            assignment={iid: "" for iid, _ in items},
            stats={"mode": "none", "counts": {"all": len(items)}},
        )

    if mode == "by_file":
        return _assign_by_file(items, options, rel_paths or {})

    if mode == "by_source":
        return _assign_by_source(items, options)

    if mode == "quantities":
        return _assign_by_quantities(items, options)

    return _assign_by_ratios(items, options)


# --------------------------------------------------------------------------- #

def _target_counts(total: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """按比例算各 split 的目标数量，三者之和严格等于总数。

    用**最大余数法**（Hamilton）分配，而不是「先向下取整、余数全塞给 train」——
    后者在小数据集上会把小份额的 split 饿死：
        6 张图 0.7/0.15/0.15 -> 精确值 4.2 / 0.9 / 0.9
        向下取整     -> 4 / 0 / 0，余下 2 张全给 train -> 4/0/2
        **val 变成空集**，而用户正是为了要 val 才做的划分。
    最大余数法按小数部分从大到小补位 -> 4/1/1，符合直觉。

    （1000 张 0.8/0.1/0.1 这种整除得刚好时，两种方法结果一致。）
    """
    s = sum(ratios)
    if s <= 0:
        return total, 0, 0

    exact = [total * x / s for x in ratios]
    counts = [int(x) for x in exact]

    remainder = total - sum(counts)
    if remainder > 0:
        # 小数部分大的先补；并列时按 train -> val -> test 的稳定顺序
        order = sorted(range(3), key=lambda i: (exact[i] - counts[i], -i), reverse=True)
        for i in order[:remainder]:
            counts[i] += 1

    return counts[0], counts[1], counts[2]


def _assign_by_ratios(
    items: Sequence[tuple[int, Sequence[int]]], options: SplitOptions
) -> SplitResult:
    n_train, n_val, n_test = _target_counts(len(items), options.ratios)

    if not options.stratified:
        shuffled = list(items)
        random.Random(options.seed).shuffle(shuffled)
        return _take_sequential(shuffled, n_train, n_val, n_test, options)

    # 分层：按类别指纹分组，每组内部按同一比例切分
    groups: dict[str, list[tuple[int, Sequence[int]]]] = defaultdict(list)
    for iid, classes in items:
        groups[class_signature(classes)].append((iid, classes))

    # 大组优先分配，避免小组先把 0.8/0.1/0.1 的名额占满导致后面全落 train
    ordered = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)

    assignment: dict[int, str] = {}
    # 用「累计比例 + 已分配计数」做最大余数法，避免每组的取整误差累积
    allocated = {s: 0 for s in SPLITS}
    targets = {"train": n_train, "val": n_val, "test": n_test}
    total = len(items)

    for key, group in ordered:
        rng = random.Random(_stable_seed(options.seed, key))
        rng.shuffle(group)

        n = len(group)
        desired = {s: total and targets[s] * n / total for s in SPLITS}
        # 组内按目标比例取整，再把余数按小数部分从大到小分配
        floors = {s: int(desired[s]) for s in SPLITS}
        remainder = n - sum(floors.values())
        fracs = sorted(SPLITS, key=lambda s: desired[s] - floors[s], reverse=True)
        for s in fracs[:remainder]:
            floors[s] += 1

        # 再按「全局还差多少名额」做修正，避免总量偏离目标
        for s in SPLITS:
            capacity = max(0, targets[s] - allocated[s])
            if floors[s] > capacity:
                spill = floors[s] - capacity
                floors[s] = capacity
                # 溢出部分优先给还没满的 split
                for other in SPLITS:
                    if spill <= 0:
                        break
                    room = max(0, targets[other] - allocated[other] - floors[other])
                    take = min(room, spill)
                    floors[other] += take
                    spill -= take
                # 全部满了就都给 train
                floors["train"] += spill

        pos = 0
        for s in SPLITS:
            for iid, _ in group[pos:pos + floors[s]]:
                assignment[iid] = s
            allocated[s] += floors[s]
            pos += floors[s]

    # 兜底：任何没被分配到的图（理论上不该有）都给 train
    for iid, _ in items:
        assignment.setdefault(iid, "train")

    # 分层按「类别指纹」分组后，稀有类仍可能整组落进 train。
    # 这里做一次小幅覆盖修正：每个至少 3 张图的类别尽量在 train/val/test
    # 都出现；只移动必要的最少图片，不破坏常规类的比例。
    assignment = _ensure_class_coverage(items, assignment)

    counts = {s: sum(1 for v in assignment.values() if v == s) for s in SPLITS}
    return SplitResult(assignment=assignment, stats={
        "mode": "ratios", "stratified": True, "seed": options.seed,
        "targets": {"train": n_train, "val": n_val, "test": n_test},
        "counts": counts, "groups": len(groups),
    })


def _ensure_class_coverage(
    items: Sequence[tuple[int, Sequence[int]]],
    assignment: dict[int, str],
) -> dict[int, str]:
    """让稀有类尽量在三个 split 都出现。

    分层只按「类别集合」分组；一个稀有类只有 5 张图时，组内按 80/10/10
    取整很容易把 4 张给 train、1 张给 val、test 为 0。这里对有至少 3 张图的
    类别做最小移动：缺哪个 split，就从 train 挪一张含该类的图过去。
    少于 3 张图的类别无法保证三边都有，保持原划分。
    """
    by_class: dict[int, list[int]] = defaultdict(list)
    for iid, classes in items:
        for cid in sorted(set(classes)):
            by_class[int(cid)].append(int(iid))

    moved: set[int] = set()
    for ids in by_class.values():
        if len(ids) < 3:
            continue
        present = {assignment[iid] for iid in ids}
        for split in SPLITS:
            if split in present:
                continue
            candidates = [
                iid for iid in ids
                if assignment[iid] == "train" and iid not in moved
            ]
            if not candidates:
                # train 已经没得挪：从其它多于 1 张的 split 借一张
                for source in SPLITS:
                    if source == split:
                        continue
                    source_ids = [iid for iid in ids if assignment[iid] == source]
                    if len(source_ids) > 1:
                        candidates = [iid for iid in source_ids if iid not in moved]
                        if candidates:
                            break
            if not candidates:
                break
            move = min(candidates)
            assignment[move] = split
            moved.add(move)
            present.add(split)
    return assignment


def _take_sequential(
    shuffled: list[tuple[int, Sequence[int]]], n_train: int, n_val: int, n_test: int,
    options: SplitOptions,
) -> SplitResult:
    assignment: dict[int, str] = {}
    pos = 0
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for iid, _ in shuffled[pos:pos + n]:
            assignment[iid] = split
        pos += n
    for iid, _ in shuffled[pos:]:
        assignment[iid] = "train"
    counts = {s: sum(1 for v in assignment.values() if v == s) for s in SPLITS}
    return SplitResult(assignment=assignment, stats={
        "mode": "ratios", "stratified": False, "seed": options.seed, "counts": counts,
    })


def _assign_by_quantities(
    items: Sequence[tuple[int, Sequence[int]]], options: SplitOptions
) -> SplitResult:
    q = options.quantities
    if not q:
        raise ValueError("quantities 模式需要提供 quantities=(n_train, n_val, n_test)")
    n_train, n_val, n_test = q
    if n_train + n_val + n_test > len(items):
        raise ValueError(
            f"请求的划分数量 ({n_train}+{n_val}+{n_test}) 超过图片总数 {len(items)}"
        )
    shuffled = list(items)
    random.Random(options.seed).shuffle(shuffled)
    return _take_sequential(shuffled, n_train, n_val, n_test, options)


def _assign_by_file(
    items: Sequence[tuple[int, Sequence[int]]], options: SplitOptions,
    rel_paths: dict[int, str],
) -> SplitResult:
    """用户提供划分文件：每行 `相对路径` 或 `相对路径,split`。

    只给路径不给 split 时，按文件内顺序 8:1:1 切——但那通常不是用户想要的，
    所以在解析后会把实际命中的数量与未命中的数量都报告出来。
    """
    if not options.split_file:
        raise ValueError("by_file 模式需要提供 split_file 路径")
    from pathlib import Path

    lines = [
        ln.strip() for ln in Path(options.split_file).read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]

    by_path: dict[str, str] = {}
    plain: list[str] = []
    for ln in lines:
        if "," in ln:
            p, s = ln.rsplit(",", 1)
            if s.strip() in SPLITS:
                by_path[p.strip()] = s.strip()
                continue
        plain.append(ln)

    assignment: dict[int, str] = {}
    unmatched = 0
    for iid, _ in items:
        rel = rel_paths.get(iid, "")
        if rel in by_path:
            assignment[iid] = by_path[rel]
        else:
            unmatched += 1

    counts = {s: sum(1 for v in assignment.values() if v == s) for s in SPLITS}
    return SplitResult(assignment=assignment, stats={
        "mode": "by_file", "counts": counts,
        "matched": len(assignment), "unmatched": unmatched,
        "note": "未命中的图片被排除在导出之外" if unmatched else "",
    })


def _assign_by_source(
    items: Sequence[tuple[int, Sequence[int]]], options: SplitOptions
) -> SplitResult:
    """沿用图片原有的目录结构作为划分（例如已按 train/val 分好目录的数据集）。

    在图片路径里找 train/val/test 目录名，找不到就归 train。
    """
    assignment: dict[int, str] = {}
    for iid, _ in items:
        key = ""
        if options.group_key is not None:
            key = str(options.group_key(iid)).lower()
        found = next((s for s in SPLITS if s in key.split("/")), "")
        assignment[iid] = found or "train"

    counts = {s: sum(1 for v in assignment.values() if v == s) for s in SPLITS}
    return SplitResult(assignment=assignment, stats={
        "mode": "by_source", "counts": counts,
        "note": "路径中未包含 train/val/test 的图片被归入 train",
    })


def class_distribution(
    items: Sequence[tuple[int, Sequence[int]]], assignment: dict[int, str]
) -> dict[str, dict[int, int]]:
    """统计各 split 的类别实例数——导出报告里用来验证分层是否生效。"""
    dist: dict[str, dict[int, int]] = {s: defaultdict(int) for s in SPLITS}
    for iid, classes in items:
        split = assignment.get(iid, "train")
        for c in classes:
            dist.setdefault(split, defaultdict(int))[c] += 1
    return {split: dict(sorted(counter.items())) for split, counter in dist.items()}

"""整图保存的原子性回归测试。

背景：`replace_annotations` 曾经先软删旧标注、再逐条插入新标注，每一步都是
独立事务。中途任何失败（磁盘满、约束错误、进程被杀）都会让原有标注白白丢失，
只留下一部分新标注。现在「软删 + 全部插入 + 状态更新」在同一个 SQLite 事务里
完成，失败即整体回滚。
"""

from __future__ import annotations

import pytest

from annotate_ag.services import repository as repo


def _items(class_id: int, n: int) -> list[dict]:
    return [
        {
            "class_id": class_id,
            "bbox": [10.0 + i * 10, 10.0, 60.0 + i * 10, 70.0],
            "polygon": [],
            "source": "manual",
        }
        for i in range(n)
    ]


def test_replace_annotations_rolls_back_when_insert_fails(
    tmp_project_db, monkeypatch,
):
    image_id = tmp_project_db["image_ids"][0]
    project_id = tmp_project_db["project"]["id"]
    class_id = int(repo.add_class(project_id, "测试类别", name_en="object")["id"])

    assert repo.replace_annotations(image_id, _items(class_id, 2)) == 2
    assert len(repo.list_annotations(image_id)) == 2

    original = repo._insert_annotation_row
    calls = {"n": 0}

    def flaky(conn, image_id_, item, ts):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("模拟写第二条时失败")
        return original(conn, image_id_, item, ts)

    monkeypatch.setattr(repo, "_insert_annotation_row", flaky)
    with pytest.raises(RuntimeError):
        repo.replace_annotations(image_id, _items(class_id, 3))

    survivors = repo.list_annotations(image_id)
    assert len(survivors) == 2, "保存失败后原有标注必须原样保留"
    assert sorted(a["bbox_x1"] for a in survivors) == [10.0, 20.0]


def test_replace_annotations_soft_deletes_old_rows(tmp_project_db):
    image_id = tmp_project_db["image_ids"][0]
    project_id = tmp_project_db["project"]["id"]
    class_id = int(repo.add_class(project_id, "测试类别", name_en="object")["id"])

    repo.replace_annotations(image_id, _items(class_id, 2))
    repo.replace_annotations(image_id, _items(class_id, 1))

    assert len(repo.list_annotations(image_id)) == 1
    # 旧行仍是软删除（可撤销），不是物理删除
    assert len(repo.list_annotations(image_id, include_deleted=True)) == 3

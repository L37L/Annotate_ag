"""图片标注读取拆分：元数据 / 稀疏 masks 接口。"""

from __future__ import annotations

import gzip
import json

import numpy as np
from starlette.requests import Request

from annotate_ag.api import annotations as annotations_api
from annotate_ag.services import repository as repo
from annotate_ag.utils import rle


def _request(accept_encoding: str = "identity") -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/images/1/annotations",
        "headers": [(b"accept-encoding", accept_encoding.encode())],
    }
    return Request(scope)


def _setup_masked_image(tmp_project_db, *, orphan: bool = True):
    pid = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][0]
    cls = repo.add_class(pid, "船", "ship")
    masks = []
    for i in range(3):
        mask = np.zeros((120, 200), dtype=bool)
        mask[10 + i * 5:30 + i * 5, 20 + i * 10:60 + i * 10] = True
        masks.append(rle.encode(mask))
    repo.write_masks(pid, image_id, masks)
    # 活动标注引用下标 2（孤儿 0 / 1）；另一条已删除标注也引用 1
    ann_id = repo.add_annotation(
        image_id, cls["id"], (20, 20, 80, 60),
        polygon=[[20, 20], [80, 20], [80, 60], [20, 60]],
        mask_index=2, score=0.9, source="auto",
    )
    repo.add_annotation(
        image_id, cls["id"], (0, 0, 10, 10),
        mask_index=1, score=0.5, source="auto", deleted_at=1.0,
    )
    return pid, image_id, cls, masks, ann_id


def test_annotations_metadata_only_omits_masks(tmp_project_db):
    _, image_id, _, masks, _ = _setup_masked_image(tmp_project_db)

    metadata = annotations_api.get_annotations(
        image_id, _request(), masks=False,
    )
    body = json.loads(metadata.body)
    assert body["masks"] == []
    assert len(body["annotations"]) == 1
    assert body["annotations"][0]["mask_index"] == 2
    assert body["fingerprint"]

    full = annotations_api.get_annotations(image_id, _request(), masks=True)
    full_body = json.loads(full.body)
    assert full_body["masks"] == masks
    # 元数据与完整接口的指纹一致（保存冲突检测不受拆接口影响）
    assert full_body["fingerprint"] == body["fingerprint"]


def test_masks_endpoint_filters_orphans_and_keeps_absolute_indices(tmp_project_db):
    _, image_id, _, masks, _ = _setup_masked_image(tmp_project_db)

    resp = annotations_api.get_masks(image_id, _request())
    body = json.loads(resp.body)
    # 只返回活动标注引用的绝对下标 2；孤儿 0/1 与已删除标注引用的 1 不返回
    assert set(body["masks"].keys()) == {"2"}
    assert body["masks"]["2"] == masks[2]
    metadata = json.loads(
        annotations_api.get_annotations(image_id, _request(), masks=False).body
    )
    assert body["fingerprint"] == metadata["fingerprint"]


def test_masks_endpoint_without_mask_file_returns_empty(tmp_project_db):
    pid = tmp_project_db["project"]["id"]
    image_id = tmp_project_db["image_ids"][1]
    cls = repo.add_class(pid, "船", "ship")
    repo.add_annotation(
        image_id, cls["id"], (10, 10, 50, 50), mask_index=0, source="auto",
    )
    resp = annotations_api.get_masks(image_id, _request())
    body = json.loads(resp.body)
    assert body["masks"] == {}


def test_annotations_and_masks_are_gzipped_when_accepted(tmp_project_db):
    pid, image_id, _, _, _ = _setup_masked_image(tmp_project_db)
    # 构造足够大的 RLE（棋盘格很多短 run），让响应超过 gzip 阈值
    checker = np.indices((120, 200)).sum(axis=0) % 2 == 0
    big = rle.encode(checker)
    repo.write_masks(pid, image_id, [big, big, big])
    resp = annotations_api.get_masks(image_id, _request("gzip, deflate"))
    assert resp.headers.get("content-encoding") == "gzip"
    decoded = json.loads(gzip.decompress(resp.body))
    assert set(decoded["masks"].keys()) == {"2"}
    assert decoded["masks"]["2"] == big


def test_fingerprint_reuses_preloaded_annotations_without_extra_query(
    tmp_project_db, monkeypatch,
):
    _, image_id, _, _, _ = _setup_masked_image(tmp_project_db)
    expected = repo.annotations_fingerprint(image_id)
    preloaded = repo.list_annotations(image_id)

    def no_query(*_args, **_kwargs):
        raise AssertionError("传入 annotations 时不应再查一次数据库")

    monkeypatch.setattr(repo.db, "query_all", no_query)
    assert repo.annotations_fingerprint(image_id, preloaded) == expected

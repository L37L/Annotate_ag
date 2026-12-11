#!/usr/bin/env python
"""导入已有标签 + 对比复核的无 GPU 冒烟测试。

使用隔离的临时 data_root（monkeypatch 各模块的 get_config），不会碰生产队列；
假 worker 直接按 job_id 回传，不调用 /internal/claim。
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name} {detail}")


class _Cfg:
    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default=None):
        return {
            "paths.data_root": str(self.data),
            "paths.allowed_roots": [str(self.root)],
            "tasks.max_images_per_task": 200000,
            "imports.max_annotations": 100000,
            "imports.max_file_mb": 512,
            "storage.thumbnail_format": "WEBP",
            "storage.thumbnail_size": [320, 240],
            "paths.hf_home": str(self.data / "hf"),
            "paths.torch_home": str(self.data / "torch"),
            "indexing.image_extensions": [
                ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
            ],
            "indexing.ignore_dirs": [],
            "indexing.workers": 1,
        }.get(key, default)

    @property
    def data_root(self) -> Path:
        return self.data

    @property
    def db_path(self) -> Path:
        return self.data / "annotate.db"

    @property
    def allowed_roots(self) -> list[Path]:
        return [self.root]

    def path(self, key: str) -> Path:
        return Path(str(self.get(key)))

    def subdir(self, *parts: str) -> Path:
        p = self.data.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="smoke_import_compare_"))
    cfg = _Cfg(tmp)
    modules = [
        "annotate_ag.db", "annotate_ag.main",
        "annotate_ag.services.storage", "annotate_ag.services.tasks",
        "annotate_ag.services.label_import", "annotate_ag.services.comparison",
        "annotate_ag.api.internal", "annotate_ag.api.projects",
        "annotate_ag.api.images", "annotate_ag.api.exports",
    ]
    for name in modules:
        mod = __import__(name, fromlist=["get_config"])
        if hasattr(mod, "get_config"):
            mod.get_config = lambda: cfg  # type: ignore[assignment]

    from fastapi.testclient import TestClient

    from annotate_ag import db
    from annotate_ag.main import app
    from annotate_ag.services import repository as repo
    from annotate_ag.utils import rle

    db.init_db()
    images_dir = tmp / "images"
    images_dir.mkdir()
    for i in range(3):
        Image.new("RGB", (200, 120), (20, 40, 60)).save(images_dir / f"{i}.png")
    coco = {
        "images": [
            {"id": 1, "file_name": "0.png", "width": 200, "height": 120},
            {"id": 2, "file_name": "1.png", "width": 200, "height": 120},
            {"id": 3, "file_name": "2.png", "width": 200, "height": 120},
        ],
        "categories": [{"id": 1, "name": "water"}],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 1, "bbox": [10, 10, 80, 40],
             "segmentation": [[10, 10, 90, 10, 90, 50, 10, 50]], "iscrowd": 0},
            # 第二张有导入标签，但新推理零检出 -> missing
            {"id": 12, "image_id": 2, "category_id": 1, "bbox": [100, 20, 50, 30],
             "segmentation": [], "iscrowd": 0},
        ],
    }
    coco_path = tmp / "instances.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    pid = None
    try:
        with TestClient(app) as client:
            r = client.post("/api/projects", json={
                "name": "smoke-import-compare", "root_dir": str(images_dir),
            })
            check("创建项目", r.status_code == 200, r.text[:200])
            if r.status_code != 200:
                return 1
            pid = r.json()["project"]["id"]

            r = client.post(f"/api/projects/{pid}/imports/preview", json={
                "path": str(coco_path), "format": "auto",
            })
            pv = r.json()
            check("导入预览", r.status_code == 200 and pv.get("annotations") == 2, r.text[:200])
            check("负样本图", pv.get("images_without_annotations") == 1, str(pv))

            cmap = {c["key"]: {"new": {"name": "water", "name_en": "water"}}
                    for c in pv.get("classes", [])}
            r = client.post(f"/api/projects/{pid}/imports", json={
                "path": str(coco_path), "class_map": cmap, "format": "auto",
            })
            imp = r.json()
            check("导入激活", r.status_code == 200 and imp.get("import", {}).get("state") == "active",
                  r.text[:300])
            if r.status_code != 200:
                return 1
            import_id = imp["import"]["id"]
            cls = [c for c in repo.list_classes(pid) if c["name"] == "water"][0]

            spec = {
                "intent": "annotate",
                "classes": [{"name": "water", "name_en": "water"}],
                "method": {"type": "text_prompt", "prompt": "water", "confidence": 0.3},
            }
            r = client.post(f"/api/projects/{pid}/comparisons", json={
                "import_id": import_id, "scope": "baseline",
                "class_ids": [cls["id"]], "spec": spec,
                "match_iou": 0.5, "unchanged_iou": 0.8,
            })
            comp = r.json().get("comparison", {})
            check("创建对比", r.status_code == 200 and comp.get("task_id"), r.text[:300])
            if r.status_code != 200:
                return 1
            comp_id, task_id = comp["id"], comp["task_id"]

            # 假 worker：按 job_id 回传，不走 claim
            jobs = db.query_all("SELECT id, image_id FROM job WHERE task_id = ? ORDER BY id", (task_id,))
            for job in jobs:
                image_id = int(job["image_id"])
                db.update("job", {"state": "running", "worker_id": "smoke"}, "id = ?", (job["id"],))
                img = repo.get_image(image_id)
                rel = str(img["rel_path"])
                if rel == "0.png":
                    # 有导入标签：给一个偏移的 mask，匹配为 modified
                    mask = np.zeros((img["height"], img["width"]), dtype=bool)
                    mask[10:50, 30:110] = True
                    dets = [{
                        "bbox": [30, 10, 110, 50],
                        "polygon": [[30, 10], [110, 10], [110, 50], [30, 50]],
                        "mask_index": 0, "score": 0.9, "area": float(mask.sum()),
                        "class_name": "water", "label": "water",
                    }]
                    masks = [rle.encode(mask)]
                elif rel == "1.png":
                    # 有导入标签，但新推理零检出 -> missing
                    dets, masks = [], []
                else:
                    # 负样本图：新推理给出一个原标注没有的目标，匹配为 added
                    dets = [{
                        "bbox": [120, 20, 180, 100],
                        "polygon": [[120, 20], [180, 20], [180, 100], [120, 100]],
                        "mask_index": -1, "score": 0.8, "area": 4800.0,
                        "class_name": "water", "label": "water",
                    }]
                    masks = []
                rr = client.post("/internal/result", json={
                    "worker_id": "smoke", "job_id": int(job["id"]),
                    "image_id": image_id, "detections": dets, "masks": masks,
                })
                check(f"回传 image={image_id}", rr.status_code == 200, rr.text[:200])

            r = client.get(f"/api/comparisons/{comp_id}")
            check("对比 ready", r.status_code == 200 and r.json()["comparison"]["state"] == "ready",
                  r.text[:200])
            r = client.get(f"/api/projects/{pid}/review", params={"comparison_id": comp_id})
            check("复核队列出现对比项", r.status_code == 200 and len(r.json()["items"]) == 3,
                  r.text[:200])

            by_path = {
                str(r["rel_path"]): int(r["id"])
                for r in repo.list_images(pid, limit=10)
            }
            image_id, missing_image, negative_image = (
                by_path["0.png"], by_path["1.png"], by_path["2.png"],
            )

            r = client.get(f"/api/comparisons/{comp_id}/images/{image_id}")
            detail = r.json()
            kinds = {i["diff_type"] for i in detail.get("items", [])}
            check("抓到几何修改", "modified" in kinds, str(kinds))
            item = next(i for i in detail["items"] if i["diff_type"] == "modified")
            r = client.post(f"/api/comparisons/{comp_id}/items/{item['item_id']}/resolve",
                            json={"action": "adopt_new"})
            check("采用新标注", r.status_code == 200 and r.json().get("state") == "adopted",
                  r.text[:200])
            r = client.post(f"/api/comparisons/{comp_id}/items/{item['item_id']}/resolve",
                            json={"action": "adopt_new"})
            check("重复决策被拒绝", r.status_code == 409, f"{r.status_code} {r.text[:200]}")

            r = client.get(f"/api/comparisons/{comp_id}/images/{missing_image}")
            miss_detail = r.json()
            miss_kinds = {i["diff_type"] for i in miss_detail.get("items", [])}
            check("抓到原标注缺失", "missing" in miss_kinds, str(miss_kinds))
            miss_item = next(i for i in miss_detail["items"] if i["diff_type"] == "missing")
            r = client.post(f"/api/comparisons/{comp_id}/items/{miss_item['item_id']}/resolve",
                            json={"action": "keep_original"})
            check("保留原标注", r.status_code == 200 and
                  r.json().get("state") == "kept_original", r.text[:200])

            r = client.get(f"/api/comparisons/{comp_id}/images/{negative_image}")
            neg_detail = r.json()
            neg_kinds = {i["diff_type"] for i in neg_detail.get("items", [])}
            check("负样本图抓到新增", "added" in neg_kinds, str(neg_kinds))
            neg_item = next(i for i in neg_detail["items"] if i["diff_type"] == "added")
            r = client.post(f"/api/comparisons/{comp_id}/items/{neg_item['item_id']}/resolve",
                            json={"action": "ignore"})
            check("忽略新增候选", r.status_code == 200 and r.json().get("state") == "ignored",
                  r.text[:200])

            r = client.get(f"/api/projects/{pid}/review", params={"comparison_id": comp_id})
            check("决策后复核项自动收尾", r.status_code == 200 and len(r.json()["items"]) == 0,
                  r.text[:200])
            r = client.post(f"/api/comparisons/{comp_id}/finalize")
            check("收尾对比", r.status_code == 200 and
                  r.json()["comparison"]["state"] == "closed", r.text[:200])
            remaining_cands = int(db.query_scalar(
                "SELECT COUNT(*) FROM comparison_candidate WHERE comparison_id = ?",
                (comp_id,), default=0,
            ))
            check("收尾后候选已清理", remaining_cands == 0, str(remaining_cands))
            kept_items = int(db.query_scalar(
                "SELECT COUNT(*) FROM comparison_item WHERE comparison_id = ?",
                (comp_id,), default=0,
            ))
            check("差异记录保留", kept_items == 3, str(kept_items))

            active = repo.list_annotations(image_id)
            check("正式标注已替换为新", len(active) == 1 and active[0]["source"] == "edited",
                  str([(a["source"], a["bbox_x1"]) for a in active]))
            kept = repo.list_annotations(missing_image)
            check("保留原标注未被候选覆盖", len(kept) == 1 and kept[0]["source"] == "imported",
                  str([(a["source"], a["bbox_x1"]) for a in kept]))
            check("忽略后负样本图仍为空", repo.list_annotations(negative_image) == [], "")

            export_body = {
                "export": {
                    "format": "coco", "split_mode": "none",
                    "ratios": [0.8, 0.1, 0.1], "seed": 42,
                    "stratified": True, "image_mode": "none",
                    "only_verified": False, "include_empty": True,
                },
                "output_name": "smoke_compare",
            }
            r = client.post(f"/api/projects/{pid}/export", json=export_body)
            check("导出成功（采用 + 保留）",
                  r.status_code == 200 and r.json().get("counts", {}).get("annotations") == 2,
                  r.text[:300])

            first_job = int(db.query_scalar(
                "SELECT id FROM job WHERE task_id = ? AND image_id = ?",
                (task_id, image_id),
            ))
            r = client.post("/internal/result", json={
                "worker_id": "smoke", "job_id": first_job,
                "image_id": image_id, "detections": [], "masks": [],
            })
            check("迟到结果被拒绝", r.status_code == 409, f"{r.status_code} {r.text[:200]}")

            r = client.delete(f"/api/comparisons/{comp_id}")
            check("删除已关闭对比", r.status_code == 200, r.text[:200])
            r = client.delete(f"/api/projects/{pid}/imports/{import_id}")
            check("删除导入批次", r.status_code == 200 and r.json().get("removed") == 1,
                  r.text[:200])

            export_body["output_name"] = "smoke_compare_after_delete"
            r = client.post(f"/api/projects/{pid}/export", json=export_body)
            check("删除批次后保留采用结果",
                  r.status_code == 200 and r.json().get("counts", {}).get("annotations") == 1,
                  r.text[:300])
    finally:
        if pid:
            try:
                from annotate_ag.services import repository as repo2

                repo2.delete_project(pid)
            except Exception as exc:  # noqa: BLE001
                print("清理项目失败:", exc)
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{PASS} 通过 / {FAIL} 失败")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

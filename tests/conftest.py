"""pytest 公共配置。

测试只依赖 API 侧的轻量环境（numpy / Pillow / opencv / PyYAML / pycocotools），
不需要 torch——这点很重要，否则跑一次单测要等模型加载。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "backend"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture
def tmp_image(tmp_path):
    """造一张 200x120 的测试图（带一个白色矩形，便于做几何断言）。"""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (200, 120), (20, 30, 40))
    d = ImageDraw.Draw(img)
    d.rectangle([50, 30, 130, 90], fill=(240, 240, 240))
    path = tmp_path / "test.png"
    img.save(path)
    return path


@pytest.fixture
def simple_classes():
    return [
        {"id": 1, "name": "船只", "name_en": "ship", "color": "#22d3ee"},
        {"id": 2, "name": "浮标", "name_en": "buoy", "color": "#f97316"},
    ]


class _TestConfig:
    """测试用最小配置：数据目录与白名单都指向 tmp_path。"""

    def __init__(self, root: Path):
        self.root = root
        self.data = root / "data"
        self.data.mkdir(parents=True, exist_ok=True)

    def get(self, key: str, default=None):
        values = {
            "paths.data_root": str(self.data),
            "paths.allowed_roots": [str(self.root)],
            "tasks.max_images_per_task": 200000,
            "imports.max_annotations": 100000,
            "imports.max_file_mb": 512,
            "storage.thumbnail_format": "WEBP",
            "indexing.image_extensions": [
                ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
            ],
            "indexing.ignore_dirs": [],
            "indexing.workers": 1,
            # 单测默认关闭模型记忆，避免每个用例都去哈希 3.45GB 基座权重
            "model_memory.enabled": False,
        }
        return values.get(key, default)

    @property
    def data_root(self) -> Path:
        return self.data

    @property
    def db_path(self) -> Path:
        return self.data / "annotate.db"

    @property
    def allowed_roots(self) -> list[Path]:
        return [self.root]

    def subdir(self, *parts: str) -> Path:
        p = self.data.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


@pytest.fixture
def tmp_project_db(tmp_path, monkeypatch):
    """临时 data_root + 项目 + 3 张真实图片。

    返回 dict：cfg / project / images_dir / image_ids。
    """
    import shutil

    from annotate_ag import db
    from annotate_ag.services import repository as repo, storage

    cfg = _TestConfig(tmp_path)
    modules = [
        "annotate_ag.db",
        "annotate_ag.services.storage",
        "annotate_ag.services.tasks",
        "annotate_ag.api.internal",
        "annotate_ag.services.label_import",
        "annotate_ag.services.comparison",
        "annotate_ag.services.vlm_review",
    ]
    for name in modules:
        mod = __import__(name, fromlist=["get_config"])
        if hasattr(mod, "get_config"):
            monkeypatch.setattr(mod, "get_config", lambda: cfg)
    db.init_db()

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    from PIL import Image

    for i in range(3):
        Image.new("RGB", (200, 120), (20 + i, 30, 40)).save(images_dir / f"{i}.png")
    project = repo.create_project("测试项目", str(images_dir))
    refs = storage.index_folder(str(images_dir))
    repo.upsert_images(project["id"], refs)
    rows = repo.list_images(project["id"], limit=10)
    yield {
        "cfg": cfg,
        "project": project,
        "images_dir": images_dir,
        "image_ids": [int(r["id"]) for r in rows],
        "repo": repo,
    }
    repo.delete_project(project["id"])
    shutil.rmtree(tmp_path / "data", ignore_errors=True)

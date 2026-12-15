"""往已有项目里追加图片目录。

覆盖三条容易出错的路径：
- 项目根之外的新目录：作为额外来源入库，rel_path 带稳定别名前缀；
- 重复扫描同一目录：不产生重复图片（别名持久化在 project.settings）；
- 项目根内子目录：rel_path 仍以项目根为基准，之后全量扫描不会重复。
"""

from __future__ import annotations

from PIL import Image

from annotate_ag.api import projects as projects_api


def _make_images(folder, count: int, prefix: str = "img") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        Image.new("RGB", (80, 60), (10 + i, 20, 30)).save(folder / f"{prefix}{i}.png")


def _rel_paths(repo, project_id: str) -> set[str]:
    return {str(r["rel_path"]) for r in repo.list_images(project_id, limit=100)}


def _patch(monkeypatch, cfg) -> None:
    monkeypatch.setattr(projects_api, "get_config", lambda: cfg)
    monkeypatch.setattr(projects_api, "_warm_thumbnails", lambda project_id: None)


def test_add_external_directory_is_idempotent(tmp_project_db, tmp_path, monkeypatch):
    cfg = tmp_project_db["cfg"]
    repo = tmp_project_db["repo"]
    pid = tmp_project_db["project"]["id"]
    _patch(monkeypatch, cfg)

    extra = tmp_path / "extra_batch"
    _make_images(extra, 2, prefix="new")

    result = projects_api.index_project(pid, projects_api.IndexIn(path=str(extra)))
    assert result["added"] == 2
    assert result["total"] == 5
    assert result["source_alias"] == "extra_batch"

    rels = _rel_paths(repo, pid)
    assert {"extra_batch/new0.png", "extra_batch/new1.png"} <= rels

    # 别名写进项目设置，重复扫描复用同一个前缀，不会多出一份
    project = repo.get_project(pid)
    sources = project["settings_json"]["sources"]
    assert sources[0]["path"] == str(extra.resolve())
    assert sources[0]["alias"] == "extra_batch"

    again = projects_api.index_project(pid, projects_api.IndexIn(path=str(extra)))
    assert again["added"] == 0
    assert again["total"] == 5
    assert again["source_alias"] == "extra_batch"


def test_external_sources_get_distinct_aliases(tmp_project_db, tmp_path, monkeypatch):
    cfg = tmp_project_db["cfg"]
    repo = tmp_project_db["repo"]
    pid = tmp_project_db["project"]["id"]
    _patch(monkeypatch, cfg)

    a = tmp_path / "batch"
    b = tmp_path / "deep" / "batch"
    _make_images(a, 1, prefix="a")
    _make_images(b, 1, prefix="b")

    ra = projects_api.index_project(pid, projects_api.IndexIn(path=str(a)))
    rb = projects_api.index_project(pid, projects_api.IndexIn(path=str(b)))
    assert ra["source_alias"] == "batch"
    assert rb["source_alias"] == "batch-2"
    rels = _rel_paths(repo, pid)
    assert "batch/a0.png" in rels
    assert "batch-2/b0.png" in rels


def test_subdirectory_scan_uses_project_root_paths(tmp_project_db, tmp_path, monkeypatch):
    cfg = tmp_project_db["cfg"]
    repo = tmp_project_db["repo"]
    pid = tmp_project_db["project"]["id"]
    images_dir = tmp_project_db["images_dir"]
    _patch(monkeypatch, cfg)

    nested = images_dir / "nested"
    _make_images(nested, 1, prefix="sub")

    first = projects_api.index_project(pid, projects_api.IndexIn(path=str(nested)))
    assert first["total"] == 4
    rels = _rel_paths(repo, pid)
    assert "nested/sub0.png" in rels
    assert "sub0.png" not in rels

    # 再扫描整个项目根：同一张图更新原行，而不是以另一个 rel_path 再插一次
    second = projects_api.index_project(pid, projects_api.IndexIn(path=str(images_dir)))
    assert second["added"] == 0
    assert second["total"] == 4
    assert _rel_paths(repo, pid) == rels

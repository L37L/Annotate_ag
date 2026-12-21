"""数据边界：外部数据交互必须由界面按钮操作，Agent 只操作项目内已有数据。"""

from __future__ import annotations

from PIL import Image, ImageDraw

from annotate_ag.agent.tools import ToolContext, ToolError, ToolRegistry


def _make_outside_dir(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    img = outside / "outside.png"
    Image.new("RGB", (64, 48), (10, 20, 30)).save(img)
    (outside / "outside.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return outside, img


def test_agent_rejects_external_directory_tools(tmp_project_db, tmp_path):
    project_id = tmp_project_db["project"]["id"]
    outside, outside_img = _make_outside_dir(tmp_path)
    reg = ToolRegistry(ToolContext(project_id=project_id))

    for name, args in (
        ("folder_stats", {"path": str(outside)}),
        ("list_images_sample", {"path": str(outside)}),
        ("read_annotation_file", {"image_path": str(outside_img)}),
    ):
        out = reg.execute(name, args)
        assert out["ok"] is False, name
        assert "不在当前项目范围内" in out["error"]
        assert "按钮" in out["error"]

    # 项目根目录本身允许只读访问
    inside = reg.execute("folder_stats", {
        "path": str(tmp_project_db["images_dir"]),
    })
    assert inside["ok"] is True


def test_agent_rejects_external_source_for_probe_and_create(
    tmp_project_db, tmp_path,
):
    project_id = tmp_project_db["project"]["id"]
    outside, outside_img = _make_outside_dir(tmp_path)
    ctx = ToolContext(
        project_id=project_id,
        draft_spec={"images": {"source": str(outside)}},
    )
    reg = ToolRegistry(ctx)

    probe = reg.execute("probe_prompt", {"prompt": "x", "n": 1})
    assert probe["ok"] is False
    assert "不在当前项目范围内" in probe["error"]

    task = reg.execute("create_task", {
        "prompt": "x", "class_name": "x",
    })
    assert task["ok"] is False
    assert "不在当前项目范围内" in task["error"]

    crop = reg.execute("score_crop", {
        "texts": ["x"], "image_path": str(outside_img), "box": [0, 0, 10, 10],
    })
    assert crop["ok"] is False
    assert "不在当前项目范围内" in crop["error"]


def test_project_source_defaults_to_project_root(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    reg = ToolRegistry(ToolContext(project_id=project_id))
    source = reg._project_source(required=True)
    assert source == str(tmp_project_db["images_dir"].resolve())


def test_export_tool_returns_confirmation_card_without_writing(tmp_project_db):
    project_id = tmp_project_db["project"]["id"]
    cfg = tmp_project_db["cfg"]
    reg = ToolRegistry(ToolContext(project_id=project_id))
    out = reg.execute("export_dataset", {
        "format": "coco", "split_mode": "ratios", "only_verified": True,
    })
    assert out["ok"] is True, out
    assert out["needs_confirmation"] is True
    assert out["action"] == "export_dataset"
    assert "export_preview" in out
    assert out["output_dir"]
    # 确认卡片只预览，不创建导出目录、不写任何文件
    assert not (cfg.data_root / "exports").exists()


def test_resolve_image_ref_rejects_external_path(tmp_project_db, tmp_path):
    project_id = tmp_project_db["project"]["id"]
    _, outside_img = _make_outside_dir(tmp_path)
    reg = ToolRegistry(ToolContext(project_id=project_id))
    try:
        reg._resolve_image_ref(None, str(outside_img))
    except ToolError as exc:
        assert "不在当前项目范围内" in str(exc)
    else:  # pragma: no cover - 应该抛错
        raise AssertionError("外部 image_path 应被拒绝")

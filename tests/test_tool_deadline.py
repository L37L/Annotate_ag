"""工具超时 / deadline：worker 不可达、整体时限、导出与 VLM 的停止点。"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from annotate_ag.agent import tools as tools_mod
from annotate_ag.agent.tools import ToolContext, ToolError, ToolRegistry
from annotate_ag.services.exporters import (
    ExportAnnotation,
    ExportImage,
    ExportOptions,
    export_dataset,
)
from annotate_ag.services.exporters.split import SplitOptions


class _Cfg:
    def __init__(self, values: dict | None = None) -> None:
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def _probe_ctx(images_dir: Path) -> ToolContext:
    return ToolContext(
        project_id="p",
        draft_spec={"images": {"source": str(images_dir)}},
    )


def test_probe_worker_unreachable_returns_structured_error(
    tmp_project_db, monkeypatch,
):
    images_dir = tmp_project_db["images_dir"]
    ctx = _probe_ctx(images_dir)
    monkeypatch.setattr(
        ToolContext, "worker_base",
        property(lambda self: "http://127.0.0.1:9"),
    )
    monkeypatch.setattr(
        tools_mod, "get_config",
        lambda: _Cfg({
            "agent.tool_http_connect_timeout_seconds": 1,
            "agent.tool_http_read_timeout_seconds": 1,
            "agent.tool_deadline_seconds": 30,
            "indexing.cache_seconds": 60,
        }),
    )

    started = time.monotonic()
    result = ToolRegistry(ctx).execute("probe_prompt", {"prompt": "car", "n": 1})

    assert result["ok"] is False
    assert "worker 不可达" in result["error"]
    assert time.monotonic() - started < 10


def test_probe_deadline_returns_structured_timeout(tmp_project_db, monkeypatch):
    images_dir = tmp_project_db["images_dir"]
    ctx = _probe_ctx(images_dir)
    clock = [100.0]

    def _tick() -> float:
        clock[0] += 10.0
        return clock[0]

    monkeypatch.setattr(tools_mod.time, "monotonic", _tick)
    monkeypatch.setattr(
        tools_mod, "get_config",
        lambda: _Cfg({
            "agent.tool_http_connect_timeout_seconds": 1,
            "agent.tool_http_read_timeout_seconds": 1,
            "agent.tool_deadline_seconds": 1,
            "indexing.cache_seconds": 60,
        }),
    )

    result = ToolRegistry(ctx).execute("probe_prompt", {"prompt": "car", "n": 1})

    assert result["ok"] is False
    assert "整体时限" in result["error"]


def _export_images(tmp_path: Path) -> list[ExportImage]:
    out = []
    for i in range(3):
        p = tmp_path / f"img{i}.png"
        im = Image.new("RGB", (200, 120), (30, 30, 30))
        ImageDraw.Draw(im).rectangle([50, 30, 130, 90], fill=(200, 200, 200))
        im.save(p)
        out.append(ExportImage(
            image_id=i + 1, path=p, rel_path=f"img{i}.png",
            width=200, height=120, split="train",
            annotations=[ExportAnnotation(
                class_id=7, bbox=(50.0, 30.0, 130.0, 90.0),
                polygon=[[50, 30], [130, 30], [130, 90], [50, 90]],
                score=0.9, source="auto",
            )],
        ))
    return out


def test_export_should_stop_interrupts_between_images(tmp_path):
    images = _export_images(tmp_path)
    calls = {"n": 0}

    def stop() -> None:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise ToolError("工具执行超过整体时限（测试桩）")

    out_dir = tmp_path / "export"
    with pytest.raises(ToolError, match="整体时限"):
        export_dataset(
            out_dir=out_dir,
            classes=[{"id": 7, "name": "car", "name_en": "car"}],
            images=images,
            options=ExportOptions(
                fmt="yolo-detect", split=SplitOptions(mode="none"),
                image_mode="symlink", should_stop=stop,
            ),
        )


class _FakeVision:
    def available(self) -> bool:
        return True

    def verify(self, **kwargs):
        return {"available": True, "verdict": "reject", "confidence": 0.9,
                "reason": "fake", "coverage_issues": []}


def test_vlm_deadline_returns_partial_result(tmp_project_db, monkeypatch):
    from annotate_ag.services import vlm_review

    repo = tmp_project_db["repo"]
    project_id = tmp_project_db["project"]["id"]
    class_row = repo.find_or_create_class(project_id, "ship", "ship")
    spec = {
        "intent": "annotate", "project_id": project_id,
        "classes": [{"name": "ship", "name_en": "ship"}],
        "method": {"prompt": "ship", "confidence": 0.35},
        "verification": {
            "enabled": True, "level": "basic",
            "review": {"expected_absence_rate": 0.0, "probe_n": 12,
                       "small_box_px": 5.0, "score_gray_floor": 0.6},
        },
    }
    image_ids = tmp_project_db["image_ids"]
    task = repo.create_task(project_id, spec, image_ids=image_ids)
    repo.update_task(task["id"], state="done")
    for image_id in image_ids:
        repo.add_annotation(
            image_id=image_id, class_id=class_row["id"],
            bbox=[10, 10, 60, 60], score=0.4, source="auto", prompt="ship",
        )

    monkeypatch.setattr(vlm_review, "get_vision_client", lambda: _FakeVision())
    result = vlm_review.review_task_vlm(
        task["id"], force=True, deadline=time.monotonic() - 1,
    )

    assert result["stopped"] == "deadline"
    assert result["checked"] == 0 and result["zero_checked"] == 0
    assert result["state"] == "failed"

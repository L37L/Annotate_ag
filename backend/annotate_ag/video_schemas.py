"""视频项目、视频任务与视频导出的数据契约。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .schemas import ClassSpec, ExportSpec


class VideoImportOptions(BaseModel):
    """导入视频时的规范分析参数（写入 project.settings.video_defaults）。"""

    recursive: bool = True
    analysis_fps: float | Literal["source"] = "source"
    max_side: int = Field(default=1280, ge=0, le=16384)
    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)
    max_frames: int = Field(default=0, ge=0, description="每视频最多分析帧数，0=不限")
    proxy_mode: Literal["auto", "always", "never"] = "auto"
    proxy_max_side: int = Field(default=1280, ge=0, le=16384)
    create_proxy: bool | None = None

    @field_validator("analysis_fps")
    @classmethod
    def _fps(cls, v: Any) -> Any:
        if v in ("source", "", None):
            return "source"
        try:
            f = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError("analysis_fps 必须是 source 或正数") from exc
        if not (0.1 <= f <= 240):
            raise ValueError("analysis_fps 需在 0.1~240 之间")
        return f

    def normalize(self) -> dict[str, Any]:
        data = self.model_dump()
        if data.get("create_proxy") is not None and "proxy_mode" not in self.model_fields_set:
            data["proxy_mode"] = "auto" if data["create_proxy"] else "never"
        if data.get("end_sec") is not None and data["end_sec"] <= data["start_sec"]:
            raise ValueError("end_sec 必须大于 start_sec")
        return data


class VideoPlanPreviewIn(BaseModel):
    """导入前的分析帧网格预览请求（不创建项目）。"""

    path: str
    options: VideoImportOptions = Field(default_factory=VideoImportOptions)


class VideoMethodSpec(BaseModel):
    prompt_frame: int = Field(default=0, ge=0, description="做文本检测的规范分析帧")
    confidence: float = Field(default=0.35, ge=0.01, le=1.0)
    min_track_frames: int = Field(default=3, ge=1, le=100000)
    propagation_direction: Literal["auto", "both", "forward", "backward"] = "auto"
    replace_auto: bool = True
    model_id: str = ""


class VideoTaskSpec(BaseModel):
    project_id: str = ""
    video_ids: list[int] | None = None
    classes: list[ClassSpec] = Field(default_factory=list)
    method: VideoMethodSpec = Field(default_factory=VideoMethodSpec)
    intent: Literal["annotate"] = "annotate"


class VideoExportSpec(BaseModel):
    """视频导出选项（一视频一项目，不划分 train/val/test）。

    kind:
      - coco-video：YouTube-VIS 风格 JSON（含 RLE/polygon）
      - frame-dataset：抽帧后复用现有图片导出器（export.format 决定格式）
      - overlay-mp4：叠加可视化预览视频
    """

    kind: Literal["coco-video", "frame-dataset", "overlay-mp4"] = "coco-video"
    format: Literal["yolo-detect", "yolo-segment", "coco", "voc", "labelme"] = "yolo-detect"
    only_verified: bool = False
    include_empty: bool = True
    frame_stride: int = Field(default=1, ge=1, le=10000)
    frame_start: int = Field(default=0, ge=0)
    frame_end: int | None = Field(default=None, ge=0)
    only_annotated_frames: bool = True
    video_mode: Literal["symlink", "copy", "none"] = "symlink"
    segmentation_format: Literal["rle", "polygon"] = "rle"
    frame_size: Literal["original", "analysis", "max_side"] = "original"
    frame_max_side: int = Field(default=1280, ge=0, le=16384)
    image_format: Literal["jpg", "png"] = "jpg"
    overlay_fps: float = Field(default=0.0, ge=0.0, le=240.0)
    burn_score: bool = False
    materialize_frames: bool = True


class VideoExportIn(BaseModel):
    export: VideoExportSpec = Field(default_factory=VideoExportSpec)
    output_name: str = ""
    video_ids: list[int] | None = None
    class_names: dict[int, str] = Field(default_factory=dict)
    dry_run: bool = False

    @field_validator("video_ids")
    @classmethod
    def _single_video(cls, v: list[int] | None) -> list[int] | None:
        if v is not None and len(v) > 1:
            raise ValueError("视频项目只支持一个视频，video_ids 最多包含 1 个 id")
        return v

    @field_validator("output_name", mode="before")
    @classmethod
    def _output_name_none(cls, v: Any) -> Any:
        return "" if v is None else v


class VideoPromptIn(BaseModel):
    """交互新增轨道提示（原图像素坐标）。"""

    class_id: int
    frame_index: int = Field(default=0, ge=0)
    mode: Literal["box", "points"] = "box"
    # 像素 xyxy
    box: list[float] | None = None
    # [{x, y, label}]，label 1/0
    points: list[dict[str, Any]] | None = None
    confidence: float = Field(default=0.35, ge=0.01, le=1.0)


class VideoIndexIn(BaseModel):
    path: str | None = None
    paths: list[str] | None = None
    recursive: bool = True
    limit: int | None = None
    options: VideoImportOptions = Field(default_factory=VideoImportOptions)


class VideoTrackPatch(BaseModel):
    class_id: int | None = None
    verified: bool | None = None
    reason_code: str = ""
    note: str = ""


class VideoFrameAnnotationIn(BaseModel):
    """逐帧编辑器的单条标注（坐标为规范分析帧像素）。"""

    track_id: int | None = None
    class_id: int
    bbox: list[float]
    polygon: list[list[float]] = Field(default_factory=list)
    score: float = 0.0


class VideoFrameEditIn(BaseModel):
    annotations: list[VideoFrameAnnotationIn] = Field(default_factory=list)
    expected_fingerprint: str | None = None
    reason_code: str = ""
    note: str = ""


# 图片导出 spec 仍由 api.exports 使用；这里补一个兼容别名，避免循环导入
_ = ExportSpec

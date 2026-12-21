"""跨模块共享的数据契约。

`TaskSpec` 是核心：它是 LLM 规划出的「标注任务说明书」，也是任务执行器唯一的输入。
把它做成严格的 pydantic 模型（而不是裸 dict）有两个好处：
  1. LLM 输出的 JSON 能被校验并给出可读的错误，便于让它自我修正；
  2. 前端可以拿同一份 schema 渲染「计划确认卡片」的可编辑表单。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .services.exporters.split import SplitOptions


class ReviewCalibration(BaseModel):
    """复核信号的 per-task 校准值。

    全部来自该任务自己的 probe 统计（agent/tools.py 的 _review_calibration），
    不是类别常量；缺失时 API 用全局保守默认值。
    """

    expected_absence_rate: float | None = Field(
        default=None,
        description="probe 中该类别零检出的比例（平滑）；低才说明零检出可疑",
    )
    small_box_px: float | None = Field(
        default=None, description="probe 框短边的低分位；小于它算极小目标",
    )
    score_gray_floor: float | None = Field(
        default=None, description="probe 原始分的低分位；低于它算灰区分数",
    )
    expected_mean_per_image: float | None = Field(
        default=None,
        description="probe 在任务阈值下的每图平均检出数；实际检出远高于它说明可能多检",
    )
    probe_n: int = 0
    probe_zero_rate: float | None = None


class ClassSpec(BaseModel):
    """一个待标注的类别。"""

    name: str = Field(description="显示名与导出名，可以是中文，如「船只」")
    name_en: str = Field(default="", description="送给 SAM3 的英文提示词，如 ship")
    synonyms_en: list[str] = Field(
        default_factory=list,
        description="同义词，用于零检出二遍重扫，如 ['boat','vessel']",
    )
    # SAM3 的文本接口只有单个正向 prompt，没有文本负向输入；这些词用于 CLIP
    # 打分时算 margin = pos - max(neg)，进入 probe 选词与复核补分，不改变推理。
    negative_en: list[str] = Field(
        default_factory=list,
        description="CLIP 负向词，如 ['road','sidewalk']；留空用全局背景负词",
    )
    color: str = "#22d3ee"

    confidence: float | None = Field(
        default=None, ge=0.01, le=1.0,
        description="该类别自己的置信度；None 继承 method.confidence",
    )
    nms_iou: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="该类别的 NMS IoU；None 继承 method.nms_iou",
    )
    nms_containment: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="该类别的包含度抑制阈值；None 继承 method.nms_containment",
    )
    nms_seam_containment: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="该类别的跨 tile 碎片合并阈值；None 继承 method",
    )

    # 该类别的 probe 校准。None = 旧任务或未 probe，复核侧回退到
    # verification.review（单类）或旧整图计算（多类）。
    review: ReviewCalibration | None = None


    @field_validator("name")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("类别名不能为空")
        return v.strip()

    def prompt_terms(self) -> list[str]:
        """所有可用于文本提示的词（主提示词在前）。"""
        terms = [self.name_en or self.name]
        terms.extend(self.synonyms_en)
        seen, out = set(), []
        for t in terms:
            t = t.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        return out


class TilingSpec(BaseModel):
    """分块放大。

    SAM3 内部把输入缩放到 1008×1008，4K 图里的小目标会被缩没。
    水面/USV 场景里小船很多，这个开关经常是能否可用的关键。
    """

    enabled: bool = False
    grid: tuple[int, int] = (2, 2)
    overlap: float = Field(0.2, ge=0.0, le=0.5)

    @field_validator("grid")
    @classmethod
    def _reasonable(cls, v: tuple[int, int]) -> tuple[int, int]:
        c, r = int(v[0]), int(v[1])
        if not (1 <= c <= 8 and 1 <= r <= 8):
            raise ValueError("grid 的每个维度需在 1..8 之间")
        return (c, r)


class MethodSpec(BaseModel):
    """怎么标。"""

    type: Literal["text_prompt", "exemplar", "hybrid"] = "text_prompt"
    prompt: str = Field(default="", description="主提示词（英文更稳）")
    confidence: float = Field(0.35, ge=0.01, le=1.0)
    nms_iou: float = Field(0.6, ge=0.0, le=1.0)
    # 同位置嵌套框（一个目标被拆成「整体 + 局部」）往往 IoU 不高，
    # 单靠 IoU 抑制会留下重复标注。按「交集 / 较小框面积」再抑制一次。
    nms_containment: float = Field(
        0.85, ge=0.0, le=1.0,
        description="包含度阈值：交并比不高但一个小框大部分落在另一个框里时也去重",
    )
    # 分块专用：来自不同 tile 的两条检出，只要 mask 交集 / 较小 mask 面积
    # 超过这个值就合并。大区域（水面/道路）在相邻块里各有一份，IoU 与包含度
    # 都低于常规阈值，单靠 nms_iou/nms_containment 会把一块留成 2~4 条碎片。
    # 相邻的两个不同目标通常没有像素交集，不会被误并。设为 1.0 关闭该合并。
    nms_seam_containment: float = Field(
        0.15, ge=0.0, le=1.0,
        description="跨 tile 碎片合并阈值：mask 交集 / 较小 mask 面积",
    )
    tiling: TilingSpec = Field(default_factory=TilingSpec)
    smooth_level: Literal["none", "low", "medium", "high", "ultra"] = "medium"
    max_polygon_points: int = Field(200, ge=3, le=2000)
    # fast: 只用整图推理；standard: 按 tiling 设置执行；precise: 额外对每个检出
    # 做「裁剪放大再分割」，用更多像素换更贴合的边缘（更慢）。
    precision: Literal["fast", "standard", "precise"] = "standard"
    # 可选模型版本；留空时由任务解析项目/类别绑定，再回退基座
    model_id: str = ""


class ExemplarSpec(BaseModel):
    """来自「一张已标注示例图」的示例。

    ⚠️ boxes 是**示例图自身**的归一化坐标，只在同机位序列下才能跨图搬运；
    常规跨图迁移靠 text_prompt（文本概念），不靠坐标。
    """

    image_path: str
    boxes: list[list[float]] = Field(default_factory=list)
    class_name: str = ""
    note: str = ""


class ImageSelection(BaseModel):
    """选哪些图。"""

    source: str = Field(description="图片文件夹绝对路径")
    glob: str = "**/*"
    limit: int | None = None
    # 按项目图片（id 升序）跳过前 offset 张；tail=true 时改为从末尾往前跳
    offset: int = Field(default=0, ge=0)
    # tail=true：从末尾开始选取。offset=0、limit=250 即「最后 250 张」；
    # tail=true、offset=100、limit=100 即「倒数第 101~200 张」。
    tail: bool = False
    # 若给出，则只处理这些 image_id（用于「只重跑受影响子集」）
    image_ids: list[int] | None = None


class VerificationSpec(BaseModel):
    enabled: bool = True
    level: Literal["off", "basic", "standard", "strict"] = "standard"
    tta: bool = False
    vlm: bool = False
    zero_detection_retry: bool = True
    review: ReviewCalibration | None = None


class ExportSpec(BaseModel):
    format: Literal["yolo-detect", "yolo-segment", "coco", "voc", "labelme"] = "yolo-detect"
    split_mode: Literal["none", "ratios", "quantities", "by_file", "by_source"] = "none"
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    quantities: tuple[int, int, int] | None = None
    split_file: str | None = None
    seed: int = 42
    stratified: bool = True
    image_mode: Literal["copy", "symlink", "none"] = "symlink"
    only_verified: bool = False
    include_empty: bool = True

    def to_split_options(self) -> SplitOptions:
        return SplitOptions(
            mode=self.split_mode, ratios=self.ratios, quantities=self.quantities,
            split_file=self.split_file, seed=self.seed, stratified=self.stratified,
        )


class TaskSpec(BaseModel):
    """一个完整标注任务的说明书。"""

    intent: Literal["annotate", "annotate_and_export", "export_only", "reannotate"] = "annotate"
    project_id: str = ""
    images: ImageSelection | None = None
    classes: list[ClassSpec] = Field(default_factory=list)
    method: MethodSpec = Field(default_factory=MethodSpec)
    exemplars: list[ExemplarSpec] = Field(default_factory=list)
    granularity: Literal["bbox", "mask+polygon"] = "mask+polygon"
    verification: VerificationSpec = Field(default_factory=VerificationSpec)
    export: ExportSpec | None = None
    # 实际使用的模型版本（由创建任务时解析绑定写入）；旧路径为空=基座
    model_id: str = ""
    threshold_source: str = ""

    # 执行前必须由人确认的点（前端渲染成待确认项）
    needs_confirmation: list[str] = Field(default_factory=list)
    # Agent 的说明，展示在确认卡片上
    rationale: str = ""

    def primary_class(self) -> ClassSpec | None:
        return self.classes[0] if self.classes else None

    def resolved_prompt(self) -> str:
        if self.method.prompt:
            return self.method.prompt
        c = self.primary_class()
        return c.prompt_terms()[0] if c else ""

    def prompt_variants(self) -> list[str]:
        """探测与零检出二遍用的候选提示词。"""
        c = self.primary_class()
        if not c:
            return [self.method.prompt] if self.method.prompt else []
        terms = c.prompt_terms()
        return terms

    def resolved_class_params(self, cls: ClassSpec) -> dict[str, float]:
        """该类别最终生效的推理参数；None 表示继承 method 的同名字段。"""
        return {
            "confidence": float(
                cls.confidence if cls.confidence is not None else self.method.confidence
            ),
            "nms_iou": float(
                cls.nms_iou if cls.nms_iou is not None else self.method.nms_iou
            ),
            "nms_containment": float(
                cls.nms_containment if cls.nms_containment is not None else self.method.nms_containment
            ),
            "nms_seam_containment": float(
                cls.nms_seam_containment if cls.nms_seam_containment is not None else self.method.nms_seam_containment
            ),
        }

    def summary(self) -> dict[str, Any]:
        """给前端确认卡片与 LLM 汇报用的简明摘要。"""
        return {
            "intent": self.intent,
            "classes": [c.name for c in self.classes],
            "prompt": self.resolved_prompt(),
            "confidence": self.method.confidence,
            "tiling": self.method.tiling.enabled,
            "tiling_grid": list(self.method.tiling.grid) if self.method.tiling.enabled else None,
            "precision": self.method.precision,
            "images": self.images.source if self.images else "",
            "limit": self.images.limit if self.images else None,
            "offset": self.images.offset if self.images else 0,
            "tail": self.images.tail if self.images else False,
            "export": self.export.format if self.export else None,
            "split": self.export.split_mode if self.export else None,
            "verification": self.verification.level,
            "class_params": [
                {"name": c.name, **self.resolved_class_params(c)} for c in self.classes
            ]
        }

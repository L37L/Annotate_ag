"""Agent 的工具集。

这是 LLM 与确定性代码之间**唯一的接口**。设计原则：

1. **工具参数与返回值都是纯 JSON**，不含图像张量；
2. **顺序必须稳定**（`schemas()` 返回的列表顺序就是提示词里工具定义的顺序），
   否则每次请求前缀都变，DeepSeek 的上下文缓存全部失效；
3. **看图的事不在这里**。DeepSeek 没有视觉能力，所以：
   - 探测把**统计数字**返回给模型，
   - 同一批抽样的**拼图**存盘并返回 URL，交给**人**在确认卡片里看。
   这个分工是方案第四节定下的，不要在工具层偷偷把图像喂给文本模型。
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .. import db
from ..config import get_config
from ..services import repository as repo
from ..services import storage
from ..services import tasks as task_service
from ..services.vision import get_vision_client
from .llm import tool_schema

logger = logging.getLogger(__name__)


@dataclass
class _FrameRef:
    """视频抽样分析帧的轻量引用，供探测逻辑复用图片探测内核。"""

    abs_path: str
    rel_path: str
    width: int
    height: int
    frame_index: int = 0
    timestamp: float = 0.0


class ToolError(RuntimeError):
    """工具执行失败。错误信息会回灌给 LLM，所以要写得可操作。"""


#: 目录索引的短 TTL 缓存（仅 Agent 工具使用）。
#: 一轮对话里 `folder_stats` + 多次 `probe_prompt` 会扫同一个目录；
#: 4500 张图每次重扫要 10~30 秒，缓存能把后续调用降到 0。
#: TTL 不宜太长：用户可能在对话期间往目录里加图，默认 60 秒。
_FOLDER_CACHE: dict[str, tuple[float, list[Any]]] = {}


def _cached_refs(resolved: Path) -> list[Any]:
    """取目录索引（带短 TTL 缓存）。调用方必须先做路径沙箱校验。"""
    key = str(resolved)
    ttl = float(get_config().get("indexing.cache_seconds", 60))
    now = time.time()
    hit = _FOLDER_CACHE.get(key)
    if hit is not None and now - hit[0] <= ttl:
        return hit[1]
    refs = storage.index_folder(key)
    _FOLDER_CACHE[key] = (now, refs)
    return refs


@dataclass
class ToolContext:
    """一次 Agent 会话的工具执行上下文。"""

    project_id: str
    session_id: str = ""
    # 已确认的 TaskSpec（供 create_task 缺省用）
    draft_spec: dict[str, Any] = field(default_factory=dict)
    # 用户点「停止」时由 loop 设置；长循环（probe）需定期检查
    cancel_event: Any = None
    # 会话模式 manual|auto：自动模式下工具描述/结果提示不能要求用户确认内部动作
    session_mode: str = "manual"
    # 最近一次 probe 统计，按 (prompt, tiling) 缓存；create_task 用它自动
    # 生成复核校准值，避免让 LLM 手抄数字。
    probe_cache: dict[tuple[str, bool], dict[str, Any]] = field(default_factory=dict)
    # 本次工具调用的整体 deadline（time.monotonic 口径）；None=不限制。
    # 长循环（probe/export/VLM）在每一步之间检查，不杀线程。
    deadline: float | None = None

    @property
    def worker_base(self) -> str:
        return str(get_config().get("worker.internal_base", "http://127.0.0.1:9101"))

    def remaining(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    def check_deadline(self) -> None:
        """到点就抛结构化工具错误，让会话能继续而不是一直挂着。"""
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise ToolError(
                "工具执行超过整体时限（agent.tool_deadline_seconds），已停止。"
                "可以缩小范围（更少图片/更小批量）后重试。"
            )


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #

# 工具顺序固定，不要按需排序或过滤
_TOOL_ORDER = (
    "folder_stats",
    "list_images_sample",
    "read_annotation_file",
    "probe_prompt",
    "compare_tiling",
    "probe_variants",
    "recommend_params",
    "name_crop",
    "inspect_image",
    "score_crop",
    "verify_annotation",
    "vlm_review_task",
    "list_annotations",
    "list_zero_detection_images",
    "list_tracks",
    "verify_tracks",
    "change_track_class",
    "delete_tracks",
    "restore_tracks",
    "list_tasks",
    "get_task_status",
    "list_imports",
    "analyze_annotations",
    "dedupe_annotations",
    "list_review_queue",
    "flag_for_review",
    "delete_annotations",
    "create_task",
    "create_comparison",
    "export_dataset",
    "list_exports",
    "get_model_state",
    "get_training_status",
    "start_training",
    "select_model",
    "rollback_model",
    "set_model_automation",
    "ask_human",
)


def tool_schemas() -> list[dict[str, Any]]:
    """返回全部工具定义（顺序稳定）。"""
    return [
        tool_schema(
            "folder_stats",
            "统计当前项目图片目录（或已登记来源目录）里有多少张图片、尺寸分布、总大小（图片项目）；"
            "视频项目无需 path：返回本项目唯一视频的时长/分辨率/分析帧网格/代理与标注统计。"
            "只读元信息，不解码像素。图片项目仅限项目内目录；外部数据请让用户在界面点击「导入数据」。",
            {
                "path": {"type": "string", "description": "图片项目：当前项目内目录绝对路径；视频项目可省略"},

                "recursive": {"type": "boolean", "description": "是否递归子目录，默认 true"},
            },
            required=[],
        ),
        tool_schema(
            "list_images_sample",
            "列出当前项目目录里若干张图片的相对路径，用于确认目录（图片项目）。"
            "视频项目无需 path：返回抽样分析帧索引/时间戳。"
            "图片项目仅限项目内目录；外部数据请让用户在界面点击「导入数据」。",
            {
                "path": {"type": "string", "description": "图片项目：当前项目内目录绝对路径；视频项目可省略"},

                "n": {"type": "integer", "description": "抽样张数，默认 8"},
            },
            required=[],
        ),
        tool_schema(
            "read_annotation_file",
            "读取当前项目内一张已标注图片的标注文件，解析出其中的类别与框。"
            "用于「这是一张标好的示例图，把其余图片标出同类物体」这种需求；"
            "项目外示例图需用户先通过界面导入。",
            {
                "image_path": {"type": "string", "description": "项目内示例图片的绝对路径"},
                "annotation_path": {
                    "type": "string",
                    "description": "项目内标注文件路径；留空则在图片同目录自动寻找同名 .txt/.json/.xml",
                },
            },
            required=["image_path"],
        ),
        tool_schema(
            "probe_prompt",
            "【关键】抽样试跑：用指定提示词在若干张图上跑一次 SAM3，"
            "返回每张图的检出数、分数分布、框尺寸分布等**统计数字**，"
            "并生成一张拼图供人查看。视频项目自动抽样本项目的规范分析帧（复用图片"
            "探测的统计与拼图逻辑，仅作抽样帧预览；视频项目不支持分块）。"
            "成本与图片总量无关，只与抽样数有关。"
            "传 thresholds 时只推理一次（按最低阈值），再按分数分档统计各阈值的"
            "检出数/零检出率；图片项目分块与全图的分数分布不同，必须分别探测。",
            {
                "prompt": {"type": "string", "description": "英文提示词，如 ship / person"},
                "n": {"type": "integer", "description": "抽样张数，默认 12"},
                "confidence": {"type": "number", "description": "置信度阈值，默认 0.35"},
                "tiling": {"type": "boolean", "description": "是否启用分块放大（小目标用）"},
                "thresholds": {
                    "type": "array", "items": {"type": "number"},
                    "description": "要比较的置信度档位，如 [0.35, 0.45, 0.5]；最多 5 档",
                },
                "negatives": {
                    "type": "array", "items": {"type": "string"},
                    "description": "CLIP 负向词，如 ['road','sidewalk']；留空用背景负词。"
                                   "只影响 margin 证据，不改变 SAM3 检出",
                },
            },
            required=["prompt"],
        ),
        tool_schema(
            "compare_tiling",
            "在同一批抽样图上分别跑 tiling=false/true，返回两份统计和确定性建议。"
            "只要考虑分块，必须先调用本工具；建议 enabled=false 时不要开分块，"
            "除非用户明确要求。",
            {
                "prompt": {"type": "string", "description": "英文提示词"},
                "n": {"type": "integer", "description": "抽样张数，默认 12"},
                "confidence": {"type": "number", "description": "基准置信度，默认 0.35"},
                "thresholds": {
                    "type": "array", "items": {"type": "number"},
                    "description": "要比较的置信度档位，如 [0.35, 0.45, 0.5]",
                },
            },
            required=["prompt"],
        ),
        tool_schema(
            "probe_variants",
            "同一批分层抽样图依次试跑 2~4 个提示词变体（如 water/sea/river），"
            "返回每个变体的零检出率、每图检出数、CLIP margin、presence，"
            "并按确定性规则推荐一个。用于「说法会影响检出」的类别；推荐变体作为"
            "主提示词，其余可作为 create_task 的 synonyms。每个变体都会写入 probe 缓存。",
            {
                "prompt": {"type": "string", "description": "主提示词"},
                "variants": {
                    "type": "array", "items": {"type": "string"},
                    "description": "2~4 个候选说法（可包含主词），如 ['water','sea','river']",
                },
                "n": {"type": "integer", "description": "抽样张数，默认 12"},
                "confidence": {"type": "number", "description": "置信度阈值，默认 0.35"},
                "tiling": {"type": "boolean", "description": "是否在分块模式下比较"},
                "thresholds": {
                    "type": "array", "items": {"type": "number"},
                    "description": "要比较的置信度档位，如 [0.35, 0.45, 0.5]",
                },
                "negatives": {
                    "type": "array", "items": {"type": "string"},
                    "description": "CLIP 负向词，如 ['road','sidewalk']；留空用背景负词",
                },
            },
            required=["prompt", "variants"],
        ),
        tool_schema(
            "recommend_params",
            "读取已有 probe 统计，给出置信度/分块建议和复核校准值。"
            "只使用本任务/本文件夹的统计量，不使用类别经验值。",
            {
                "prompt": {"type": "string", "description": "英文提示词（需先 probe）"},
            },
            required=["prompt"],
        ),
        tool_schema(
            "name_crop",
            "看一个裁剪框，让本地视觉模型（Qwen3-VL）给出类别中英文名和置信度。"
            "可选候选类别：先用 embedding 排序，再让 VLM 在候选里选。"
            "用于「类别不确定」「从示例图推断类别」。",
            {
                "image_id": {"type": "integer", "description": "项目内图片 id（优先）"},
                "image_path": {"type": "string", "description": "图片绝对路径（没有 image_id 时用）"},
                "box": {
                    "type": "array", "items": {"type": "number"},
                    "description": "框 [x1, y1, x2, y2]（原图像素）",
                },
                "candidates": {
                    "type": "array", "items": {"type": "string"},
                    "description": "候选类别名（中文或英文）；留空则自由命名",
                },
            },
            required=["box"],
        ),
        tool_schema(
            "inspect_image",
            "让本地视觉模型看一张图或一个裁剪区域并回答问题。"
            "用于规划前确认场景/目标、判断探测框是否落在正确物体上。"
            "返回文字结论，不是像素级真相；最终仍需用户确认。",
            {
                "image_id": {"type": "integer", "description": "项目内图片 id（优先）"},
                "image_path": {"type": "string", "description": "图片绝对路径（没有 image_id 时用）"},
                "box": {
                    "type": "array", "items": {"type": "number"},
                    "description": "可选裁剪框 [x1, y1, x2, y2]（原图像素）",
                },
                "question": {
                    "type": "string",
                    "description": "要问的问题；留空则让模型描述画面",
                },
            },
            required=[],
        ),
        tool_schema(
            "score_crop",
            "用 embedding 快速评估裁剪区域与若干文本概念的相似度（余弦分数，越高越像）。"
            "便宜、可批量，适合预筛/排序；不调用 VLM，不产生文字解释。",
            {
                "image_id": {"type": "integer", "description": "项目内图片 id（优先）"},
                "image_path": {"type": "string", "description": "图片绝对路径（没有 image_id 时用）"},
                "box": {
                    "type": "array", "items": {"type": "number"},
                    "description": "可选裁剪框 [x1, y1, x2, y2]；留空用整图",
                },
                "texts": {
                    "type": "array", "items": {"type": "string"},
                    "description": "要比较的文本概念，如 ['water','sky','boat']",
                },
            },
            required=["texts"],
        ),
        tool_schema(
            "verify_annotation",
            "让 VLM + embedding 判断一条标注是否真的是某类别，返回 "
            "accept/reject/uncertain、置信度、理由和 embedding 分数。"
            "优先传 annotation_id：会自动读取框、类别和 mask，并在图上叠加绿色 mask。"
            "view='full' 时看整图，专门用来判断「mask 有没有漏掉水面」（recall）。"
            "用于低分、贴边、零检出或用户质疑的样本；结论是证据，不是最终标注。",
            {
                "annotation_id": {
                    "type": "integer",
                    "description": "标注 id（推荐）；给了就不必再传 box/class",
                },
                "image_id": {"type": "integer", "description": "项目内图片 id（没有 annotation_id 时用）"},
                "image_path": {"type": "string", "description": "图片绝对路径（没有 image_id 时用）"},
                "box": {
                    "type": "array", "items": {"type": "number"},
                    "description": "框 [x1, y1, x2, y2]（原图像素）；有 annotation_id 时可省略",
                },
                "class_name": {"type": "string", "description": "类别中文名；有 annotation_id 时可省略"},
                "class_name_en": {"type": "string", "description": "类别英文名/提示词；可省略"},
                "mask_index": {
                    "type": "integer",
                    "description": "该图 mask 文件里的下标；有 annotation_id 时自动取",
                },
                "view": {
                    "type": "string",
                    "enum": ["crop", "full"],
                    "description": "crop=只看标注区域（查误标）；full=看整图+mask（查漏标）",
                },
            },
            required=[],
        ),
        tool_schema(
            "vlm_review_task",
            "对已完成的任务做一次**有预算的 VLM 抽查**：自动挑最可疑的标注"
            "（灰区分数/极小目标/clip 低）和零检出图，调用本地 VLM 判断，"
            "把 accept/reject/uncertain、置信度、理由写进复核队列。"
            "只加复核证据，不自动删/补标注；默认每任务 20 条标注 + 5 张零检出图。"
            "任务跑完、用户要求查质量或准备导出前使用；单条标注仍优先 verify_annotation。",
            {
                "task_id": {
                    "type": "string",
                    "description": "任务 id；留空则取当前项目最近一个已完成任务",
                },
                "force": {
                    "type": "boolean",
                    "description": "已经做过时是否强制重跑，默认 false",
                },
                "max_detections": {
                    "type": "integer",
                    "description": "抽查标注数上限，默认用配置（20）",
                },
                "max_zero_images": {
                    "type": "integer",
                    "description": "抽查零检出图上限，默认用配置（5）",
                },
            },
            required=[],
        ),
        tool_schema(
            "list_annotations",
            "按分数/面积/图片检索标注，返回 annotation_id、所在图片、类别、框、分数、"
            "mask 下标等。用于找「最低分的几条」「最大的几条」来复查；"
            "返回的 total 是符合筛选条件的总条数，不受 limit 影响。"
            "只用于复查标注：**不要用它翻页枚举图片或拼 image_ids**（单页可能很大，"
            "翻页会耗尽预算）；要按范围/后半部分重标图片，直接用 create_task 的 "
            "offset/limit/tail。",
            {
                "class_name": {"type": "string", "description": "只看某个类别（中/英文均可）"},
                "image_id": {"type": "integer", "description": "只看某张图"},
                "min_score": {"type": "number", "description": "最低分（含）"},
                "max_score": {"type": "number", "description": "最高分（含）"},
                "order_by": {
                    "type": "string",
                    "enum": ["score_asc", "score_desc", "area_asc", "area_desc", "id"],
                    "description": "排序方式，默认 score_asc",
                },
                "limit": {"type": "integer", "description": "返回条数，默认 20，最多 200；复查一般用 20 以内"},
                "offset": {"type": "integer", "description": "跳过前多少条，用于翻页"},
            },
        ),
        tool_schema(
            "list_zero_detection_images",
            "列出项目里没有任何标注（或没有某类别标注）的图片——零检出图。"
            "用于复查漏标：拿到 image_id 后可 inspect_image 看画面、"
            "再用 create_task(image_ids=[...]) 对单张补跑。",
            {
                "class_name": {"type": "string", "description": "只看这个类别的零检出；留空看全部标注"},
                "limit": {"type": "integer", "description": "返回条数，默认 50，最多 500"},
                "offset": {"type": "integer", "description": "跳过前多少条"},
            },
        ),
        tool_schema(
            "list_tracks",
            "【视频项目】查询当前项目视频的轨道：按类别/确认状态/来源/分数/帧范围"
            "筛选和排序，返回 track_id、起止帧、帧数、分数、source、是否已删除。"
            "用于复核和清理；total 符合条件总数不受 limit 影响。",
            {
                "class_name": {"type": "string", "description": "只看某个类别（中/英文均可）"},
                "status": {
                    "type": "string",
                    "enum": ["all", "verified", "unverified", "deleted"],
                    "description": "确认状态过滤，默认 all（不含已删除）",
                },
                "source": {
                    "type": "string",
                    "enum": ["auto", "manual", "edited", "verified", "imported"],
                    "description": "按来源过滤（可选）",
                },
                "min_score": {"type": "number", "description": "最低分（含）"},
                "max_score": {"type": "number", "description": "最高分（含）"},
                "start_frame": {"type": "integer", "description": "轨道起始帧 >= 该值（可选）"},
                "end_frame": {"type": "integer", "description": "轨道结束帧 <= 该值（可选）"},
                "include_deleted": {"type": "boolean", "description": "是否包含已软删除轨道"},
                "order_by": {
                    "type": "string",
                    "enum": ["score_asc", "score_desc", "start_frame", "frame_count_desc", "id"],
                    "description": "排序方式，默认 score_asc",
                },
                "limit": {"type": "integer", "description": "返回条数，默认 20，最多 200"},
                "offset": {"type": "integer", "description": "跳过前多少条"},
            },
            required=[],
        ),
        tool_schema(
            "verify_tracks",
            "【视频项目】确认或取消确认若干轨道（可恢复，非破坏性）。"
            "track_ids 来自 list_tracks。",
            {
                "track_ids": {"type": "array", "items": {"type": "integer"},
                              "description": "要确认/取消确认的轨道 id"},
                "verified": {"type": "boolean", "description": "true=确认，false=取消确认，默认 true"},
            },
            required=["track_ids"],
        ),
        tool_schema(
            "change_track_class",
            "【视频项目】修改若干轨道的类别。track_ids 来自 list_tracks，"
            "class_name 可用项目类别中文名/英文名。",
            {
                "track_ids": {"type": "array", "items": {"type": "integer"},
                              "description": "要改类别的轨道 id"},
                "class_name": {"type": "string", "description": "目标类别名（中/英文均可）"},
            },
            required=["track_ids", "class_name"],
        ),
        tool_schema(
            "delete_tracks",
            "【视频项目】软删除指定轨道（可恢复）。**不会立即执行**：会生成确认卡片，"
            "用户确认后才真正删除。",
            {
                "track_ids": {"type": "array", "items": {"type": "integer"},
                              "description": "要删除的轨道 id（最多 200 条）"},
                "reason": {"type": "string", "description": "为什么删（显示在确认卡片上）"},
            },
            required=["track_ids"],
        ),
        tool_schema(
            "restore_tracks",
            "【视频项目】恢复已软删除的轨道。",
            {
                "track_ids": {"type": "array", "items": {"type": "integer"},
                              "description": "要恢复的轨道 id"},
            },
            required=["track_ids"],
        ),
        tool_schema(
            "list_tasks",
            "列出本项目已有的标注任务及其进度。",
            {"limit": {"type": "integer", "description": "最多返回几条，默认 10"}},
        ),
        tool_schema(
            "get_task_status",
            "查询某个标注任务的进度与失败原因分布。",
            {"task_id": {"type": "string", "description": "任务 id"}},
            required=["task_id"],
        ),
        tool_schema(
            "list_imports",
            "列出项目已导入的数据集标签批次与覆盖类别。"
            "当用户说「检查这批已有标注」「和原来的标签对比」「看看有没有漏标」时，"
            "先用它确认存在 active 导入批次以及参与对比的类别名。",
            {"limit": {"type": "integer", "description": "最多返回几个批次，默认 10"}},
        ),
        tool_schema(
            "analyze_annotations",
            "对项目或某个任务的标注做**只读**质量检查：重复/嵌套标注、贴边目标、"
            "极小目标、低置信标注各有多少，以及重复簇的保留/可删建议。"
            "默认 scan_all=true 扫描所有有标注的图；返回的 scope.images_scanned "
            "才是真实的扫描范围（旧行为只扫「标注数>1」的图，数字会被误读）。",
            {
                "task_id": {"type": "string", "description": "只看某个任务；留空看全项目"},
                "image_ids": {
                    "type": "array", "items": {"type": "integer"},
                    "description": "只看这些图片（可选）",
                },
                "same_class_only": {
                    "type": "boolean",
                    "description": "只在同类别内判重，默认 true；false 时跨类别也查",
                },
                "scan_all": {
                    "type": "boolean",
                    "description": "是否扫描所有有标注的图（含只有 1 条标注的），默认 true",
                },
                "low_confidence": {
                    "type": "number",
                    "description": "低置信阈值，默认 0.5（注意不要与标注阈值相同）",
                },
                "limit_images": {"type": "integer", "description": "最多扫描多少张有标注的图，默认 200"},
            },
        ),
        tool_schema(
            "dedupe_annotations",
            "**只读预览**重复标注：返回将要清理的条目，但不会删除任何东西。"
            "真正的删除必须由用户在界面的「检查重复」里确认。"
            "人工标注优先保留，同来源时保留分数更高/面积更大的那条。",
            {
                "task_id": {"type": "string", "description": "只看某个任务；留空看全项目"},
                "image_ids": {
                    "type": "array", "items": {"type": "integer"},
                    "description": "只看这些图片（可选）",
                },
                "same_class_only": {"type": "boolean", "description": "默认 true"},
            },
        ),
        tool_schema(
            "list_review_queue",
            "查看复核队列：各状态条数 + 待复核项列表（图片、原因、分数、"
            "signals）。用于汇报「还剩多少待复核」或确认 flag_for_review 是否生效。",
            {
                "state": {
                    "type": "string",
                    "enum": ["pending", "accepted", "fixed", "ignored"],
                    "description": "查看哪个状态，默认 pending",
                },
                "limit": {"type": "integer", "description": "最多返回多少条，默认 50"},
            },
        ),
        tool_schema(
            "flag_for_review",
            "把视觉复查发现的「可疑标注/图片」加入复核队列，附上原因和证据。"
            "这是非破坏性动作：不改标注，只让人在界面里优先看到它们。"
            "同一张图已有待复核项时会更新而不是重复新建（返回 created / updated_existing）。"
            "适合 verify_annotation 返回 reject/uncertain，或整图复查发现漏标的场景。",
            {
                "annotation_ids": {
                    "type": "array", "items": {"type": "integer"},
                    "description": "要送复核的标注 id（与 image_ids 二选一或同时给）",
                },
                "image_ids": {
                    "type": "array", "items": {"type": "integer"},
                    "description": "要送复核的图片 id（适合整图漏标/零检出）",
                },
                "reason": {
                    "type": "string",
                    "description": "给用户看的原因，如「VLM 判断框内是天空，疑似误标」",
                },
                "score": {
                    "type": "number",
                    "description": "复核优先级 0~1，越高越靠前，默认 0.8",
                },
            },
            required=["reason"],
        ),
        tool_schema(
            "delete_annotations",
            "删除指定标注（软删除，可恢复）。**不会立即执行**：会生成确认卡片，"
            "用户在前端点头后才真正删除。只用于视觉复查 + 用户明确同意的误标；"
            "单凭一次 VLM 判断不要删。",
            {
                "annotation_ids": {
                    "type": "array", "items": {"type": "integer"},
                    "description": "要删除的标注 id（最多 200 条）",
                },
                "reason": {
                    "type": "string",
                    "description": "为什么删（会显示在确认卡片上）",
                },
            },
            required=["annotation_ids"],
        ),
        tool_schema(
            "create_task",
            "生成一张「标注计划卡片」等用户确认。**不会立刻开工**——用户在前端点头后"
            "任务才真正创建。**必须先对同一个提示词调用过 probe_prompt**；"
            "图片项目开启分块还必须先 compare_tiling 且建议为 enabled=true，否则拒绝。"
            "单类别用 prompt+class_name；多类别用 classes，且**每个类别的 prompt 都要先"
            "probe**。视频项目（唯一视频）使用 prompt_frame/confidence/"
            "min_track_frames/propagation_direction/replace_auto 等视频方法参数，忽略"
            "tiling/precision/limit/image_ids。"
            "confidence/tiling 留空时自动采用 probe 推荐值。"
            "多类别时每个类别可以使用各自的 confidence / NMS；留空时 confidence 用"
            "该类 probe 建议、NMS 继承任务级。若各类最终阈值不同，汇报时要逐类说明。"
            "只处理一部分图片时用 offset/limit/tail（如后一半、最后 N 张），"
            "**不要用 list_annotations 翻页枚举图片 id**。"
            "调用后请把处理范围、类别、阈值（及视频提示帧）清楚地告诉用户。",
            {
                "prompt_frame": {
                    "type": "integer",
                    "description": "【视频项目】做文本检测的规范分析帧索引，默认 0",
                },
                "min_track_frames": {
                    "type": "integer",
                    "description": "【视频项目】轨道最少保留帧数，默认 3",
                },
                "propagation_direction": {
                    "type": "string",
                    "enum": ["auto", "both", "forward", "backward"],
                    "description": "【视频项目】从提示帧传播方向，默认 auto",
                },
                "replace_auto": {
                    "type": "boolean",
                    "description": "【视频项目】重跑时是否替换旧的未确认自动轨道，默认 true",
                },
                "prompt": {
                    "type": "string",
                    "description": "英文提示词（单类别时用；多类别请用 classes）",
                },
                "class_name": {
                    "type": "string",
                    "description": "中文类别名，用于显示与导出（单类别时用）",
                },
                "classes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "中文类别名，用于显示与导出",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "英文提示词；必须已经 probe 过",
                            },
                            "synonyms": {
                                "type": "array", "items": {"type": "string"},
                                "description": "英文同义词；该类零检出的图会用它兜底",
                            },
                            "negatives": {
                                "type": "array", "items": {"type": "string"},
                                "description": "CLIP 负向词，只影响复核补分与 probe margin",
                            },
                            "confidence": {
                                "type": "number",
                                "description": "该类别的置信度；留空=用该类别 probe 建议值"
                                                "（显式给了任务级 confidence 时用它）",
                            },
                            "nms_iou": {
                                "type": "number",
                                "description": "该类别的 NMS IoU；留空继承任务级。一般不要改",
                            },
                            "nms_containment": {
                                "type": "number",
                                "description": "该类别的包含度抑制；留空继承任务级。一般不要改",
                            },
                            "nms_seam_containment": {
                                "type": "number",
                                "description": "该类别的跨 tile 碎片合并阈值；留空继承任务级。"
                                                "仅分块时有意义",
                            },
                        },
                        "required": ["name", "prompt"],
                    },
                    "description": "多类别计划；与 prompt/class_name 二选一。"
                                   "每个类别的 prompt 都必须先 probe_prompt",
                },
                "confidence": {
                    "type": "number",
                    "description": "任务级默认置信度；classes 项可用自己的 confidence 覆盖。"
                                    "全部留空时每个类别使用自己的 probe 建议值",
                },
                "nms_iou": {
                    "type": "number",
                    "description": "任务级 NMS IoU 默认值（默认 0.6）；"
                                    "classes 项可用自己的 nms_iou 覆盖。一般不要改",
                },
                "nms_containment": {
                    "type": "number",
                    "description": "任务级包含度抑制默认值（默认 0.85）；"
                                    "classes 项可用自己的 nms_containment 覆盖。一般不要改",
                },
                "nms_seam_containment": {
                    "type": "number",
                    "description": "任务级跨 tile 碎片合并默认值（默认 0.15）；"
                                    "classes 项可用自己的 nms_seam_containment 覆盖。"
                                    "仅分块时有意义",
                },
                "limit": {
                    "type": "integer",
                    "description": "最多处理多少张；不填则全部（配合 offset/tail 选取一段）",
                },
                "offset": {
                    "type": "integer",
                    "description": "跳过前 offset 张项目图片（默认 0，按项目图片 id 升序）；"
                                   "tail=true 时表示从末尾往前跳过 offset 张。"
                                   "例如后一半：offset=总图数//2；最后 10 张：tail=true, limit=10",
                },
                "tail": {
                    "type": "boolean",
                    "description": "true=从项目图片末尾开始选取（最后 limit 张）；"
                                   "默认 false=从开头开始。用于「后一半」「最后 N 张」重标，"
                                   "不要用 list_annotations 翻页拼 image_ids",
                },
                "image_ids": {
                    "type": "array", "items": {"type": "integer"},
                    "description": "只处理这些图片 id（局部补跑，如漏标的那几张）；"
                                   "给了就忽略 limit/offset/tail",
                },
                "tiling": {
                    "type": "boolean",
                    "description": "是否启用分块；留空=所有类别都建议开启时才开。"
                                   "true 必须每个类别都有 compare_tiling 且建议开启",
                },
                "precision": {
                    "type": "string",
                    "enum": ["fast", "standard", "precise"],
                    "description": "precise=对每个检出裁剪放大再分割，边缘更准但明显更慢",
                },
                "synonyms": {
                    "type": "array", "items": {"type": "string"},
                    "description": "单类别时的英文同义词；多类别请写进 classes 对应项",
                },
                "negatives": {
                    "type": "array", "items": {"type": "string"},
                    "description": "单类别时的 CLIP 负向词；多类别请写进 classes 对应项",
                },
            },
            required=[],
        ),
        tool_schema(
            "create_comparison",
            "生成一张「对比任务」确认卡片：以已导入标签为 baseline，用 SAM3 重新推理，"
            "结果只写候选，不覆盖原标注。用户确认后才真正创建；任务结束后差异会进入"
            "**现有复核队列**，由用户逐实例选择采用新/保留原/两者都留。"
            "仅在项目有 active 导入批次时可用；类别必须是项目已有类别。",
            {
                "class_names": {
                    "type": "array", "items": {"type": "string"},
                    "description": "参与对比的类别名（项目已有类别，可用中文名/英文名/同义词）",
                },
                "prompt": {
                    "type": "string",
                    "description": "英文提示词；留空用第一个类别的英文名",
                },
                "confidence": {"type": "number", "description": "置信度阈值，默认 0.35"},
                "tiling": {"type": "boolean", "description": "是否启用分块放大"},
                "precision": {
                    "type": "string",
                    "enum": ["fast", "standard", "precise"],
                    "description": "默认 standard；precise 更贴合但更慢",
                },
                "scope": {
                    "type": "string",
                    "enum": ["baseline", "all"],
                    "description": "baseline=只对比导入批次图片（默认）；all=全项目",
                },
                "match_iou": {"type": "number", "description": "匹配阈值，默认 0.5"},
                "unchanged_iou": {"type": "number", "description": "视为未变化阈值，默认 0.8"},
                "import_id": {"type": "string", "description": "指定导入批次；留空用最新 active 批次"},
            },
            required=["class_names"],
        ),
        tool_schema(
            "export_dataset",
            "生成当前项目的数据集导出确认卡片：只计算预览（数量、类别分布、"
            "警告、输出目录），不写盘；用户确认卡片后才会真正导出。图片项目与导出页"
            "参数对齐：format、split_mode、ratios、seed、stratified、image_mode、"
            "only_verified、include_empty、output_name、class_names。"
            "视频项目（一视频一项目、不划分）支持 kind（coco-video / frame-dataset / "
            "overlay-mp4）及对应帧/轨道/分辨率选项；不要传 split_mode/ratios。"
            "用户已说出的设置直接填入，未提到的留空使用默认值，用户还能在卡片上修改并实时预览。",
            {
                "kind": {
                    "type": "string",
                    "enum": ["coco-video", "frame-dataset", "overlay-mp4"],
                    "description": "【视频项目】导出产物，默认 coco-video",
                },
                "format": {
                    "type": "string",
                    "enum": ["yolo-detect", "yolo-segment", "coco", "voc", "labelme"],
                    "description": "导出格式/方法，默认 yolo-detect（视频 frame-dataset 使用）",
                },
                "frame_start": {"type": "integer", "description": "【视频项目】起始分析帧索引，默认 0"},
                "frame_end": {"type": "integer", "description": "【视频项目】结束分析帧索引（可选）"},
                "frame_stride": {"type": "integer", "description": "【视频项目】帧步长，默认 1"},
                "only_annotated_frames": {
                    "type": "boolean",
                    "description": "【视频项目】是否只导出有轨道的帧，默认 true",
                },
                "video_mode": {
                    "type": "string",
                    "enum": ["symlink", "copy", "none"],
                    "description": "【视频项目】视频文件/帧图像处理方式，默认 symlink（帧数据集常用 copy/none）",
                },
                "segmentation_format": {
                    "type": "string",
                    "enum": ["rle", "polygon"],
                    "description": "【视频项目】COCO-Video 分割格式，默认 rle",
                },
                "frame_size": {
                    "type": "string",
                    "enum": ["original", "analysis", "max_side"],
                    "description": "【视频项目】导出帧分辨率，默认 original",
                },
                "frame_max_side": {"type": "integer", "description": "【视频项目】自定义长边像素"},
                "image_format": {
                    "type": "string",
                    "enum": ["jpg", "png"],
                    "description": "【视频项目】抽取帧图片格式，默认 jpg",
                },
                "overlay_fps": {"type": "number", "description": "【视频项目】叠加预览帧率，0=按分析帧率"},
                "burn_score": {"type": "boolean", "description": "【视频项目】叠加标签是否显示分数"},
                "materialize_frames": {
                    "type": "boolean",
                    "description": "【视频项目】COCO-Video 是否同时落盘帧图像，默认 true",
                },
                "split_mode": {
                    "type": "string",
                    "enum": ["none", "ratios"],
                    "description": "划分方式：none=单文件夹（默认）；ratios=按比例分 train/val/test",
                },
                "ratios": {
                    "type": "array", "items": {"type": "number"},
                    "description": "train/val/test 比例，如 [0.8, 0.1, 0.1]",
                },
                "seed": {
                    "type": "integer",
                    "description": "划分随机种子，默认 42",
                },
                "stratified": {
                    "type": "boolean",
                    "description": "是否按类别分层划分，默认 true",
                },
                "image_mode": {
                    "type": "string",
                    "enum": ["symlink", "copy", "none"],
                    "description": "图片写入方式：symlink（默认）/copy/none（只出标签）",
                },
                "only_verified": {
                    "type": "boolean",
                    "description": "是否只导出人工确认过的标注，默认 false",
                },
                "include_empty": {
                    "type": "boolean",
                    "description": "是否包含无标注图片作为背景负样本，默认 true",
                },
                "output_name": {
                    "type": "string",
                    "description": "导出位置（data/exports 下的目录名）；留空用「项目名_格式」",
                },
                "class_names": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "可选：导出标签名称覆盖 {项目标签名或class_id: 导出标签名}，"
                                   "如 {\"船\": \"ship\"}；只影响本次导出的标签名，不修改项目",
                },
            },
            required=[],
        ),
        tool_schema(
            "list_exports",
            "只读查询当前项目最近的导出记录（输出目录、格式、数量、警告、时间）。"
            "用于回答「上次导出到哪/导出了多少/有哪些历史导出」；不会触发导出。",
            {
                "limit": {
                    "type": "integer",
                    "description": "返回最近多少条，默认 10，最多 50",
                },
            },
            required=[],
        ),
        tool_schema(
            "get_model_state",
            "查看项目当前标注使用的模型（含来源说明）以及可选模型、自动化开关、"
            "模型训练状态（已确认图片/视频确认帧数、覆盖类别、train/val/gate 计数、"
            "最近训练任务）。视频项目按人工确认轨道帧统计与训练。"
            "讨论切换模型、回滚、微调训练前先调用本工具，不要凭记忆猜模型 id。",
            {},
        ),
        tool_schema(
            "get_training_status",
            "查看项目模型训练任务的状态与结果：不传 run_id 时取当前排队/运行中或最近一次"
            "任务；返回每类闸门结论（通过/拒绝/样本不足、ΔAP50、ΔF1、阈值）和自动绑定结果。",
            {
                "run_id": {
                    "type": "integer",
                    "description": "训练任务 id；留空则查看当前或最近一次训练",
                },
            },
        ),
        tool_schema(
            "start_training",
            "提交项目级多类模型微调训练（必须经用户确认后才会入队）。"
            "图片项目使用整图已确认的全部类别标注；视频项目使用人工确认（verified/manual/"
            "edited/imported）轨道在规范分析帧上的 bbox。一次训练一个模型；"
            "受已确认图片/帧数、train/val/gate 最少样本、数据指纹去重与单并发限制。"
            "训练完成后按类别闸门评估，通过类别在自动绑定开启时自动上线。不要用它重跑标注任务。",
            {
                "reason": {
                    "type": "string",
                    "description": "向用户说明为什么现在训练（可选）",
                },
            },
        ),
        tool_schema(
            "select_model",
            "为项目选择/切换标注使用的模型（必须经用户确认）。model_id 必须来自 "
            "get_model_state 的 model_options；基座为 base-sam3。共享模型需已在目标项目"
            "通过闸门，未覆盖的类别保持原绑定。",
            {
                "model_id": {
                    "type": "string",
                    "description": "get_model_state 返回的 model_options 中的 model_id",
                },
                "reason": {
                    "type": "string",
                    "description": "切换原因（可选）",
                },
            },
            required=["model_id"],
        ),
        tool_schema(
            "rollback_model",
            "将项目所有类别回滚到 SAM3 基座模型（必须经用户确认）。用于撤销手动选择或"
            "自动闸门绑定的模型。",
            {
                "reason": {
                    "type": "string",
                    "description": "回滚原因（可选）",
                },
            },
        ),
        tool_schema(
            "set_model_automation",
            "调整模型自动化开关（必须经用户确认）：项目自动绑定 auto_route、"
            "项目自动训练 auto_train，或全局自动绑定/训练（影响所有项目）。"
            "只传需要修改的布尔项；至少传一项。",
            {
                "project_auto_route": {"type": "boolean", "description": "项目是否允许自动绑定模型"},
                "project_auto_train": {"type": "boolean", "description": "项目是否允许达标自动训练"},
                "global_auto_route": {"type": "boolean", "description": "全局自动绑定开关（所有项目）"},
                "global_auto_train": {"type": "boolean", "description": "全局自动训练开关（所有项目）"},
                "reason": {"type": "string", "description": "调整原因（可选）"},
            },
        ),
        tool_schema(
            "ask_human",
            "向用户提问并等待答复。遇到路径不明确、类别名有歧义、"
            "或需要人在拼图上确认时使用。**调用后会话会挂起**，直到用户答复。",
            {
                "question": {"type": "string", "description": "要问用户的问题"},
                "options": {
                    "type": "array", "items": {"type": "string"},
                    "description": "可选项，供用户点选；也可以不提供让用户自由输入",
                },
            },
            required=["question"],
        ),
    ]


# 自动模式下工具描述需要强调“系统会自动批准”，否则模型仍按手动模式在文字里反问。
_AUTO_MODE_TOOL_PREFIX = {
    "create_task": (
        "【自动模式】调用后系统会立即自动批准并创建任务（随后等待后台完成），"
        "不要等待用户确认，也禁止只输出文字询问是否建立全量/开始标注任务。"
    ),
    "create_comparison": (
        "【自动模式】调用后系统会自动批准并创建对比任务；不要等待用户确认。"
    ),
    "delete_annotations": (
        "【自动模式】调用后系统会自动批准并执行删除（可恢复）；不要等待用户确认。"
    ),
    "delete_tracks": (
        "【自动模式】调用后系统会自动批准并执行轨道删除（可恢复）；不要等待用户确认。"
    ),
    "start_training": (
        "【自动模式】调用后系统会自动批准并提交训练入队；不要等待用户确认。"
    ),
    "select_model": (
        "【自动模式】调用后系统会自动批准并切换模型；不要等待用户确认。"
    ),
    "rollback_model": (
        "【自动模式】调用后系统会自动批准并回滚模型；不要等待用户确认。"
    ),
    "set_model_automation": (
        "【自动模式】调用后系统会自动批准并修改自动化设置；不要等待用户确认。"
    ),
    "export_dataset": (
        "【自动模式】导出仍属于外部边界：调用后生成导出确认卡片，"
        "仍须用户点击确认后才写盘；请直接调用本工具，不要在文字里逐项询问导出参数。"
    ),
}

_AUTO_MODE_TOOL_REPLACEMENTS = (
    (
        "生成一张「标注计划卡片」等用户确认。**不会立刻开工**——用户在前端点头后任务才真正创建。",
        "（自动模式）调用后由系统自动批准并立即创建任务，无需等待用户确认。",
    ),
    (
        "生成一张「对比任务」确认卡片：",
        "（自动模式）调用后系统自动批准并创建对比任务：",
    ),
    (
        "用户确认后才真正创建；",
        "无需等待用户确认；",
    ),
    (
        "**不会立即执行**：会生成确认卡片，用户在前端点头后才真正删除。",
        "（自动模式）调用后由系统自动批准并执行软删除，无需等待用户确认。",
    ),
    (
        "**不会立即执行**：会生成确认卡片，用户确认后才真正删除。",
        "（自动模式）调用后由系统自动批准并执行软删除，无需等待用户确认。",
    ),
    (
        "（必须经用户确认后才会入队）",
        "（自动模式：调用后由系统自动批准入队）",
    ),
    (
        "（必须经用户确认）",
        "（自动模式：调用后由系统自动批准执行）",
    ),
    (
        "调用后请把处理范围、类别、阈值（及视频提示帧）清楚地告诉用户。",
        "先用简洁文字说明处理范围、类别、阈值（及视频提示帧），随即调用本工具；不要询问用户是否创建。",
    ),
)


def _auto_mode_tool_schemas(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """自动模式工具定义：去掉 ask_human，并把“等用户确认”的说明改为自动批准。"""
    out: list[dict[str, Any]] = []
    for schema in schemas:
        fn = schema.get("function") or {}
        name = str(fn.get("name") or "")
        if name == "ask_human":
            # 自动模式不能向用户提问；不提供给模型，避免它选择这个工具后卡住。
            continue
        desc = str(fn.get("description") or "")
        for old, new in _AUTO_MODE_TOOL_REPLACEMENTS:
            desc = desc.replace(old, new)
        prefix = _AUTO_MODE_TOOL_PREFIX.get(name)
        if prefix:
            desc = prefix + desc
        if desc != str(fn.get("description") or ""):
            out.append({**schema, "function": {**fn, "description": desc}})
        else:
            out.append(schema)
    return out


# --------------------------------------------------------------------------- #
# 模型/训练结果精简
# --------------------------------------------------------------------------- #

def _compact_gate(gate: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("passed_classes", "macro_ap50", "macro_delta_ap50"):
        if key in gate:
            out[key] = gate.get(key)
    classes: dict[str, Any] = {}
    for name, row in (gate.get("classes") or {}).items():
        if not isinstance(row, dict):
            continue
        item: dict[str, Any] = {}
        for key in ("decision", "passed", "threshold", "base_threshold",
                    "delta_ap50", "delta_f1", "val_boxes", "gate_boxes", "reason"):
            if key in row:
                item[key] = row.get(key)
        for side in ("base", "candidate"):
            metrics = row.get(side)
            if isinstance(metrics, dict):
                item[side] = {k: metrics.get(k) for k in
                              ("ap50", "f1", "precision", "recall", "threshold")
                              if k in metrics}
        classes[str(name)] = item
    if classes:
        out["classes"] = classes
    return out


def _compact_training_run(run: dict[str, Any] | None, *, details: bool = False) -> dict[str, Any] | None:
    if not run:
        return None
    config = run.get("config_json") or {}
    metrics = run.get("metrics_json") or {}
    out: dict[str, Any] = {}
    for key in ("id", "state", "trigger", "created_at", "started_at",
                "finished_at", "model_id", "gate_passed", "error",
                "data_fingerprint"):
        if key in run and run.get(key) is not None:
            out[key] = run.get(key)
    out["classes"] = run.get("classes_json") or config.get("classes") or []
    out["counts"] = metrics.get("counts") or config.get("selection_counts") or {}
    out["positive_counts"] = (metrics.get("positive_counts")
                              or config.get("positive_counts") or {})
    out["class_counts"] = metrics.get("class_counts") or config.get("class_counts") or {}
    gate = metrics.get("gate")
    if isinstance(gate, dict) and gate:
        out["gate"] = _compact_gate(gate) if details else {
            k: gate.get(k) for k in ("passed_classes", "macro_ap50", "macro_delta_ap50")
            if k in gate
        }
    if details and isinstance(metrics.get("binding"), dict):
        out["binding"] = metrics.get("binding")
    if details and isinstance(metrics.get("prompt_map"), dict):
        out["prompt_map"] = metrics.get("prompt_map")
    if isinstance(run.get("progress"), dict) and run.get("progress"):
        out["progress"] = run.get("progress")
    return out


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #

class ToolRegistry:
    """把工具名映射到确定性实现。"""

    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        project = repo.get_project(ctx.project_id) if ctx.project_id else None
        self.media_type = str((project or {}).get("media_type") or "image")
        self._impl = {
            "folder_stats": self._folder_stats,
            "list_images_sample": self._list_images_sample,
            "read_annotation_file": self._read_annotation_file,
            "probe_prompt": self._probe_prompt,
            "compare_tiling": self._compare_tiling,
            "probe_variants": self._probe_variants,
            "recommend_params": self._recommend_params,
            "name_crop": self._name_crop,
            "inspect_image": self._inspect_image,
            "score_crop": self._score_crop,
            "verify_annotation": self._verify_annotation,
            "vlm_review_task": self._vlm_review_task,
            "list_annotations": self._list_annotations,
            "list_zero_detection_images": self._list_zero_detection_images,
            "list_tracks": self._list_tracks,
            "verify_tracks": self._verify_tracks,
            "change_track_class": self._change_track_class,
            "delete_tracks": self._delete_tracks,
            "restore_tracks": self._restore_tracks,
            "list_tasks": self._list_tasks,
            "get_task_status": self._get_task_status,
            "list_imports": self._list_imports,
            "analyze_annotations": self._analyze_annotations,
            "dedupe_annotations": self._dedupe_annotations,
            "list_review_queue": self._list_review_queue,
            "flag_for_review": self._flag_for_review,
            "delete_annotations": self._delete_annotations,
            "create_task": self._create_task,
            "create_comparison": self._create_comparison,
            "export_dataset": self._export_dataset,
            "list_exports": self._list_exports,
            "get_model_state": self._get_model_state,
            "get_training_status": self._get_training_status,
            "start_training": self._start_training,
            "select_model": self._select_model,
            "rollback_model": self._rollback_model,
            "set_model_automation": self._set_model_automation,
            "ask_human": self._ask_human,
        }
        self._image_only = {
            "read_annotation_file", "compare_tiling", "probe_variants",
            "recommend_params", "name_crop", "inspect_image", "score_crop",
            "verify_annotation", "vlm_review_task", "list_annotations",
            "list_zero_detection_images", "list_imports", "analyze_annotations",
            "dedupe_annotations", "list_review_queue", "flag_for_review",
            "delete_annotations", "create_comparison",
        }
        self._video_only = {
            "list_tracks", "verify_tracks", "change_track_class",
            "delete_tracks", "restore_tracks",
        }

    @property
    def is_video(self) -> bool:
        return self.media_type == "video"

    @property
    def is_auto_mode(self) -> bool:
        return str(self.ctx.session_mode or "manual").strip().lower() == "auto"

    def _auto_mode_hint(self, text: str = "") -> str:
        if not self.is_auto_mode:
            return ""
        body = text or (
            "内部动作由系统自动批准执行；不要等待用户确认，直接调用工具继续。"
        )
        return f"\n【自动模式】{body}"

    def schemas(self) -> list[dict[str, Any]]:
        schemas = tool_schemas()
        if self.is_auto_mode:
            return _auto_mode_tool_schemas(schemas)
        return schemas

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """执行一个工具。异常被转成结构化错误，便于回灌给 LLM 让它改。"""
        impl = self._impl.get(name)
        if impl is None:
            return {"ok": False, "error": f"未知工具 {name!r}",
                    "available": sorted(self._impl)}
        if self.is_video and name in self._image_only:
            return {"ok": False, "error": f"视频项目不支持工具 {name!r}",
                    "hint": "视频项目请使用探针/计划卡/任务/轨道工具/导出工具；"
                            "交互拉框和加点新增轨道由用户在前端画面完成。"}
        if not self.is_video and name in self._video_only:
            return {"ok": False, "error": f"工具 {name!r} 仅用于视频项目",
                    "hint": "图片项目请使用 list_annotations / delete_annotations 等图片工具。"}
        # 每次工具调用都有自己的整体 deadline；长任务在内部循环里主动检查。
        try:
            limit = float(get_config().get("agent.tool_deadline_seconds", 900) or 0)
        except (TypeError, ValueError):
            limit = 900.0
        previous = self.ctx.deadline
        self.ctx.deadline = time.monotonic() + limit if limit > 0 else None
        try:
            try:
                result = impl(**arguments)
                if isinstance(result, dict) and "ok" not in result:
                    result["ok"] = True
                return result
            except ToolError as exc:
                return {"ok": False, "error": str(exc)}
            except TypeError as exc:
                # 参数不匹配是最常见的失败（LLM 少给/多给了字段）
                return {"ok": False, "error": f"参数不匹配：{exc}",
                        "hint": "请检查必填字段是否齐全"}
            except Exception as exc:  # noqa: BLE001
                logger.exception("工具 %s 执行异常", name)
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            self.ctx.deadline = previous

    # ------------------------------------------------------------------ #
    # 内部数据边界：Agent 只能访问当前项目已有数据
    # ------------------------------------------------------------------ #

    def _project_roots(self) -> list[Path] | None:
        """当前项目允许的目录根：root_dir + 已登记额外来源。

        项目不存在/无库上下文（单测里的合成 ToolContext）返回 None，此时不做
        项目级限制，由 storage 的全局白名单兜底。
        """
        try:
            project = repo.get_project(self.ctx.project_id)
        except Exception:  # noqa: BLE001 - 无库上下文时退回全局沙箱
            return None
        if not project:
            return None
        roots: list[Path] = []
        root_dir = str(project.get("root_dir") or "").strip()
        if root_dir:
            try:
                roots.append(Path(root_dir).resolve())
            except OSError:
                pass
        settings = project.get("settings_json") or {}
        if isinstance(settings, dict):
            for item in settings.get("sources") or []:
                if isinstance(item, dict) and item.get("path"):
                    try:
                        roots.append(Path(str(item["path"])).resolve())
                    except OSError:
                        pass
        return roots

    def _ensure_project_path(self, resolved: Path, label: str = "路径") -> None:
        """项目外路径一律拒绝：外部数据必须由用户在界面按钮操作。"""
        roots = self._project_roots()
        if roots is None:
            return
        if not roots or not storage.is_under(resolved, roots):
            raise ToolError(
                f"{label}不在当前项目范围内：{resolved}。"
                "系统与外部数据的交互（导入图片/标签/数据集、读写项目外目录、导出）"
                "必须由用户在界面通过按钮操作；Agent 只能操作项目内已有数据。"
            )

    def _project_source(self, *, required: bool = False) -> str | None:
        """当前任务可用的项目图片目录；无显式 source 时回落到项目 root_dir。"""
        source = (self.ctx.draft_spec.get("images") or {}).get("source")
        if not source:
            try:
                project = repo.get_project(self.ctx.project_id)
            except Exception:  # noqa: BLE001
                project = None
            if project:
                source = str(project.get("root_dir") or "").strip() or None
        if not source:
            if required:
                raise ToolError(
                    "当前项目还没有可用的图片目录。请让用户在界面点击「导入数据」"
                    "添加图片；Agent 不能读取项目外目录或自动导入外部数据。"
                )
            return None
        roots = self._project_roots()
        if roots is None:
            # 单测/无库上下文的合成 ToolContext：保持原有行为，由 storage
            # 的全局白名单在真正读目录时兜底。
            return str(source)
        try:
            resolved = storage.resolve_dir(source)
        except storage.PathNotFound as exc:
            raise ToolError(str(exc)) from exc
        except storage.PathNotAllowed as exc:
            raise ToolError(f"路径不在允许范围内：{exc}") from exc
        self._ensure_project_path(resolved, "图片目录")
        return str(resolved)

    # ------------------------------------------------------------------ #
    # 查询类
    # ------------------------------------------------------------------ #

    def _project_video(self) -> dict[str, Any]:
        from ..services import media, video_store

        video = media.project_video(self.ctx.project_id)
        if video is None:
            raise ToolError("项目里还没有视频，请先导入唯一视频")
        video["track_counts"] = video_store.video_track_counts(int(video["id"]))
        return video

    def _folder_stats(self, path: str = "", recursive: bool = True) -> dict[str, Any]:
        if self.is_video:
            from ..services import video_media, video_store, video_tasks

            video = self._project_video()
            video["browser_playable"] = video_media.browser_playable(video)
            tasks = video_store.list_tasks(self.ctx.project_id, limit=5)
            for t in tasks:
                if t.get("media_type") == "video":
                    t["progress"] = video_tasks.task_progress(t["id"])
            return {
                "ok": True,
                "media_type": "video",
                "video_id": int(video["id"]),
                "name": Path(str(video.get("rel_path") or "video")).name,
                "rel_path": video.get("rel_path") or "",
                "width": int(video.get("width") or 0),
                "height": int(video.get("height") or 0),
                "fps": float(video.get("fps") or 0),
                "duration": float(video.get("duration") or 0),
                "frame_count": int(video.get("frame_count") or 0),
                "codec": video.get("codec") or "",
                "container": video.get("container") or "",
                "analysis_fps": float(video.get("analysis_fps") or 0),
                "analysis_width": int(video.get("analysis_width") or 0),
                "analysis_height": int(video.get("analysis_height") or 0),
                "analysis_frame_count": int(video.get("analysis_frame_count") or 0),
                "start_sec": float(video.get("start_sec") or 0),
                "end_sec": video.get("end_sec"),
                "browser_playable": bool(video.get("browser_playable")),
                "proxy_state": video.get("proxy_state") or "",
                "proxy_error": video.get("proxy_error") or "",
                "status": video.get("status") or "",
                "track_counts": video.get("track_counts") or {},
                "classes": [
                    {"id": int(c["id"]), "name": c["name"], "name_en": c.get("name_en") or ""}
                    for c in repo.list_classes(self.ctx.project_id)
                ],
                "recent_tasks": [
                    {"id": t["id"], "name": t.get("name") or "",
                     "state": t.get("state") or "", "progress": t.get("progress")}
                    for t in tasks
                ],
                "note": "项目只有一个视频；请用 probe_prompt 抽样分析帧探测，"
                        "再通过 create_task 计划卡片确认创建视频跟踪任务。",
            }
        if not str(path or "").strip():
            raise ToolError("图片项目需要提供文件夹绝对路径 path")
        try:
            resolved = storage.resolve_dir(path)
        except storage.PathNotAllowed as exc:
            raise ToolError(f"路径不在允许范围内：{exc}") from exc
        except storage.PathNotFound as exc:
            raise ToolError(str(exc)) from exc
        self._ensure_project_path(resolved, "目录")

        summary = storage.folder_summary(
            str(resolved), sample=6, refs=_cached_refs(resolved)
        )
        # 顺带给出「是否已经在项目里索引过」，便于判断要不要先索引
        summary["already_indexed"] = repo.count_images(self.ctx.project_id)
        self._remember_folder(str(resolved))
        return summary

    def _list_images_sample(self, path: str = "", n: int = 8) -> dict[str, Any]:
        if self.is_video:
            from ..services import video_media

            video = self._project_video()
            total = int(video.get("analysis_frame_count") or 0)
            if total <= 0:
                raise ToolError("视频没有可用的规范分析帧")
            picked = _sample_frame_indices(total, n)
            return {
                "ok": True,
                "media_type": "video",
                "video_id": int(video["id"]),
                "count": total,
                "sample": [{
                    "frame_index": idx,
                    "timestamp": round(video_media.frame_timestamp(video, idx), 3),
                    "rel_path": f"frame_{idx:06d}.jpg",
                    "width": int(video.get("analysis_width") or video.get("width") or 0),
                    "height": int(video.get("analysis_height") or video.get("height") or 0),
                } for idx in picked],
                "note": "视频以规范分析帧网格抽样；具体探测请用 probe_prompt。",
            }
        if not str(path or "").strip():
            raise ToolError("图片项目需要提供文件夹绝对路径 path")
        try:
            resolved = storage.resolve_dir(path)
        except (storage.PathNotAllowed, storage.PathNotFound) as exc:
            raise ToolError(str(exc)) from exc
        self._ensure_project_path(resolved, "目录")
        refs = _cached_refs(resolved)
        if not refs:
            raise ToolError(f"文件夹里没有找到图片：{path}")
        self._remember_folder(str(resolved))
        picked = storage.sample_refs(refs, max(1, min(int(n), 50)), seed=0)
        return {
            "count": len(refs),
            "sample": [
                {"rel_path": r.rel_path, "width": r.width, "height": r.height}
                for r in picked
            ],
        }

    def _remember_folder(self, path: str) -> None:
        """把已确认的文件夹记进会话草稿。

        为什么需要：`probe_prompt` 与 `create_task` 都要知道「标哪个文件夹」，
        它们从 `ctx.draft_spec["images"]["source"]` 读。而会话刚建时 spec 是空的——
        如果没有这一笔，模型调完 folder_stats 确认了路径，下一步探测仍会报
        「还不知道要标注哪个文件夹」，整条链路走不下去。
        `folder_stats` / `list_images_sample` 正是模型用来确认路径的工具，
        所以在这里落库最自然。
        """
        if not self.ctx.session_id:
            return
        session = repo.get_session(self.ctx.session_id)
        if session is None:
            return
        spec = dict(session.get("spec_json") or {})
        images = dict(spec.get("images") or {})
        if images.get("source") == path:
            return
        images["source"] = path
        spec["images"] = images
        repo.update_session(self.ctx.session_id, spec=spec)
        # 同一轮 _run() 里的后续工具调用也要立刻看到，不能等下一轮读库
        self.ctx.draft_spec = spec

    def _read_annotation_file(self, image_path: str,
                              annotation_path: str = "") -> dict[str, Any]:
        """解析示例图的标注文件。

        支持 YOLO(.txt) / COCO(.json) / LabelMe(.json) / VOC(.xml) 四种——
        用户手上的示例图标注格式不确定，自动识别比让他指定更省事。
        """
        img = Path(image_path)
        try:
            img = storage.resolve_under_roots(img)
        except storage.PathNotAllowed as exc:
            raise ToolError(str(exc)) from exc
        self._ensure_project_path(img, "图片")
        if not img.exists():
            raise ToolError(f"图片不存在：{img}")

        candidates: list[Path] = []
        if annotation_path:
            try:
                ann_path = storage.resolve_under_roots(annotation_path)
            except storage.PathNotAllowed as exc:
                raise ToolError(str(exc)) from exc
            self._ensure_project_path(ann_path, "标注文件")
            candidates.append(ann_path)
        else:
            for ext in (".txt", ".json", ".xml"):
                candidates.append(img.with_suffix(ext))
            candidates.append(img.parent / "annotations" / f"{img.stem}.json")

        found = next((c for c in candidates if c.exists()), None)
        if found is None:
            return {
                "found": False,
                "tried": [str(c) for c in candidates],
                "hint": "没找到标注文件。可以改用 name_crop 让视觉模型识别框内物体，"
                        "或直接问用户类别名。",
            }
        try:
            found = storage.resolve_under_roots(found)
        except storage.PathNotAllowed as exc:
            raise ToolError(str(exc)) from exc
        self._ensure_project_path(found, "标注文件")

        from ..utils import imageio

        width, height = imageio.image_size(img)
        boxes = _parse_annotation(found, width, height)
        return {
            "found": True,
            "annotation_path": str(found),
            "image_size": [width, height],
            "box_count": len(boxes),
            "boxes": boxes[:50],
            "hint": "这些框是**示例图自身**的坐标。跨图迁移请用类别名做文本提示，"
                    "不要把框直接搬到别的图上（除非是同机位序列）。",
        }

    def _list_tasks(self, limit: int = 10) -> dict[str, Any]:
        from ..services import video_tasks

        tasks = repo.list_tasks(self.ctx.project_id, limit=int(limit))
        for t in tasks:
            if str(t.get("media_type") or "image") == "video":
                t["progress"] = video_tasks.task_progress(t["id"])
        return {"tasks": tasks}

    def _get_task_status(self, task_id: str) -> dict[str, Any]:
        from ..services import media

        try:
            return media.summarize_task(task_id)
        except Exception as exc:  # noqa: BLE001 - TaskError/VideoTaskError 均为 ValueError
            if isinstance(exc, ValueError):
                raise ToolError(str(exc)) from exc
            raise

    def _list_imports(self, limit: int = 10) -> dict[str, Any]:
        """列出导入批次及每个批次覆盖的类别，供对比任务选类别。"""
        from ..services import import_store

        active = import_store.get_active_import(self.ctx.project_id)
        rows = import_store.list_imports(
            self.ctx.project_id, limit=max(1, min(int(limit), 50)),
        )
        out = []
        for imp in rows:
            class_rows = db.query_all(
                "SELECT c.id, c.name, c.name_en, COUNT(a.id) AS n "
                "FROM annotation a JOIN class_label c ON c.id = a.class_id "
                "WHERE a.import_id = ? AND a.deleted_at IS NULL "
                "GROUP BY c.id ORDER BY n DESC",
                (imp["id"],),
            )
            out.append({
                "id": imp["id"],
                "name": imp.get("name", ""),
                "format": imp.get("format", ""),
                "state": imp.get("state", ""),
                "image_count": len(import_store.list_import_image_ids(imp["id"])),
                "classes": [
                    {"id": int(r["id"]), "name": r["name"],
                     "name_en": r["name_en"], "count": int(r["n"])}
                    for r in class_rows
                ],
            })
        return {
            "active_import_id": active["id"] if active else None,
            "imports": out,
            "project_classes": [
                {"id": int(c["id"]), "name": c["name"], "name_en": c["name_en"]}
                for c in repo.list_classes(self.ctx.project_id)
            ],
            "note": (
                "有 active 导入批次时，可用 create_comparison 发起「原标签 vs 新推理」对比；"
                "对比结果统一进入复核队列。"
                if active else
                "项目还没有 active 导入批次。需要先让用户在「导入标签」里导入已有标签。"
            ),
        }

    def _analyze_annotations(
        self,
        task_id: str = "",
        image_ids: list[int] | None = None,
        same_class_only: bool = True,
        limit_images: int = 200,
        scan_all: bool = True,
        low_confidence: float = 0.5,
    ) -> dict[str, Any]:
        """只读质量检查：重复、贴边、极小、低置信。

        ``scan_all`` 默认 True：旧实现只扫「标注数 > 1」的图，Agent 会把
        ``images_scanned`` 误读成扫描上限，进而把贴边/低置信数字当成全量。
        """
        from ..services import quality as quality_service

        return quality_service.analyze(
            self.ctx.project_id,
            task_id=task_id or None,
            image_ids=image_ids,
            same_class_only=bool(same_class_only),
            limit_images=int(limit_images),
            scan_all=bool(scan_all),
            low_confidence=float(low_confidence),
        )

    def _dedupe_annotations(
        self,
        task_id: str = "",
        image_ids: list[int] | None = None,
        same_class_only: bool = True,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """只做预览。删除动作必须由用户在界面确认，模型不能直接删。

        参数 dry_run 保留只是为了兼容旧调用；无论传什么都不会真正删除。
        """
        from ..services import quality as quality_service

        result = quality_service.dedupe(
            self.ctx.project_id,
            task_id=task_id or None,
            image_ids=image_ids,
            same_class_only=bool(same_class_only),
            dry_run=True,
        )
        result["note"] = (
            "这只是预览。请让用户在顶部「检查重复」里查看并确认删除；"
            "Agent 不会直接删除标注。"
        )
        return result

    def _list_review_queue(self, state: str = "pending",
                           limit: int = 50) -> dict[str, Any]:
        """查看复核队列（只读）。"""
        state = state if state in ("pending", "accepted", "fixed", "ignored") else "pending"
        items = repo.list_review_items(
            self.ctx.project_id, state=state,
            limit=max(1, min(int(limit), 200)),
        )
        return {
            "state": state,
            "counts": repo.review_counts(self.ctx.project_id),
            "returned": len(items),
            "items": items,
        }

    def _flag_for_review(self, reason: str,
                         annotation_ids: list[int] | None = None,
                         image_ids: list[int] | None = None,
                         score: float = 0.8) -> dict[str, Any]:
        """把视觉复查结论送进复核队列（非破坏性）。"""
        reason = (reason or "").strip()
        if not reason:
            raise ToolError("reason 不能为空")
        ann_ids = [int(i) for i in (annotation_ids or [])][:200]
        img_ids = [int(i) for i in (image_ids or [])][:200]
        if not ann_ids and not img_ids:
            raise ToolError("需要 annotation_ids 或 image_ids 至少一个")

        targets: dict[int, list[int]] = {}
        invalid: list[int] = []
        for aid in ann_ids:
            ann = repo.get_annotation(aid)
            if ann is None or ann.get("project_id") != self.ctx.project_id:
                invalid.append(aid)
                continue
            targets.setdefault(int(ann["image_id"]), []).append(aid)
        for iid in img_ids:
            img = repo.get_image(iid)
            if img is None or img.get("project_id") != self.ctx.project_id:
                invalid.append(iid)
                continue
            targets.setdefault(int(iid), [])

        review_ids: list[int] = []
        created = updated = 0
        for image_id, aids in targets.items():
            info = repo.upsert_vision_review(
                image_id=image_id, reason=reason,
                score=max(0.0, min(float(score), 1.0)),
                signals={
                    "source": "agent_vision",
                    "annotation_ids": aids,
                    "reason": reason,
                    "review_score": float(score),
                },
            )
            review_ids.append(int(info["review_id"]))
            if info.get("created"):
                created += 1
            else:
                updated += 1
            repo.set_image_review_score(image_id, max(0.0, min(float(score), 1.0)))

        return {
            "flagged_images": len(targets),
            "review_ids": review_ids,
            "created": created,
            "updated_existing": updated,
            "invalid_ids": invalid[:20],
            "reason": reason,
            "note": (
                "已加入复核队列，用户可以在「复核」页看到。"
                "同一张图已有待复核项时是**更新**而不是重复新建"
                "（看 created / updated_existing，不要凭 id 大小判断）。"
                "这不会修改任何标注。"
            ),
        }

    def _delete_annotations(self, annotation_ids: list[int],
                            reason: str = "") -> dict[str, Any]:
        """生成删除确认卡片；真正的删除在 loop.confirm → apply_delete_annotations。"""
        ids = [int(i) for i in (annotation_ids or [])][:200]
        if not ids:
            raise ToolError("annotation_ids 不能为空")
        preview: list[dict[str, Any]] = []
        valid: list[int] = []
        for aid in dict.fromkeys(ids):
            ann = repo.get_annotation(int(aid))
            if ann is None or ann.get("project_id") != self.ctx.project_id:
                continue
            valid.append(int(aid))
            preview.append({
                "annotation_id": int(aid),
                "image_id": int(ann["image_id"]),
                "image": ann.get("rel_path", ""),
                "class_name": ann.get("class_name", ""),
                "score": round(float(ann.get("score", 0.0)), 3),
                "area": round(float(ann.get("area", 0.0))),
                "bbox": [round(float(ann.get(k, 0.0))) for k in
                         ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")],
            })
        if not valid:
            raise ToolError("这些标注不存在、已删除或不属于当前项目")
        return {
            "needs_confirmation": True,
            "action": "delete_annotations",
            "annotation_ids": valid,
            "annotations": preview,
            "count": len(valid),
            "reason": reason,
            "note": (
                "已生成删除确认卡片，等待用户确认。"
                "**不要**在回复里声称已经删除；用户点头后才会软删除。"
            ),
        }

    def apply_delete_annotations(self, annotation_ids: list[int]) -> dict[str, Any]:
        """用户确认后真正执行软删除（可恢复）。"""
        deleted: list[int] = []
        for aid in annotation_ids:
            ann = repo.get_annotation(int(aid))
            if ann is None or ann.get("project_id") != self.ctx.project_id:
                continue
            if repo.soft_delete_annotation(
                int(aid),
                revision_meta={"operation": "agent_delete", "actor": "agent"},
            ):
                deleted.append(int(aid))
        return {
            "ok": True,
            "deleted": len(deleted),
            "annotation_ids": deleted,
            "note": (
                "已软删除（deleted_at 置位，可恢复）。"
                "建议重新跑 analyze_annotations 或 get_task_status 汇报剩余数量。"
            ),
        }

    # ------------------------------------------------------------------ #
    # 视频轨道复核/清理
    # ------------------------------------------------------------------ #

    def _project_track(self, track_id: int) -> dict[str, Any] | None:
        from ..services import video_store

        track = video_store.get_track(int(track_id))
        if track is None:
            return None
        video = video_store.get_video(int(track["video_id"]))
        if video is None or str(video.get("project_id")) != self.ctx.project_id:
            return None
        if not track.get("class_name"):
            cls = repo.get_class(int(track.get("class_id") or 0))
            if cls is not None and str(cls.get("project_id")) == self.ctx.project_id:
                track["class_name"] = str(cls.get("name") or "")
        return track

    def _resolve_project_class(self, class_name: str) -> dict[str, Any]:
        wanted = str(class_name or "").strip().casefold()
        if not wanted:
            raise ToolError("class_name 不能为空")
        classes = repo.list_classes(self.ctx.project_id)
        for c in classes:
            names = [c.get("name"), c.get("name_en"), *(c.get("synonyms_json") or [])]
            if any(str(n or "").strip().casefold() == wanted for n in names):
                return c
        available = "、".join(f"{c['name']}({c.get('name_en') or ''})" for c in classes)
        raise ToolError(
            f"类别 {class_name!r} 不在当前项目中；可用类别：{available or '（无）'}"
        )

    @staticmethod
    def _track_summary(t: dict[str, Any]) -> dict[str, Any]:
        return {
            "track_id": int(t["id"]),
            "class_id": int(t["class_id"]),
            "class_name": t.get("class_name") or "",
            "source": t.get("source") or "auto",
            "verified": (t.get("source") == "verified"),
            "score": round(float(t.get("score") or 0), 3),
            "start_frame": int(t.get("start_frame") or 0),
            "end_frame": int(t.get("end_frame") or 0),
            "frame_count": int(t.get("frame_count") or 0),
            "prompt": t.get("prompt") or "",
            "deleted": bool(t.get("deleted_at")),
        }

    def _list_tracks(
        self,
        class_name: str = "",
        status: str = "all",
        source: str = "",
        min_score: float | None = None,
        max_score: float | None = None,
        start_frame: int | None = None,
        end_frame: int | None = None,
        include_deleted: bool = False,
        order_by: str = "score_asc",
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        from ..services import video_store

        video = self._project_video()
        class_id: int | None = None
        if str(class_name or "").strip():
            class_id = int(self._resolve_project_class(class_name)["id"])
        need_deleted = bool(include_deleted) or status == "deleted"
        rows = video_store.list_tracks(
            int(video["id"]), class_id=class_id, include_deleted=need_deleted,
        )
        if status and status not in ("all",):
            if status == "deleted":
                rows = [t for t in rows if t.get("deleted_at")]
            elif status == "verified":
                rows = [t for t in rows if not t.get("deleted_at") and t.get("source") == "verified"]
            elif status == "unverified":
                rows = [t for t in rows if not t.get("deleted_at") and t.get("source") != "verified"]
            else:
                raise ToolError("status 只能是 all/verified/unverified/deleted")
        elif not include_deleted:
            rows = [t for t in rows if not t.get("deleted_at")]
        if source:
            rows = [t for t in rows if str(t.get("source") or "auto") == source]
        if min_score is not None:
            rows = [t for t in rows if float(t.get("score") or 0) >= float(min_score)]
        if max_score is not None:
            rows = [t for t in rows if float(t.get("score") or 0) <= float(max_score)]
        if start_frame is not None:
            rows = [t for t in rows if int(t.get("start_frame") or 0) >= int(start_frame)]
        if end_frame is not None:
            rows = [t for t in rows if int(t.get("end_frame") or 0) <= int(end_frame)]

        key_funcs = {
            "score_asc": lambda t: (float(t.get("score") or 0), int(t["id"])),
            "score_desc": lambda t: (-float(t.get("score") or 0), int(t["id"])),
            "start_frame": lambda t: (int(t.get("start_frame") or 0), int(t["id"])),
            "frame_count_desc": lambda t: (-int(t.get("frame_count") or 0), int(t["id"])),
            "id": lambda t: int(t["id"]),
        }
        if order_by not in key_funcs:
            raise ToolError("order_by 只能是 score_asc/score_desc/start_frame/frame_count_desc/id")
        rows = sorted(rows, key=key_funcs[order_by])
        total = len(rows)
        off = max(0, int(offset))
        lim = max(1, min(int(limit), 200))
        page = rows[off:off + lim]
        return {
            "ok": True,
            "media_type": "video",
            "video_id": int(video["id"]),
            "total": total,
            "returned": len(page),
            "tracks": [self._track_summary(t) for t in page],
            "counts": video_store.video_track_counts(int(video["id"])),
        }

    def _notify_video_training(self) -> None:
        """视频轨道人工确认/修改后检查自动训练（模型记忆同步）。"""
        try:
            from ..services import video_tasks

            video_tasks.notify_track_change(self.ctx.project_id)
        except Exception:  # noqa: BLE001 - 不阻断轨道操作
            pass

    def _verify_tracks(self, track_ids: list[int], verified: bool = True) -> dict[str, Any]:
        from .. import db
        from ..services import video_store

        ids = [int(i) for i in dict.fromkeys(track_ids or [])][:200]
        if not ids:
            raise ToolError("track_ids 不能为空")
        updated: list[int] = []
        skipped: list[int] = []
        for tid in ids:
            if self._project_track(tid) is None:
                skipped.append(tid)
                continue
            video_store.verify_track(
                tid, bool(verified),
                revision_meta={"operation": "agent_verify", "actor": "agent"},
            )
            updated.append(tid)
        if not updated:
            raise ToolError("这些轨道不存在或不属于当前项目")
        for tid in updated:
            tr = video_store.get_track(tid)
            if tr:
                db.emit_event("video_track_updated", {
                    "video_id": int(tr["video_id"]), "track_id": int(tid),
                })
        self._notify_video_training()
        return {
            "ok": True,
            "verified": bool(verified),
            "updated": len(updated),
            "track_ids": updated,
            "skipped": skipped,
        }

    def _change_track_class(self, track_ids: list[int], class_name: str) -> dict[str, Any]:
        from .. import db
        from ..services import video_store

        ids = [int(i) for i in dict.fromkeys(track_ids or [])][:200]
        if not ids:
            raise ToolError("track_ids 不能为空")
        cls = self._resolve_project_class(class_name)
        updated: list[int] = []
        skipped: list[int] = []
        for tid in ids:
            track = self._project_track(tid)
            if track is None:
                skipped.append(tid)
                continue
            if int(track["class_id"]) != int(cls["id"]):
                source = str(track.get("source") or "auto")
                if source == "auto":
                    source = "edited"
                video_store.update_track(
                    tid, class_id=int(cls["id"]), source=source,
                    revision_meta={"operation": "agent_change_class", "actor": "agent"},
                )
            updated.append(tid)
            db.emit_event("video_track_updated", {
                "video_id": int(track["video_id"]), "track_id": int(tid),
            })
        if not updated:
            raise ToolError("这些轨道不存在或不属于当前项目")
        self._notify_video_training()
        return {
            "ok": True,
            "class_id": int(cls["id"]),
            "class_name": cls["name"],
            "updated": len(updated),
            "track_ids": updated,
            "skipped": skipped,
        }

    def _delete_tracks(self, track_ids: list[int], reason: str = "") -> dict[str, Any]:
        ids = [int(i) for i in dict.fromkeys(track_ids or [])][:200]
        if not ids:
            raise ToolError("track_ids 不能为空")
        valid: list[int] = []
        preview: list[dict[str, Any]] = []
        for tid in ids:
            track = self._project_track(tid)
            if track is None or track.get("deleted_at"):
                continue
            valid.append(tid)
            preview.append(self._track_summary(track))
        if not valid:
            raise ToolError("这些轨道不存在、已删除或不属于当前项目")
        return {
            "needs_confirmation": True,
            "action": "delete_tracks",
            "media_type": "video",
            "track_ids": valid,
            "tracks": preview,
            "count": len(valid),
            "reason": reason,
            "note": "已生成删除确认卡片，等待用户确认。**不要**在回复里声称已经删除；"
                    "用户点头后才会软删除。",
        }

    def apply_delete_tracks(self, track_ids: list[int]) -> dict[str, Any]:
        from ..services import video_store

        deleted: list[int] = []
        for tid in track_ids:
            if self._project_track(int(tid)) is None:
                continue
            if video_store.soft_delete_track(
                int(tid),
                revision_meta={"operation": "agent_delete", "actor": "agent"},
            ):
                deleted.append(int(tid))
        if deleted:
            self._notify_video_training()
        return {
            "ok": True,
            "deleted": len(deleted),
            "track_ids": deleted,
            "note": "已软删除（可恢复），可用 list_tracks(include_deleted=true) 查看。",
        }

    def _restore_tracks(self, track_ids: list[int]) -> dict[str, Any]:
        from ..services import video_store

        ids = [int(i) for i in dict.fromkeys(track_ids or [])][:200]
        if not ids:
            raise ToolError("track_ids 不能为空")
        restored: list[int] = []
        skipped: list[int] = []
        for tid in ids:
            track = self._project_track(tid)
            if track is None or not track.get("deleted_at"):
                skipped.append(tid)
                continue
            if video_store.restore_track(
                tid, revision_meta={"operation": "agent_restore", "actor": "agent"},
            ):
                restored.append(tid)
        if not restored:
            raise ToolError("这些轨道不存在或没有处于已删除状态")
        self._notify_video_training()
        return {
            "ok": True,
            "restored": len(restored),
            "track_ids": restored,
            "skipped": skipped,
        }

    # ------------------------------------------------------------------ #
    # 探测（最关键的一步）
    # ------------------------------------------------------------------ #

    def _probe_prompt(self, prompt: str, n: int = 12, confidence: float = 0.35,
                      tiling: bool = False,
                      thresholds: list[float] | None = None,
                      negatives: list[str] | None = None) -> dict[str, Any]:
        """抽样试跑并把**数字**返回给模型、**拼图**留给用户看。

        这是「DeepSeek 看不见图」这一约束下最重要的设计：
        模型拿统计量做判断，人拿拼图做判断，两者互补。

        ``thresholds`` 不增加推理次数：取其中最低值与 ``confidence`` 的较小者
        只跑一次，再按分数分档统计。分块与全图的分数分布不同，必须分别探测。

        ``negatives`` 只用于 CLIP 打分：margin = pos - max(neg)。SAM3 的文本
        接口没有负向输入，所以负词不改变检出，只改变「这条检出有多像目标
        而不是背景里常见的东西」这一证据。
        """
        is_video = self.is_video
        video: dict[str, Any] | None = None
        frame_meta: list[dict[str, Any]] = []
        if is_video:
            if tiling:
                raise ToolError(
                    "视频项目不支持分块（tiling）；请用 tiling=false 调用 probe_prompt。"
                )
            from ..services import video_media

            video = self._project_video()
            total_frames = int(video.get("analysis_frame_count") or 0)
            if total_frames <= 0:
                raise ToolError("视频没有可用的规范分析帧，无法探测")
            n = max(1, min(int(n), 8))
            indices = _sample_frame_indices(total_frames, n)
            cache_dir = storage.video_dir(int(video["id"])) / "probe_frames"
            cache_dir.mkdir(parents=True, exist_ok=True)
            aw = int(video.get("analysis_width") or video.get("width") or 0)
            ah = int(video.get("analysis_height") or video.get("height") or 0)
            refs: list[Any] = []
            for idx in indices:
                dst = cache_dir / f"frame_{idx:06d}.jpg"
                if not (dst.is_file() and dst.stat().st_size > 0):
                    ts = video_media.frame_timestamp(video, idx)
                    ok = video_media.extract_frame_jpeg(
                        video["abs_path"], ts, dst, width=aw, height=ah,
                    )
                    if not ok:
                        continue
                ts = video_media.frame_timestamp(video, idx)
                ref = _FrameRef(
                    abs_path=str(dst.resolve()),
                    rel_path=f"frame_{idx:06d}.jpg",
                    width=aw or int(video.get("width") or 0),
                    height=ah or int(video.get("height") or 0),
                    frame_index=idx,
                    timestamp=ts,
                )
                refs.append(ref)
                frame_meta.append({
                    "frame_index": idx,
                    "timestamp": round(ts, 3),
                    "file": ref.rel_path,
                })
            if not refs:
                raise ToolError("无法从视频抽取分析帧用于探测，请检查视频文件是否可读")
            sampled = refs
            n = len(sampled)
        else:
            source = self._project_source(required=True)
            resolved_source = Path(str(source))
            refs = _cached_refs(resolved_source)
            if not refs:
                raise ToolError(f"文件夹里没有图片：{source}")
            n = max(1, min(int(n), 32))
            sampled = storage.sample_refs_stratified(refs, n, seed=0)
        scan_thresholds = _normalize_thresholds(thresholds)
        scan_min = min([float(confidence), *scan_thresholds]) if scan_thresholds \
            else float(confidence)

        from ..utils import imageio

        per_image: list[dict[str, Any]] = []
        sheet_items: list[tuple[str, list | None]] = []
        abs_to_rel: dict[str, str] = {}
        scores_by_image: list[list[float]] = []
        box_mins: list[float] = []
        errors: list[str] = []

        try:
            connect_timeout = float(
                get_config().get("agent.tool_http_connect_timeout_seconds", 10)
            )
            read_timeout = float(
                get_config().get("agent.tool_http_read_timeout_seconds", 300)
            )
        except (TypeError, ValueError):
            connect_timeout, read_timeout = 10.0, 300.0
        timeout = httpx.Timeout(
            connect=connect_timeout, read=read_timeout,
            write=read_timeout, pool=connect_timeout,
        )
        with httpx.Client(timeout=timeout) as cli:
            for ref in sampled:
                if self.ctx.cancel_event is not None and self.ctx.cancel_event.is_set():
                    raise ToolError("用户已停止本次操作")
                self.ctx.check_deadline()
                try:
                    resp = cli.post(f"{self.ctx.worker_base}/annotate", json={
                        "image_path": str(ref.abs_path),
                        "text": prompt,
                        "label": prompt,
                        "confidence": float(scan_min),
                        "tiling": {"enabled": bool(tiling)},
                        "return_masks": True,
                        # 复用 backbone 特征：第二轮 probe（如开分块对比）不必重算编码
                        "cache_key": str(ref.abs_path),
                    })
                    resp.raise_for_status()
                    data = resp.json()
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{ref.rel_path}: {exc}")
                    continue

                dets = data.get("detections", [])
                masks = data.get("masks", [])
                abs_to_rel[str(ref.abs_path)] = ref.rel_path
                raw_scores = [float(d.get("score", 0) or 0) for d in dets]
                scores_by_image.append(raw_scores)
                # 展示/统计按请求的 confidence 截断；更低分只用于阈值扫描
                kept = [
                    (i, d) for i, d in enumerate(dets)
                    if float(d.get("score", 0) or 0) >= confidence
                ]
                scores = [float(d.get("score", 0) or 0) for _, d in kept]
                boxes = [d.get("bbox", [0, 0, 0, 0]) for _, d in kept]
                ws = [float(b[2]) - float(b[0]) for b in boxes]
                hs = [float(b[3]) - float(b[1]) for b in boxes]
                box_mins.extend(min(w, h) for w, h in zip(ws, hs) if w > 0 and h > 0)

                short_side = int(min(ref.width, ref.height)) if (
                    getattr(ref, "width", 0) and getattr(ref, "height", 0)
                ) else None
                per_image.append({
                    "name": ref.rel_path,
                    "count": len(kept),
                    "score_min": round(min(scores), 3) if scores else None,
                    "score_median": round(sorted(scores)[len(scores) // 2], 3) if scores else None,
                    "score_max": round(max(scores), 3) if scores else None,
                    "box_w_median": round(sorted(ws)[len(ws) // 2], 1) if ws else None,
                    "box_h_median": round(sorted(hs)[len(hs) // 2], 1) if hs else None,
                    "image_short_side": short_side,
                    "presence": data.get("presence"),
                })

                # 拼图用的检测（带上 mask，画出来才是真实效果）
                viz = []
                for i, d in kept:
                    mi = int(d.get("mask_index", -1))
                    viz.append({
                        "bbox": d["bbox"], "score": d.get("score", 0), "label": prompt,
                        "mask": _decode_mask(masks[mi]) if 0 <= mi < len(masks) else None,
                    })
                sheet_items.append((str(ref.abs_path), viz or None))

        if errors and not per_image:
            # 一张都没跑通：多半是 worker 没起/地址不对/整体超时。
            # 返回结构化错误，让模型告诉用户或改用其它工具，别让会话空转。
            raise ToolError(
                f"worker 不可达或全部请求失败（{self.ctx.worker_base}）："
                f"{errors[0]}（共 {len(errors)} 张失败）"
            )

        # 用常开的 embedding 给每条检出打「裁剪-提示词」相似度，并相对
        # 「背景/其他物体/空场景」算 margin。视觉服务没启动时静默跳过。
        clip_by_rel: dict[str, list[tuple[float, float]]] = {}
        viz_map = {abs_path: viz for abs_path, viz in sheet_items if viz}
        neg_texts = [str(t).strip() for t in (negatives or []) if str(t).strip()]
        neg_texts = neg_texts or ["background or other object", "empty scene"]
        try:
            vision = get_vision_client()
            if vision.available() and viz_map:
                batch: list[dict[str, Any]] = []
                order: list[tuple[str, int]] = []  # (abs_path, viz index)
                for abs_path, viz in viz_map.items():
                    for i, item in enumerate(viz):
                        batch.append({
                            "image_path": abs_path,
                            "box": item["bbox"],
                            "texts": [prompt, *neg_texts],
                        })
                        order.append((abs_path, i))
                # 分批打分：一次请求塞进 12 张图的全部检出（密集场景可能上百个
                # 裁剪）会超过视觉客户端 120s 超时，导致整批 margin 全部丢失。
                # 每批 32 个裁剪，单批失败只影响这一批。
                chunk_size = 32
                for start in range(0, len(batch), chunk_size):
                    part = batch[start:start + chunk_size]
                    part_order = order[start:start + chunk_size]
                    try:
                        res = vision.score_batch(part)
                    except Exception:  # noqa: BLE001 - 单批失败不影响其它批
                        logger.debug("probe embedding 分批打分失败（跳过该批）",
                                     exc_info=True)
                        continue
                    if not res.get("available"):
                        continue
                    for (abs_path, i), item_res in zip(part_order, res.get("results") or []):
                        scores = {s["text"]: float(s["score"])
                                  for s in (item_res.get("scores") or [])}
                        pos = scores.get(prompt)
                        if pos is None:
                            continue
                        neg = max(
                            (scores.get(t, 0.0) for t in neg_texts), default=0.0,
                        )
                        viz_map[abs_path][i]["clip_score"] = round(pos, 4)
                        viz_map[abs_path][i]["clip_margin"] = round(pos - neg, 4)
                        rel = abs_to_rel.get(abs_path)
                        if rel:
                            clip_by_rel.setdefault(rel, []).append((pos, pos - neg))
        except Exception:  # noqa: BLE001 - 视觉打分失败不影响探测
            logger.debug("probe embedding 打分失败（忽略）", exc_info=True)

        # 把分数按相对路径贴回 per_image
        for p in per_image:
            vals = clip_by_rel.get(p["name"], [])
            if vals:
                p["clip_score_median"] = round(
                    sorted(v[0] for v in vals)[len(vals) // 2], 4)
                p["clip_margin_median"] = round(
                    sorted(v[1] for v in vals)[len(vals) // 2], 4)

        total_det = sum(p["count"] for p in per_image)
        zero = sum(1 for p in per_image if p["count"] == 0)
        all_scores = [p["score_median"] for p in per_image if p["score_median"] is not None]
        all_clip = [p["clip_score_median"] for p in per_image
                    if p.get("clip_score_median") is not None]
        all_margin = [p["clip_margin_median"] for p in per_image
                      if p.get("clip_margin_median") is not None]
        all_presence = [
            float(p["presence"]) for p in per_image
            if p.get("presence") is not None
        ]
        # 目标尺寸相对图像短边的比例：判断分块是否有意义（大目标分块只会拆碎）
        short_sides: list[int] = []
        ratios: list[float] = []
        for p in per_image:
            ss = p.get("image_short_side")
            if ss:
                short_sides.append(int(ss))
            bw, bh = p.get("box_w_median"), p.get("box_h_median")
            if ss and bw and bh:
                ratios.append(min(float(bw), float(bh)) / float(ss))

        def _short_side(r: Any) -> int:
            return min(int(getattr(r, "width", 0) or 0),
                       int(getattr(r, "height", 0) or 0))

        sampled_sides = sorted(s for s in (_short_side(r) for r in sampled) if s)
        pool_sides = sorted(s for s in (_short_side(r) for r in refs) if s)

        stats = {
            "prompt": prompt,
            "confidence": confidence,
            "tiling": False if is_video else tiling,
            "media_type": "video" if is_video else "image",
            "sampled": len(per_image),
            "sample_summary": {
                "n": len(sampled),
                "strata": 1 if is_video else max(1, min(3, n, len(refs))),
                "short_side_min": sampled_sides[0] if sampled_sides else None,
                "short_side_median": (
                    sampled_sides[len(sampled_sides) // 2] if sampled_sides else None
                ),
                "short_side_max": sampled_sides[-1] if sampled_sides else None,
                "pool_short_side_median": (
                    pool_sides[len(pool_sides) // 2] if pool_sides else None
                ),
            },
            "total_detections": total_det,
            "images_with_zero_detection": zero,
            "zero_rate": round(zero / len(per_image), 3) if per_image else None,
            "mean_per_image": round(total_det / len(per_image), 2) if per_image else None,
            "median_of_medians_score": (
                round(sorted(all_scores)[len(all_scores) // 2], 3) if all_scores else None
            ),
            "clip_scored": len(all_margin),
            "clip_score_median": (
                round(sorted(all_clip)[len(all_clip) // 2], 4) if all_clip else None
            ),
            "clip_margin_median": (
                round(sorted(all_margin)[len(all_margin) // 2], 4)
                if all_margin else None
            ),
            "clip_negatives": neg_texts,
            "presence_median": (
                round(sorted(all_presence)[len(all_presence) // 2], 4)
                if all_presence else None
            ),
            "low_clip_margin_count": (
                sum(1 for m in all_margin if m < 0.03) if all_margin else 0
            ),
            "score_quantiles": _quantiles(
                [s for scores in scores_by_image for s in scores],
                [0.1, 0.25, 0.5, 0.75, 0.9],
            ),
            "box_min_side_quantiles": _quantiles(box_mins, [0.1, 0.25, 0.5]),
            "box_min_side_ratio_p50": (
                round(sorted(ratios)[len(ratios) // 2], 3) if ratios else None
            ),
            "image_short_side_median": (
                sorted(short_sides)[len(short_sides) // 2] if short_sides else None
            ),
        }
        if is_video and video is not None:
            stats["video_id"] = int(video["id"])
            stats["video_name"] = Path(str(video.get("rel_path") or "video")).name
            stats["analysis_frame_count"] = int(video.get("analysis_frame_count") or 0)
            stats["analysis_fps"] = float(video.get("analysis_fps") or 0)
            stats["sampled_frames"] = frame_meta
            stats["frames_with_zero_detection"] = zero
            stats["mean_per_frame"] = stats.get("mean_per_image")
            stats["probe_mode"] = "sampled_analysis_frames"
        if scan_thresholds:
            stats["threshold_scan"] = _threshold_scan(scores_by_image, scan_thresholds)
            stats["scan_min_confidence"] = round(float(scan_min), 3)
            stats["scan_note"] = (
                "阈值统计来自一次推理（最低阈值）的分数后过滤；"
                "NMS 之后的计数是近似值，用于比较档位，不是精确任务结果。"
            )
        # 拼图：给人看的。模型看不到图，必须让用户在确认卡片里能扫一眼。
        sheet_url = None
        if sheet_items:
            try:
                safe = "".join(c if c.isalnum() else "_" for c in prompt)[:24] or "probe"
                # 文件名必须区分 tiling 开关：compare_tiling 的 off/on 样本数相同，
                # 只用 (prompt, 图片数) 会让第二份拼图覆盖第一份，两个 URL 指向
                # 同一张图。confidence / negatives / n 也参与摘要，避免复测时
                # 浏览器缓存到旧拼图。
                digest = hashlib.sha1(
                    f"{prompt}|{confidence}|{int(bool(tiling))}|{n}|"
                    f"{'|'.join(neg_texts)}|{self.media_type}|"
                    f"{video['id'] if is_video and video else ''}".encode("utf-8"),
                ).hexdigest()[:8]
                mode = "video" if is_video else ("tile" if tiling else "full")
                name = (
                    f"probe_{self.ctx.project_id}_{safe}_{mode}_{digest}_"
                    f"{len(sheet_items)}.jpg"
                )
                out = storage.sheet_path(name)
                title_mode = "视频抽样分析帧" if is_video else (
                    "分块" if tiling else "全图"
                )
                imageio.make_contact_sheet(
                    sheet_items, out, tile=320, cols=4,
                    title=f"探测：{prompt}（{title_mode}，"
                          f"{len(sheet_items)} 张抽样，阈值 {confidence}）",
                )
                sheet_url = f"/api/sheets/{name}"
            except Exception as exc:  # noqa: BLE001
                logger.warning("生成拼图失败：%s", exc)
                errors.append(f"拼图生成失败: {exc}")

        stats["contact_sheet_url"] = sheet_url
        stats["note"] = (
            "这是视频项目的抽样分析帧检测预览，拼图仅供**人**查看；"
            "真正跨帧跟踪由后续视频任务执行。若 zero_rate 高且 mean_per_frame 很低，"
            "通常说明提示词不对；视频任务不支持分块。"
            if is_video else
            "拼图仅供**人**查看（当前文本模型无视觉能力）。"
            "若 zero_rate 高且 mean_per_image 很低，通常说明提示词不对或目标太小"
            "（后者可试 tiling=true）。"
        )
        stats["note"] += self._auto_mode_hint(
            "探测已完成：不要询问用户是否建立全量/开始标注任务；请直接调用 create_task"
            "（用户未指定范围时不传 limit/offset/tail，即全量），系统会自动批准并执行；"
            "需要导出时调用 export_dataset 生成确认卡片。"
        )
        if errors:
            stats["errors"] = errors[:5]
        # per_image 放最后：本地 provider 会把过长的工具结果截断（默认 3000
        # 字符），threshold_scan / contact_sheet_url / note 必须排在它前面，
        # 否则小模型只能看到前几张图的明细，看不到阈值对照和拼图地址。
        stats["per_image"] = per_image
        self.ctx.probe_cache[(prompt, False if is_video else bool(tiling))] = dict(stats)
        return stats

    def _compare_tiling(self, prompt: str, n: int = 12, confidence: float = 0.35,
                        thresholds: list[float] | None = None) -> dict[str, Any]:
        """同一批图分别跑 tiling=false/true，返回可审计的对照结果。"""
        off = self._probe_prompt(
            prompt, n=n, confidence=confidence, tiling=False, thresholds=thresholds,
        )
        on = self._probe_prompt(
            prompt, n=n, confidence=confidence, tiling=True, thresholds=thresholds,
        )
        policy = _plan_policy()
        advice = _tiling_advice(off, on, policy)
        return {
            "prompt": prompt,
            "off": _slim_probe(off),
            "on": _slim_probe(on),
            "advice": advice,
            "note": (
                "两份统计来自同一批抽样图；advice 只使用统计量，不含类别经验值。"
                "advice.enabled=false 时不要开分块，除非用户明确要求。"
            ) + self._auto_mode_hint("对照完成后直接调用 create_task，不要询问用户确认。"),
        }

    def _probe_variants(
        self, prompt: str, variants: list[str], n: int = 12,
        confidence: float = 0.35, tiling: bool = False,
        thresholds: list[float] | None = None,
        negatives: list[str] | None = None,
    ) -> dict[str, Any]:
        """同一批分层样本依次试跑 2~4 个提示词变体，确定性地选一个。"""
        names: list[str] = []
        for v in [prompt, *(variants or [])]:
            v = str(v).strip()
            if v and v not in names:
                names.append(v)
        if len(names) < 2:
            raise ToolError("至少给两个不同的变体（主提示词 + 1 个同义说法）")
        names = names[:4]

        rows: dict[str, dict[str, Any]] = {}
        for text in names:
            stats = self._probe_prompt(
                text, n=n, confidence=confidence, tiling=tiling,
                thresholds=thresholds, negatives=negatives,
            )
            rows[text] = {
                "zero_rate": stats.get("zero_rate"),
                "mean_per_image": stats.get("mean_per_image"),
                "clip_margin_median": stats.get("clip_margin_median"),
                "clip_score_median": stats.get("clip_score_median"),
                "presence_median": stats.get("presence_median"),
                "sampled": stats.get("sampled"),
                # 每个变体都有自己的拼图；至少让推荐的变体能直接展示给人看。
                "contact_sheet_url": stats.get("contact_sheet_url"),
            }

        chosen, reason = _choose_variant(rows)
        if self.is_auto_mode:
            reason = reason.replace(
                "建议让用户确认说法，或换一个类别/说法重新探测",
                "自动模式下请直接采用该说法继续，或换一个说法重新探测",
            )
        return {
            "prompt": prompt,
            "variants": rows,
            "recommended": chosen,
            "reason": reason,
            "negatives": [
                str(t).strip() for t in (negatives or []) if str(t).strip()
            ],
            "note": (
                "推荐规则：先剔除零检出率 >50% 或零检出的变体；剩余按 CLIP margin "
                "高者优先、零检出率低者次之。推荐变体用作主提示词，其余可作为 "
                "create_task 的 synonyms；每个变体都已写入 probe 缓存。"
            ) + self._auto_mode_hint("选定推荐说法后直接调用 create_task，不要询问用户确认。"),
        }

    def _recommend_for(self, prompt: str) -> dict[str, Any]:
        """基于 probe_cache 的确定性建议（create_task 与 recommend_params 共用）。"""
        off = self.ctx.probe_cache.get((prompt, False))
        on = self.ctx.probe_cache.get((prompt, True))
        if off is None and on is None:
            raise ToolError(
                "还没有这个提示词的 probe 统计。先调用 "
                f"probe_prompt(prompt={prompt!r}, thresholds=[0.35, 0.45, 0.5])"
            )
        policy = _plan_policy()
        if self.is_video:
            advice = {
                "enabled": False,
                "reason": "视频项目使用抽样分析帧探测，任务不支持分块",
                "metrics": {},
            }
        elif off is not None and on is not None:
            advice = _tiling_advice(off, on, policy)
        else:
            advice = {
                "enabled": False,
                "reason": "只有单侧 probe；保守默认关闭 tiling，请先 compare_tiling",
                "metrics": {},
            }
        chosen = on if advice["enabled"] and on is not None else off
        if chosen is None:
            chosen = on
        confidence = _recommend_confidence(chosen or {}, policy)
        calibration = _review_calibration(
            chosen or {}, policy, threshold=float(confidence["confidence"]),
        )
        scan = (chosen or {}).get("threshold_scan") or []
        alternatives = [
            {
                "confidence": row.get("threshold"),
                "zero_rate": row.get("zero_rate"),
                "mean_per_image": row.get("mean_per_image"),
            }
            for row in scan[:4]
        ]
        return {
            "prompt": prompt,
            "confidence": confidence["confidence"],
            "tiling": bool(advice["enabled"]),
            "reason": f"{confidence['reason']}；tiling：{advice['reason']}",
            "review_calibration": calibration,
            "alternatives": alternatives,
            "advice": advice,
            "probe": chosen or {},
            "has_off": off is not None,
            "has_on": on is not None,
        }

    def _recommend_params(self, prompt: str) -> dict[str, Any]:
        """读取该 prompt 最近的 probe 统计，给出参数建议与复核校准值。"""
        rec = self._recommend_for(prompt)
        return {
            "prompt": prompt,
            "confidence": rec["confidence"],
            "tiling": rec["tiling"],
            "reason": rec["reason"],
            "review_calibration": rec["review_calibration"],
            "alternatives": rec["alternatives"],
            "note": (
                "把这些值写进 create_task；缺省时 create_task 会自动采用这些值，"
                "复核校准值也会自动带入，不要手抄。"
                + (
                    "自动模式不得调用 ask_human 或在文字里询问用户；"
                    "请直接采用推荐值/合理默认值调用 create_task。"
                    if self.is_auto_mode
                    else "若候选档位差距大，请用 ask_human 让人选。"
                )
            ),
        }

    # ------------------------------------------------------------------ #
    # 视觉（依赖本地视觉栈）
    # ------------------------------------------------------------------ #

    def _vision_unavailable(self, health: dict[str, Any]) -> dict[str, Any]:
        fallback = (
            "自动模式请直接采用合理默认值继续，不要询问用户"
            if self.is_auto_mode
            else "或直接问用户类别名（ask_human）"
        )
        return {
            "available": False,
            "reason": health.get("reason") or health.get("error") or "视觉服务不可用",
            "suggestions": [
                "启动视觉服务：./scripts/start_vision.sh",
                fallback,
                "或跳过视觉检查，继续用 probe 的统计数字",
            ],
        }

    def _resolve_image_ref(self, image_id: int | None,
                           image_path: str | None) -> tuple[str, int | None]:
        """把 image_id 或路径解析成绝对路径；优先 image_id。"""
        if image_id:
            img = repo.get_image(int(image_id))
            if img is None:
                raise ToolError(f"图片不存在：id={image_id}")
            if self.ctx.project_id and img.get("project_id") != self.ctx.project_id:
                raise ToolError("这张图不属于当前项目")
            return str(img["abs_path"]), int(image_id)
        if image_path:
            try:
                p = storage.resolve_under_roots(image_path)
            except storage.PathNotAllowed as exc:
                raise ToolError(f"路径不在允许范围内：{exc}") from exc
            self._ensure_project_path(p, "图片")
            if not p.is_file():
                raise ToolError(f"图片不存在：{p}")
            return str(p), None
        raise ToolError("需要 image_id 或 image_path 之一")

    def _name_crop(self, box: list[float], image_id: int | None = None,
                   image_path: str | None = None,
                   candidates: list[str] | None = None) -> dict[str, Any]:
        """看裁剪框，让本地 VLM 给出类别名；候选先按 embedding 排序。"""
        path, _ = self._resolve_image_ref(image_id, image_path)
        vision = get_vision_client()
        health = vision.health()
        if not health.get("available"):
            return self._vision_unavailable(health)

        classes = repo.list_classes(self.ctx.project_id) if self.ctx.project_id else []
        cands = [c.strip() for c in (candidates or []) if c and c.strip()]
        if not cands:
            for c in classes:
                for v in (c.get("name_en"), c.get("name")):
                    if v and v not in cands:
                        cands.append(v)

        res = vision.name_crop(
            image_path=path, box=box, candidates=cands,
        )
        if not res.get("available"):
            return {"available": False, "error": res.get("error")}

        name_en = str(res.get("name_en") or "")
        name_zh = str(res.get("name_zh") or "")
        class_id = None
        matched = ""
        for c in classes:
            values = {str(c.get("name") or "").strip().lower(),
                      str(c.get("name_en") or "").strip().lower()}
            values.discard("")
            if (name_en and name_en.strip().lower() in values) or \
                    (name_zh and name_zh.strip().lower() in values):
                class_id = int(c["id"])
                matched = str(c.get("name") or "")
                break
        return {
            "available": True,
            "name_en": name_en,
            "name_zh": name_zh,
            "confidence": float(res.get("confidence") or 0.0),
            "reason": str(res.get("reason") or ""),
            "class_id": class_id,
            "matched_class": matched,
            "candidates": res.get("candidates") or [],
            "image": path,
            "box": [float(v) for v in box[:4]],
        }

    def _inspect_image(self, image_id: int | None = None,
                       image_path: str | None = None,
                       box: list[float] | None = None,
                       question: str = "") -> dict[str, Any]:
        """让本地 VLM 看整图或裁剪，回答关于画面内容的问题。"""
        path, _ = self._resolve_image_ref(image_id, image_path)
        vision = get_vision_client()
        health = vision.health()
        if not health.get("available"):
            return self._vision_unavailable(health)
        res = vision.describe(image_path=path, box=box, question=question)
        if not res.get("available"):
            return {"available": False, "error": res.get("error")}
        return {
            "available": True,
            "text": str(res.get("text") or ""),
            "model": res.get("model"),
            "image": path,
            "box": [float(v) for v in box[:4]] if box else None,
            "question": question,
        }

    def _score_crop(self, texts: list[str],
                    image_id: int | None = None,
                    image_path: str | None = None,
                    box: list[float] | None = None) -> dict[str, Any]:
        """embedding 快速打分：裁剪区域与若干文本概念的余弦相似度。"""
        texts = [t.strip() for t in (texts or []) if t and t.strip()]
        if not texts:
            raise ToolError("texts 不能为空")
        path, _ = self._resolve_image_ref(image_id, image_path)
        vision = get_vision_client()
        health = vision.health()
        if not health.get("available"):
            return self._vision_unavailable(health)
        res = vision.score(image_path=path, box=box, texts=texts)
        if not res.get("available"):
            return {"available": False, "error": res.get("error")}
        return {
            "available": True,
            "scores": res.get("scores") or [],
            "top": res.get("top"),
            "image": path,
            "box": [float(v) for v in box[:4]] if box else None,
        }

    def _find_annotation(self, image_id: int, box: list[float] | None,
                         mask_index: int = -1) -> dict[str, Any] | None:
        """在图片里找与给定框/下标匹配的标注（供 verify 自动取 mask）。"""
        anns = repo.list_annotations(int(image_id))
        if not anns:
            return None
        if int(mask_index) >= 0:
            for ann in anns:
                if int(ann.get("mask_index", -1)) == int(mask_index):
                    return ann
        if not box or len(box) < 4:
            return None
        target = [float(v) for v in box[:4]]
        best, best_err = None, 4.0
        for ann in anns:
            cur = [float(ann.get(k, 0.0)) for k in
                   ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
            err = max(abs(a - b) for a, b in zip(cur, target))
            if err <= best_err:
                best, best_err = ann, err
        return best

    def _verify_annotation(self, box: list[float] | None = None,
                           class_name: str = "",
                           image_id: int | None = None,
                           image_path: str | None = None,
                           class_name_en: str = "",
                           mask_index: int = -1,
                           annotation_id: int = 0,
                           view: str = "crop") -> dict[str, Any]:
        """VLM + embedding 判断一条标注是否真的是某类别。

        优先用 ``annotation_id``：从库里取框、类别、mask，避免 Agent 自己拼坐标
        （实测它会拿探测摘要里的坐标去验，结果框错位、结论完全不可信）。
        ``view="full"`` 时把整图和 mask 一起给 VLM，用来查「mask 漏了水面」。
        """
        view = "full" if str(view).lower() == "full" else "crop"
        ann: dict[str, Any] | None = None
        if annotation_id:
            ann = repo.get_annotation(int(annotation_id))
            if ann is None:
                raise ToolError(f"标注不存在或已删除：id={annotation_id}")
            if self.ctx.project_id and ann.get("project_id") != self.ctx.project_id:
                raise ToolError("这条标注不属于当前项目")
            image_id = int(ann["image_id"])
            box = [float(ann.get(k, 0.0)) for k in
                   ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
            class_name = class_name or str(ann.get("class_name") or "")
            class_name_en = class_name_en or str(ann.get("class_en") or "")
            mask_index = int(ann.get("mask_index", -1))

        path, resolved_id = self._resolve_image_ref(image_id, image_path)
        if resolved_id is not None and ann is None:
            # 只给了框时也尽量匹配到库里的一条标注，自动带上 mask
            matched = self._find_annotation(int(resolved_id), box, int(mask_index))
            if matched is not None:
                ann = matched
                mask_index = int(matched.get("mask_index", -1))
                class_name = class_name or str(matched.get("class_name") or "")
                class_name_en = class_name_en or str(matched.get("class_en") or "")
        if not class_name and not class_name_en:
            raise ToolError("需要 annotation_id，或至少给 class_name / class_name_en")

        vision = get_vision_client()
        health = vision.health()
        if not health.get("available"):
            return self._vision_unavailable(health)

        mask_rle = None
        if resolved_id is not None and int(mask_index) >= 0:
            img = repo.get_image(int(resolved_id))
            if img is not None:
                masks = repo.read_masks(img["project_id"], int(resolved_id))
                if 0 <= int(mask_index) < len(masks):
                    mask_rle = masks[int(mask_index)]

        if box is None:
            box = [0.0, 0.0, 0.0, 0.0]  # full 视图不需要框，留给 client 判断
        res = vision.verify(
            image_path=path, box=box, class_name=class_name,
            class_name_en=class_name_en or class_name,
            mask_rle=mask_rle, full_image=(view == "full"),
        )
        if not res.get("available"):
            return {"available": False, "error": res.get("error")}
        return {
            "available": True,
            "verdict": res.get("verdict") or "uncertain",
            "confidence": float(res.get("confidence") or 0.0),
            "reason": str(res.get("reason") or ""),
            "clip_scores": res.get("clip_scores") or [],
            "coverage_issues": res.get("coverage_issues") or [],
            "used_mask": bool(mask_rle),
            "annotation_id": int(ann["id"]) if ann else None,
            "mask_index": int(mask_index),
            "view": view,
            "image": path,
            "image_id": resolved_id,
            "box": [float(v) for v in box[:4]],
            "class_name": class_name or class_name_en,
            "class_name_en": class_name_en or class_name,
        }

    def _vlm_review_task(self, task_id: str = "", force: bool = False,
                         max_detections: int | None = None,
                         max_zero_images: int | None = None) -> dict[str, Any]:
        """对已完成任务做有预算的 VLM 抽查；只写复核证据。"""
        from ..services import vlm_review

        tid = str(task_id or "").strip()
        if tid:
            task = repo.get_task(tid)
            if task is None or str(task.get("project_id")) != self.ctx.project_id:
                raise ToolError(f"任务 {tid!r} 不在当前项目里")
        else:
            tasks = repo.list_tasks(self.ctx.project_id, limit=50)
            tid = next((
                str(t["id"]) for t in tasks
                if t.get("state") in ("done", "partial")
                and not t.get("comparison_id")
            ), "")
            if not tid:
                raise ToolError("当前项目没有已完成的任务，无法做 VLM 抽查")
        self.ctx.check_deadline()
        res = vlm_review.review_task_vlm(
            tid, force=bool(force),
            max_detections=max_detections,
            max_zero_images=max_zero_images,
            deadline=self.ctx.deadline,
        )
        if res.get("error"):
            raise ToolError(str(res["error"]))
        if res.get("stopped") == "deadline":
            res["note"] = (
                "VLM 抽查到达工具整体时限，已返回完成的部分；"
                "可以缩小抽查数量后再次调用。"
            )
        return res

    def _list_annotations(self, class_name: str = "",
                          image_id: int = 0,
                          min_score: float | None = None,
                          max_score: float | None = None,
                          order_by: str = "score_asc",
                          limit: int = 20,
                          offset: int = 0) -> dict[str, Any]:
        """按分数/面积检索标注，供 Agent 主动找低分/大目标复核。"""
        result = repo.search_annotations(
            self.ctx.project_id,
            class_name=class_name,
            image_id=int(image_id) or None,
            min_score=min_score,
            max_score=max_score,
            order_by=order_by,
            limit=limit,
            offset=offset,
        )
        items = result.get("items") or []
        return {
            "total": result.get("total", 0),
            "returned": len(items),
            "offset": int(offset),
            "order_by": order_by,
            "items": items,
            "note": (
                "total 是符合筛选条件的全部条数，不是返回条数。"
                "复查误标用 score_asc（最低分在前的；低分常是贴边/小水面），"
                "复查大目标漏分割用 area_desc。"
                "这里返回的是标注，不是项目图片清单：不要翻页枚举图片/拼 image_ids；"
                "按范围重标图片请直接在 create_task 传 offset/limit/tail。"
            ),
        }

    def _list_zero_detection_images(self, class_name: str = "",
                                    limit: int = 50,
                                    offset: int = 0) -> dict[str, Any]:
        """零检出图：项目里没有该类标注的图片。"""
        result = repo.images_without_annotations(
            self.ctx.project_id, class_name=class_name,
            limit=limit, offset=offset,
        )
        images = result.get("images") or []
        return {
            "total": result.get("total", 0),
            "returned": len(images),
            "offset": int(offset),
            "class_name": class_name,
            "images": images,
            "note": (
                "这些图没有检出，可能是确实没有目标，也可能是漏标。"
                "先用 inspect_image 看画面，再决定是否 create_task(image_ids=[...]) 补跑。"
            ),
        }

    # ------------------------------------------------------------------ #
    # 动作类
    # ------------------------------------------------------------------ #

    def _create_task(self, prompt: str = "", class_name: str = "",
                     confidence: float | None = None,
                     limit: int | None = None, tiling: bool | None = None,
                     offset: int = 0, tail: bool = False,
                     name_en: str = "", synonyms: list[str] | None = None,
                     negatives: list[str] | None = None,
                     precision: str = "standard",
                     image_ids: list[int] | None = None,
                     classes: list[dict[str, Any]] | None = None,
                     nms_iou: float | None = None,
                     nms_containment: float | None = None,
                     nms_seam_containment: float | None = None,
                     prompt_frame: int = 0,
                     min_track_frames: int = 3,
                     propagation_direction: str = "auto",
                     replace_auto: bool = True,
                     ) -> dict[str, Any]:
        """**不直接建任务**，而是生成一张「计划确认卡片」等用户点头。

        为什么：建任务是全流程里唯一有真实副作用的昂贵动作（可能跑几万张图）。
        提示词理解偏一点，代价就是几小时的 GPU 时间和一堆要返工的标注。
        所以这里只把将要执行的内容整理成可审阅、可编辑的形式，
        由前端渲染成卡片（含探测拼图），用户确认后才真正执行——
        真正的执行在 loop 的确认环节（见 agent/loop.py 的 confirm 处理）。

        **协议强制**：每个类别都必须有同一 prompt（且 tiling 档位一致）的 probe
        记录；开启分块还必须先 compare_tiling 且建议 enabled=true。缺省参数自动
        采用 probe 推荐值，显式偏离会在计划卡片上给出警告。

        单类别走 ``prompt`` + ``class_name``；多类别走 ``classes``，每项包含
        name/prompt/synonyms/negatives，并可用 confidence/nms_* 覆盖任务级默认值。
        未显式给 confidence 时，每个类别采用自己的 probe 建议值；
        ``method.confidence`` 仍写各类最小值，仅用于兼容旧消费方。
        每个类别的 probe 校准单独写入 ``classes[].review``。

        ``image_ids`` 用于「只补跑漏标的那几张」，避免为了 1 张图重跑全量。
        视频项目按抽样分析帧 probe 协议生成 VideoTaskSpec，走视频参数分支。
        """
        if self.is_video:
            return self._create_video_task(
                prompt=prompt, class_name=class_name, confidence=confidence,
                name_en=name_en, synonyms=synonyms, negatives=negatives,
                classes=classes, prompt_frame=prompt_frame,
                min_track_frames=min_track_frames,
                propagation_direction=propagation_direction,
                replace_auto=replace_auto,
            )
        from ..schemas import MethodSpec, TaskSpec

        source = self._project_source(required=True)

        def _terms(values: Any) -> list[str]:
            if isinstance(values, str):
                values = [values]
            return [str(s).strip() for s in (values or []) if str(s).strip()]

        def _opt_float(value: Any, field: str, idx: int) -> float | None:
            if value is None or value == "":
                return None
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise ToolError(f"classes[{idx}].{field} 必须是数字") from exc

        plans: list[dict[str, Any]] = []
        if classes:
            for idx, raw in enumerate(classes):
                if not isinstance(raw, dict):
                    raise ToolError(f"classes[{idx}] 必须是对象")
                name = str(raw.get("name") or "").strip()
                cls_prompt = str(raw.get("prompt") or raw.get("name_en") or "").strip()
                if not name or not cls_prompt:
                    raise ToolError(f"classes[{idx}] 需要非空的 name 和 prompt")
                plans.append({
                    "name": name,
                    "prompt": cls_prompt,
                    "synonyms": _terms(
                        raw.get("synonyms") or raw.get("synonyms_en"),
                    ),
                    "negatives": _terms(
                        raw.get("negatives") or raw.get("negative_en"),
                    ),
                    "confidence": _opt_float(raw.get("confidence"), "confidence", idx),
                    "nms_iou": _opt_float(raw.get("nms_iou"), "nms_iou", idx),
                    "nms_containment": _opt_float(
                        raw.get("nms_containment"), "nms_containment", idx,
                    ),
                    "nms_seam_containment": _opt_float(
                        raw.get("nms_seam_containment"), "nms_seam_containment", idx,
                    ),
                })
        else:
            if not str(prompt).strip() or not str(class_name).strip():
                raise ToolError("单类别需要 prompt 和 class_name；多类别改用 classes 数组")
            plans.append({
                "name": str(class_name).strip(),
                "prompt": str(prompt).strip(),
                "synonyms": _terms(synonyms),
                "negatives": _terms(negatives),
                "confidence": None,
                "nms_iou": None,
                "nms_containment": None,
                "nms_seam_containment": None
            })

        seen_names: set[str] = set()
        for plan in plans:
            key = plan["name"].casefold()
            if key in seen_names:
                raise ToolError(f"类别名重复：{plan['name']!r}")
            seen_names.add(key)

        # 同一 prompt 只 probe/推荐一次；不同类别共用一个提示词是允许的。
        recs_by_prompt: dict[str, dict[str, Any]] = {}
        for plan in plans:
            if plan["prompt"] not in recs_by_prompt:
                # 没有任何 probe 时会抛 ToolError，错误信息带具体 prompt
                recs_by_prompt[plan["prompt"]] = self._recommend_for(plan["prompt"])
        recs = [recs_by_prompt[plan["prompt"]] for plan in plans]

        warnings: list[str] = []
        suggested_tiling = [bool(rec["tiling"]) for rec in recs]
        if tiling is None:
            tiling = all(suggested_tiling)
            if any(suggested_tiling) and not tiling:
                warnings.append(
                    "部分类别建议开启分块，但任务只有一个分块开关，已关闭；"
                    "如需分块可拆任务，或为每个类别补 compare_tiling 后手动开启"
                )
        tiling = bool(tiling)

        if tiling:
            for plan, rec in zip(plans, recs):
                if not (rec["has_off"] and rec["has_on"]):
                    raise ToolError(
                        f"类别 {plan['name']!r} 开启分块前必须先调用 compare_tiling"
                        f"（prompt={plan['prompt']!r}，同一批图开/关各跑一次）。"
                    )
                advice = rec["advice"]
                if not advice.get("enabled"):
                    risk_hint = (
                        "自动模式下不要为此询问用户，请关闭分块并按推荐方案直接调用 create_task。"
                        if self.is_auto_mode
                        else "如需强制开启，请先让用户确认风险，并用 tiling=false 复测。"
                    )
                    raise ToolError(
                        f"类别 {plan['name']!r} 的 compare_tiling 不建议开启分块："
                        f"{advice.get('reason')}。{risk_hint}"
                    )
        else:
            for plan, rec in zip(plans, recs):
                if not rec["has_off"]:
                    raise ToolError(
                        f"类别 {plan['name']!r} 没有 tiling=false 的 probe；"
                        f"先调用 probe_prompt(prompt={plan['prompt']!r}, "
                        "tiling=false, thresholds=[0.35, 0.45, 0.5])"
                    )

        probes: list[dict[str, Any]] = []
        for plan in plans:
            probe = self.ctx.probe_cache.get((plan["prompt"], tiling))
            if probe is None:
                raise ToolError(
                    f"没有 prompt={plan['prompt']!r}、tiling={tiling} 的 probe 记录。"
                    f"先调用 probe_prompt(prompt={plan['prompt']!r}, "
                    f"tiling={str(tiling).lower()}, thresholds=[0.35, 0.45, 0.5])"
                )
            probes.append(probe)

        # 逐类置信度：显式 per-class > 显式任务级 > 该类 probe 建议。
        # method.confidence 仍写各类最小值，兼容只会读任务级字段的旧消费方
        # （旧 worker / 旧复核 / benchmark）；新 worker 逐类读取。
        for plan, rec in zip(plans, recs):
            if plan["confidence"] is None:
                plan["confidence"] = (
                    float(confidence) if confidence is not None else float(rec["confidence"])
                )
            delta = float(plan["confidence"]) - float(rec["confidence"])
            if abs(delta) >= 0.05:
                warnings.append(
                    f"类别 {plan['name']!r} 置信度 {float(plan['confidence']):.2f}"
                    f"与 probe 建议 {float(rec['confidence']):.2f} 相差 {delta:+.2f}"
                )

        effective_confidences = [float(plan["confidence"]) for plan in plans]
        method_confidence = min(effective_confidences)

        subset = [int(i) for i in (image_ids or [])][:500]
        try:
            offset = int(offset or 0)
        except (TypeError, ValueError) as exc:
            raise ToolError("offset 必须是整数") from exc
        if offset < 0:
            raise ToolError("offset 不能小于 0")
        if limit is not None:
            try:
                limit = int(limit)
            except (TypeError, ValueError) as exc:
                raise ToolError("limit 必须是整数") from exc
            if limit <= 0:
                raise ToolError("limit 必须大于 0")
        images: dict[str, Any] = {"source": source}
        if subset:
            images["image_ids"] = subset
        else:
            if limit:
                images["limit"] = limit
            if offset:
                images["offset"] = offset
            if tail:
                images["tail"] = True

        verification: dict[str, Any] = {"enabled": True, "level": "basic"}
        policy = _plan_policy()
        calibrations = [
            _review_calibration(probe, policy, threshold=float(plan["confidence"]))
            for plan, probe in zip(plans, probes)
        ]
        calibration = _merge_review_calibrations(calibrations)
        if any(v is not None for v in calibration.values()):
            verification["review"] = calibration

        nms_defaults = MethodSpec()
        task_nms = {
            "nms_iou": float(nms_iou) if nms_iou is not None else nms_defaults.nms_iou,
            "nms_containment": (
                float(nms_containment)
                if nms_containment is not None
                else nms_defaults.nms_containment
            ),
            "nms_seam_containment": (
                float(nms_seam_containment)
                if nms_seam_containment is not None
                else nms_defaults.nms_seam_containment
            ),
        }

        spec_classes = []
        for plan, cal in zip(plans, calibrations):
            cls_spec: dict[str, Any] = {
                # 单类别保留原有 name_en 覆盖语义；多类别时 name_en 必须是
                # worker 真正使用的提示词（_run_job 取 prompt_terms()[0]）。
                "name": plan["name"],
                "name_en": (
                    (name_en or plan["prompt"]) if len(plans) == 1
                    else plan["prompt"]
                ),
                "synonyms_en": plan["synonyms"],
                "negative_en": plan["negatives"],
            }
            # 只写与任务级不同的值：相同的继承 method，spec 更短，
            # 也避免计划卡片里每一行都显示“覆盖”。
            if abs(float(plan["confidence"]) - method_confidence) > 1e-9:
                cls_spec["confidence"] = float(plan["confidence"])
            for key in ("nms_iou", "nms_containment", "nms_seam_containment"):
                value = plan.get(key)
                if value is not None and abs(float(value) - task_nms[key]) > 1e-9:
                    cls_spec[key] = float(value)
            if cal.get("probe_n"):
                cls_spec["review"] = cal
            spec_classes.append(cls_spec)

        spec = {
            "intent": "annotate",
            "project_id": self.ctx.project_id,
            "images": images,
            "classes": spec_classes,
            "method": {
                "type": "text_prompt",
                "prompt": plans[0]["prompt"],
                "confidence": method_confidence,
                **task_nms,
                "tiling": {"enabled": tiling},
                "precision": precision if precision in
                ("fast", "standard", "precise") else "standard",
            },
            "granularity": "mask+polygon",
            "verification": verification,
        }
        try:
            validated = TaskSpec.model_validate(spec)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"任务参数不合法：{exc}") from exc

        # 预演：会处理多少张图（这个数字用户最需要知道，是他判断代价的依据）
        try:
            total_images: int | None = int(repo.count_images(self.ctx.project_id))
        except Exception:  # noqa: BLE001 - 工具测试/无库上下文时不阻塞计划生成
            total_images = None
        preview: dict[str, Any] = {
            "summary": validated.summary(),
            "selection": {
                "offset": offset,
                "limit": limit,
                "tail": bool(tail),
                "total_images": total_images,
                "image_ids": len(subset) if subset else None,
            },
        }
        try:
            ids = task_service.resolve_image_ids(self.ctx.project_id, validated)
            preview["image_count"] = len(ids)
            preview["estimated_minutes"] = _estimate_minutes(
                len(ids), classes=len(plans), tiling=tiling,
            )
        except Exception as exc:  # noqa: BLE001
            preview["image_count_error"] = str(exc)

        def _card_probe(stats: dict[str, Any]) -> dict[str, Any]:
            return {
                "prompt": stats.get("prompt") or "",
                "sampled": stats.get("sampled"),
                "total_detections": stats.get("total_detections"),
                "images_with_zero_detection": stats.get(
                    "images_with_zero_detection",
                ),
                "zero_rate": stats.get("zero_rate"),
                "mean_per_image": stats.get("mean_per_image"),
                "contact_sheet_url": stats.get("contact_sheet_url"),
            }

        probe_map = {
            plan["prompt"]: _card_probe(probe)
            for plan, probe in zip(plans, probes)
        }
        sheet_map = {
            prompt: str(stats["contact_sheet_url"])
            for prompt, stats in probe_map.items()
            if stats.get("contact_sheet_url")
        }
        recommendation_map = {
            plan["prompt"]: {
                "confidence": float(rec["confidence"]),
                "tiling": bool(rec["tiling"]),
                "reason": rec["reason"],
            }
            for plan, rec in zip(plans, recs)
        }

        first_probe = probes[0]
        first_rec = recs[0]
        return {
            "needs_confirmation": True,
            "action": "create_task",
            "spec": spec,
            "preview": preview,
            "recommendation": {
                "confidence": float(first_rec["confidence"]),
                "tiling": bool(first_rec["tiling"]),
                "reason": first_rec["reason"],
            },
            "recommendations": recommendation_map,
            "probe": {
                "sampled": first_probe.get("sampled"),
                "zero_rate": first_probe.get("zero_rate"),
                "mean_per_image": first_probe.get("mean_per_image"),
                "confidence": first_probe.get("confidence"),
                "tiling": tiling,
            },
            "probes": probe_map,
            "probe_sheets": sheet_map,
            "warnings": warnings,
            "note": "已生成计划，等待用户确认。请把要处理多少张图、哪些类别、"
                    "每类最终使用的阈值清楚地告诉用户（各类可能不同），"
                    "并提醒他查看探测拼图。",
        }

    def _create_video_task(
        self,
        *,
        prompt: str = "",
        class_name: str = "",
        confidence: float | None = None,
        name_en: str = "",
        synonyms: list[str] | None = None,
        negatives: list[str] | None = None,
        classes: list[dict[str, Any]] | None = None,
        prompt_frame: int = 0,
        min_track_frames: int = 3,
        propagation_direction: str = "auto",
        replace_auto: bool = True,
    ) -> dict[str, Any]:
        """视频项目计划卡片：复用图片的 probe 协议和类别解析。"""
        from ..schemas import ClassSpec
        from ..video_schemas import VideoMethodSpec, VideoTaskSpec

        video = self._project_video()
        n_frames = int(video.get("analysis_frame_count") or 0)
        if n_frames <= 0:
            raise ToolError("视频没有可用的规范分析帧，无法创建任务")
        try:
            prompt_frame = int(prompt_frame or 0)
        except (TypeError, ValueError) as exc:
            raise ToolError("prompt_frame 必须是整数") from exc
        if prompt_frame < 0 or prompt_frame >= n_frames:
            raise ToolError(
                f"prompt_frame 超出范围：应在 0..{n_frames - 1}（当前 {prompt_frame}）"
            )
        try:
            min_track_frames = int(min_track_frames or 3)
        except (TypeError, ValueError) as exc:
            raise ToolError("min_track_frames 必须是整数") from exc
        if min_track_frames < 1:
            raise ToolError("min_track_frames 必须 >= 1")
        if propagation_direction not in ("auto", "both", "forward", "backward"):
            raise ToolError("propagation_direction 只能是 auto/both/forward/backward")

        def _terms(values: Any) -> list[str]:
            if isinstance(values, str):
                values = [values]
            return [str(s).strip() for s in (values or []) if str(s).strip()]

        def _opt_float(value: Any, field: str, idx: int) -> float | None:
            if value is None or value == "":
                return None
            try:
                return float(value)
            except (TypeError, ValueError) as exc:
                raise ToolError(f"classes[{idx}].{field} 必须是数字") from exc

        plans: list[dict[str, Any]] = []
        if classes:
            for idx, raw in enumerate(classes):
                if not isinstance(raw, dict):
                    raise ToolError(f"classes[{idx}] 必须是对象")
                name = str(raw.get("name") or "").strip()
                cls_prompt = str(raw.get("prompt") or raw.get("name_en") or "").strip()
                if not name or not cls_prompt:
                    raise ToolError(f"classes[{idx}] 需要非空的 name 和 prompt")
                plans.append({
                    "name": name,
                    "prompt": cls_prompt,
                    "synonyms": _terms(raw.get("synonyms") or raw.get("synonyms_en")),
                    "negatives": _terms(raw.get("negatives") or raw.get("negative_en")),
                    "confidence": _opt_float(raw.get("confidence"), "confidence", idx),
                })
        else:
            if not str(prompt).strip() or not str(class_name).strip():
                raise ToolError("单类别需要 prompt 和 class_name；多类别改用 classes 数组")
            plans.append({
                "name": str(class_name).strip(),
                "prompt": str(prompt).strip(),
                "synonyms": _terms(synonyms),
                "negatives": _terms(negatives),
                "confidence": None,
            })
        seen_names: set[str] = set()
        for plan in plans:
            key = plan["name"].casefold()
            if key in seen_names:
                raise ToolError(f"类别名重复：{plan['name']!r}")
            seen_names.add(key)

        warnings: list[str] = []
        probes: list[dict[str, Any]] = []
        recs: list[dict[str, Any]] = []
        recs_by_prompt: dict[str, dict[str, Any]] = {}
        for plan in plans:
            probe = self.ctx.probe_cache.get((plan["prompt"], False))
            if probe is None or probe.get("media_type") != "video":
                raise ToolError(
                    f"视频任务必须先对 prompt={plan['prompt']!r} 调用 probe_prompt 抽样分析帧探测，"
                    "再调用 create_task。"
                )
            if plan["prompt"] not in recs_by_prompt:
                recs_by_prompt[plan["prompt"]] = self._recommend_for(plan["prompt"])
            rec = recs_by_prompt[plan["prompt"]]
            if plan["confidence"] is None:
                plan["confidence"] = (
                    float(confidence) if confidence is not None else float(rec["confidence"])
                )
            delta = float(plan["confidence"]) - float(rec["confidence"])
            if abs(delta) >= 0.05:
                warnings.append(
                    f"类别 {plan['name']!r} 置信度 {float(plan['confidence']):.2f}"
                    f"与探测建议 {float(rec['confidence']):.2f} 相差 {delta:+.2f}"
                )
            probes.append(probe)
            recs.append(rec)
        method_confidence = min(float(p["confidence"]) for p in plans)

        spec_classes: list[dict[str, Any]] = []
        for plan in plans:
            spec_classes.append({
                "name": plan["name"],
                "name_en": plan["prompt"],
                "synonyms_en": plan["synonyms"],
                "negative_en": plan["negatives"],
                "confidence": float(plan["confidence"]),
            })
        primary_prompt = plans[0]["prompt"]
        method: dict[str, Any] = {
            "prompt": primary_prompt,  # 供计划卡/拼图匹配与汇报使用（模型内部字段）
            "prompt_frame": prompt_frame,
            "confidence": method_confidence,
            "min_track_frames": min_track_frames,
            "propagation_direction": propagation_direction,
            "replace_auto": bool(replace_auto),
        }
        # 校验 VideoMethodSpec / ClassSpec
        try:
            VideoMethodSpec.model_validate(
                {k: v for k, v in method.items() if k != "prompt"}
            )
            for c in spec_classes:
                ClassSpec.model_validate(c)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"视频任务参数不合法：{exc}") from exc
        spec = {
            "intent": "annotate",
            "project_id": self.ctx.project_id,
            "video_ids": [int(video["id"])],
            "classes": spec_classes,
            "method": method,
        }
        try:
            VideoTaskSpec.model_validate(spec)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"视频任务参数不合法：{exc}") from exc

        preview = {
            "media_type": "video",
            "video_id": int(video["id"]),
            "video_name": Path(str(video.get("rel_path") or "video")).name,
            "duration": float(video.get("duration") or 0),
            "analysis_fps": float(video.get("analysis_fps") or 0),
            "analysis_frame_count": n_frames,
            "prompt_frame": prompt_frame,
            "class_count": len(plans),
        }

        def _card_probe(stats: dict[str, Any]) -> dict[str, Any]:
            return {
                "prompt": stats.get("prompt") or "",
                "media_type": "video",
                "sampled": stats.get("sampled"),
                "total_detections": stats.get("total_detections"),
                "images_with_zero_detection": stats.get("images_with_zero_detection"),
                "zero_rate": stats.get("zero_rate"),
                "mean_per_image": stats.get("mean_per_image"),
                "mean_per_frame": stats.get("mean_per_frame"),
                "contact_sheet_url": stats.get("contact_sheet_url"),
                "sampled_frames": stats.get("sampled_frames") or [],
            }

        probe_map = {
            plan["prompt"]: _card_probe(probe)
            for plan, probe in zip(plans, probes)
        }
        sheet_map = {
            prompt: str(stats["contact_sheet_url"])
            for prompt, stats in probe_map.items()
            if stats.get("contact_sheet_url")
        }
        recommendation_map = {
            plan["prompt"]: {
                "confidence": float(rec["confidence"]),
                "tiling": False,
                "reason": rec["reason"],
            }
            for plan, rec in zip(plans, recs)
        }
        first_probe = probes[0]
        first_rec = recs[0]
        return {
            "needs_confirmation": True,
            "action": "create_task",
            "media_type": "video",
            "spec": spec,
            "preview": preview,
            "recommendation": {
                "confidence": float(first_rec["confidence"]),
                "tiling": False,
                "reason": first_rec["reason"],
                "prompt_frame": prompt_frame,
                "min_track_frames": min_track_frames,
            },
            "recommendations": recommendation_map,
            "probe": {
                "media_type": "video",
                "sampled": first_probe.get("sampled"),
                "zero_rate": first_probe.get("zero_rate"),
                "mean_per_image": first_probe.get("mean_per_image"),
                "mean_per_frame": first_probe.get("mean_per_frame"),
                "confidence": first_probe.get("confidence"),
                "tiling": False,
            },
            "probes": probe_map,
            "probe_sheets": sheet_map,
            "warnings": warnings,
            "note": "已生成视频标注计划，等待用户确认。请把视频名、类别、提示帧、"
                    "置信度、最小轨道帧数和传播方向清楚地告诉用户，并提醒查看抽样帧拼图。",
        }

    def _create_comparison(
        self,
        class_names: list[str],
        prompt: str = "",
        confidence: float = 0.35,
        tiling: bool = False,
        precision: str = "standard",
        scope: str = "baseline",
        match_iou: float = 0.5,
        unchanged_iou: float = 0.8,
        import_id: str = "",
    ) -> dict[str, Any]:
        """生成对比任务确认卡片；真正创建由 loop 在用户确认后完成。

        对比任务与普通任务的用户流程一致：对话 → 确认 → worker 推理 → 复核队列。
        区别只在于结果写候选表，复核页逐实例显示原标注/新推理的差异。
        """
        from ..schemas import TaskSpec
        from ..services import import_store

        if scope not in ("baseline", "all"):
            raise ToolError("scope 只能是 baseline 或 all")
        if not (0.0 <= float(match_iou) <= float(unchanged_iou) <= 1.0):
            raise ToolError("阈值必须满足 0 <= match_iou <= unchanged_iou <= 1")

        if import_id:
            imp = import_store.get_import(import_id)
            if imp is None or imp["project_id"] != self.ctx.project_id:
                raise ToolError(f"导入批次不存在：{import_id}")
            if imp["state"] != "active":
                raise ToolError(f"导入批次不是 active（当前 {imp['state']}）")
        else:
            imp = import_store.get_active_import(self.ctx.project_id)
            if imp is None:
                raise ToolError(
                    "项目还没有 active 的导入标签批次。请先让用户在「导入标签」里"
                    "导入 COCO/YOLO 标签，再进行对比。"
                )

        classes = repo.list_classes(self.ctx.project_id)
        index: dict[str, dict[str, Any]] = {}
        for c in classes:
            for name in (c.get("name"), c.get("name_en"),
                         *(c.get("synonyms_json") or [])):
                key = str(name or "").strip().casefold()
                if key:
                    index.setdefault(key, c)

        wanted: list[dict[str, Any]] = []
        missing: list[str] = []
        for raw in class_names or []:
            name = str(raw or "").strip()
            c = index.get(name.casefold())
            if c is None:
                missing.append(name)
            elif int(c["id"]) not in {int(x["id"]) for x in wanted}:
                wanted.append(c)
        if missing:
            available = "、".join(c["name"] for c in classes) or "（项目还没有类别）"
            raise ToolError(
                f"这些类别不在项目里：{missing}；可用类别：{available}。"
                "对比只能使用项目已有类别。"
            )
        if not wanted:
            raise ToolError("至少选择一个参与对比的类别")

        base_prompt = prompt.strip() or str(
            wanted[0].get("name_en") or wanted[0]["name"]
        )
        spec = {
            "intent": "annotate",
            "project_id": self.ctx.project_id,
            "classes": [{
                "name": c["name"],
                "name_en": c.get("name_en") or c["name"],
                "synonyms_en": list(c.get("synonyms_json") or []),
                "color": c.get("color") or "#22d3ee",
            } for c in wanted],
            "method": {
                "type": "text_prompt",
                "prompt": base_prompt,
                "confidence": float(confidence),
                "tiling": {"enabled": bool(tiling)},
                "precision": precision if precision in
                ("fast", "standard", "precise") else "standard",
            },
            "granularity": "mask+polygon",
            "verification": {"enabled": True, "level": "basic"},
        }
        try:
            validated = TaskSpec.model_validate(spec)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"对比任务参数不合法：{exc}") from exc

        if scope == "baseline":
            image_count = len(import_store.list_import_image_ids(imp["id"]))
        else:
            image_count = repo.count_images(self.ctx.project_id)

        comparison = {
            "import_id": imp["id"],
            "class_ids": [int(c["id"]) for c in wanted],
            "scope": scope,
            "match_iou": float(match_iou),
            "unchanged_iou": float(unchanged_iou),
            "name": "、".join(str(c["name"]) for c in wanted) + " · 标签对比",
        }
        return {
            "needs_confirmation": True,
            "action": "create_task",
            "comparison": comparison,
            "spec": spec,
            "preview": {
                "summary": validated.summary(),
                "image_count": image_count,
                "estimated_minutes": _estimate_minutes(image_count),
                "import_id": imp["id"],
                "import_name": imp.get("name", ""),
                "scope": scope,
                "match_iou": float(match_iou),
                "unchanged_iou": float(unchanged_iou),
                "classes": [c["name"] for c in wanted],
            },
            "note": "这是对比任务：重新推理的结果只写候选，不覆盖原标注。"
                    "确认并跑完后，请让用户去**复核队列**逐实例选择"
                    "「采用新 / 保留原 / 两者都留」；没有独立的对比页面。",
        }

    def _resolve_export_class_overrides(
        self, class_names: dict[str, str] | None,
    ) -> dict[int, str]:
        project_classes = repo.list_classes(self.ctx.project_id)
        valid_ids = {int(c["id"]): c for c in project_classes}
        by_name: dict[str, int] = {}
        by_en: dict[str, int] = {}
        for c in project_classes:
            cid = int(c["id"])
            label = str(c["name"] or "").strip()
            if label:
                by_name.setdefault(label, cid)
            en = str(c.get("name_en") or "").strip()
            if en:
                by_en.setdefault(en.lower(), cid)
            for syn in c.get("synonyms_json") or []:
                text = str(syn or "").strip()
                if text:
                    by_name.setdefault(text, cid)
                    by_en.setdefault(text.lower(), cid)
        overrides: dict[int, str] = {}
        if class_names:
            if not isinstance(class_names, dict):
                raise ToolError(
                    "class_names 必须是 {项目标签名或class_id: 导出标签名} 的对象"
                )
            for raw_key, raw_name in class_names.items():
                key = str(raw_key).strip()
                cid: int | None = None
                try:
                    maybe_id = int(key)
                    if maybe_id in valid_ids:
                        cid = maybe_id
                except (TypeError, ValueError):
                    pass
                if cid is None:
                    cid = by_name.get(key) or by_en.get(key.lower())
                if cid is None:
                    available = "、".join(
                        f"{c['name']}(id={c['id']})" for c in project_classes
                    )
                    raise ToolError(
                        f"class_names 里的标签 {key!r} 不在当前项目里；"
                        f"可用标签：{available or '（无）'}"
                    )
                name = str(raw_name or "").strip()
                if name:
                    overrides[cid] = name
        return overrides

    def _export_video_dataset(
        self,
        *,
        kind: str,
        format: str,
        only_verified: bool,
        include_empty: bool,
        output_name: str,
        class_names: dict[str, str] | None,
        frame_start: int,
        frame_end: int | None,
        frame_stride: int,
        only_annotated_frames: bool,
        video_mode: str,
        segmentation_format: str,
        frame_size: str,
        frame_max_side: int,
        image_format: str,
        overlay_fps: float,
        burn_score: bool,
        materialize_frames: bool,
    ) -> dict[str, Any]:
        from ..services import video_export
        from ..video_schemas import VideoExportIn, VideoExportSpec

        kind = kind or "coco-video"
        if kind not in ("coco-video", "frame-dataset", "overlay-mp4"):
            raise ToolError("kind 只能是 coco-video / frame-dataset / overlay-mp4")
        video = self._project_video()
        if not video_mode:
            video_mode = "copy" if kind == "frame-dataset" else (
                "none" if kind == "overlay-mp4" else "symlink"
            )
        overrides = self._resolve_export_class_overrides(class_names)
        try:
            spec = VideoExportSpec(
                kind=kind,
                format=format,
                only_verified=bool(only_verified),
                include_empty=bool(include_empty),
                frame_start=int(frame_start or 0),
                frame_end=None if frame_end in (None, "") else int(frame_end),
                frame_stride=int(frame_stride or 1),
                only_annotated_frames=bool(only_annotated_frames),
                video_mode=video_mode,
                segmentation_format=segmentation_format,
                frame_size=frame_size,
                frame_max_side=int(frame_max_side if frame_max_side is not None else 1280),
                image_format=image_format,
                overlay_fps=float(overlay_fps or 0),
                burn_score=bool(burn_score),
                materialize_frames=bool(materialize_frames),
            )
            body = VideoExportIn(
                export=spec,
                output_name=str(output_name or ""),
                video_ids=[int(video["id"])],
                class_names=overrides,
            )
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"视频导出参数不合法：{exc}") from exc
        try:
            preview = video_export.build_video_export_preview(self.ctx.project_id, body)
        except Exception as exc:  # noqa: BLE001
            detail = getattr(exc, "detail", None) or str(exc)
            raise ToolError(f"无法生成视频导出预览：{detail}") from exc
        counts = preview.get("counts") or {}
        if int(counts.get("frames") or 0) <= 0 or int(counts.get("videos") or 0) <= 0:
            raise ToolError(
                "没有可导出的视频帧/轨道。请检查「只导出已确认轨道」「包含无标注」"
                "和帧范围/步长设置。"
            )
        all_names = {str(c["id"]): str(c["name"]) for c in preview.get("classes", [])}
        resolved_name = str(preview.get("output_name") or "")
        return {
            "needs_confirmation": True,
            "action": "export_dataset",
            "media_type": "video",
            "export_kind": kind,
            "spec": {
                "export": preview["options"],
                "output_name": resolved_name,
                "video_ids": [int(video["id"])],
                "class_names": all_names,
            },
            "export_preview": preview,
            "output_name": resolved_name,
            "output_dir": str(preview.get("out_dir") or ""),
            "class_labels": [{
                "id": int(c["id"]),
                "name": str(c["name"]),
                "name_en": str(c.get("name_en") or ""),
            } for c in repo.list_classes(self.ctx.project_id)],
            "warnings": list(preview.get("warnings") or []),
            "note": "已生成视频导出确认卡片，等待用户确认后才执行导出；"
                    "确认前不会写入任何文件。一视频一项目固定不划分 train/val/test。",
        }

    def _export_dataset(self, format: str = "yolo-detect",
                        split_mode: str = "none",
                        ratios: list[float] | None = None,
                        seed: int = 42,
                        stratified: bool = True,
                        image_mode: str = "symlink",
                        only_verified: bool = False,
                        include_empty: bool = True,
                        output_name: str = "",
                        class_names: dict[str, str] | None = None,
                        kind: str = "",
                        frame_start: int = 0,
                        frame_end: int | None = None,
                        frame_stride: int = 1,
                        only_annotated_frames: bool = True,
                        video_mode: str = "",
                        segmentation_format: str = "rle",
                        frame_size: str = "original",
                        frame_max_side: int = 1280,
                        image_format: str = "jpg",
                        overlay_fps: float = 0.0,
                        burn_score: bool = False,
                        materialize_frames: bool = True) -> dict[str, Any]:
        """只生成确认卡片与预览，不写盘；真正导出在用户确认后由 loop 执行。"""
        self.ctx.check_deadline()
        if self.is_video:
            if split_mode not in ("none", ""):
                raise ToolError("视频项目一视频一项目，不支持划分 split_mode；请使用 none")
            if ratios:
                raise ToolError("视频项目不支持 ratios 划分，请留空 ratios")
            return self._export_video_dataset(
                kind=kind or "coco-video",
                format=format,
                only_verified=bool(only_verified),
                include_empty=bool(include_empty),
                output_name=output_name,
                class_names=class_names,
                frame_start=frame_start,
                frame_end=frame_end,
                frame_stride=frame_stride,
                only_annotated_frames=only_annotated_frames,
                video_mode=video_mode,
                segmentation_format=segmentation_format,
                frame_size=frame_size,
                frame_max_side=frame_max_side,
                image_format=image_format,
                overlay_fps=overlay_fps,
                burn_score=burn_score,
                materialize_frames=materialize_frames,
            )
        from ..api.exports import ExportIn, build_export_preview
        from ..schemas import ExportSpec

        project_classes = repo.list_classes(self.ctx.project_id)
        overrides = self._resolve_export_class_overrides(class_names)

        try:
            ratio_values = tuple(float(r) for r in (ratios or (0.8, 0.1, 0.1)))
            if len(ratio_values) != 3 or any(r < 0 for r in ratio_values):
                raise ValueError("ratios 必须是 3 个非负数 [train, val, test]")
            if split_mode == "ratios" and sum(ratio_values) <= 0:
                raise ValueError("ratios 之和必须大于 0")
            split_spec = ExportSpec(
                format=format,
                split_mode=split_mode,
                ratios=ratio_values,
                seed=int(seed),
                stratified=bool(stratified),
                image_mode=image_mode,
                only_verified=bool(only_verified),
                include_empty=bool(include_empty),
            )
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"导出参数不合法：{exc}") from exc

        body = ExportIn(
            export=split_spec,
            output_name=str(output_name or ""),
            class_names=overrides,
        )
        try:
            preview = build_export_preview(self.ctx.project_id, body)
        except Exception as exc:  # noqa: BLE001
            detail = getattr(exc, "detail", None) or str(exc)
            raise ToolError(f"无法生成导出预览：{detail}") from exc

        if int(preview.get("counts", {}).get("images", 0)) <= 0:
            raise ToolError(
                "没有可导出的图片。若关闭了「包含无标注图片」或开启了"
                "「只导出人工确认标注」，请调整选项后再试。"
            )

        # 带上全部类别的当前导出名，前端卡片直接据此编辑；只覆盖本次导出。
        all_names = {str(c["id"]): str(c["name"]) for c in preview.get("classes", [])}
        resolved_name = str(preview.get("output_name") or "")
        out_dir = str(preview.get("out_dir") or "")
        warnings = list(preview.get("warnings") or [])
        return {
            "needs_confirmation": True,
            "action": "export_dataset",
            "spec": {
                "export": preview["options"],
                "output_name": resolved_name,
                "class_names": all_names,
            },
            "export_preview": preview,
            "output_name": resolved_name,
            "output_dir": out_dir,
            "class_labels": [{
                "id": int(c["id"]),
                "name": str(c["name"]),
                "name_en": str(c.get("name_en") or ""),
            } for c in project_classes],
            "warnings": warnings,
            "note": "已生成导出确认卡片，等待用户确认后才执行导出；"
                    "确认前不会写入任何文件。用户可以在卡片上修改选项并实时预览。",
        }

    def _list_exports(self, limit: int = 10) -> dict[str, Any]:
        self.ctx.check_deadline()
        from ..api.exports import list_export_records

        try:
            n = max(1, min(int(limit), 50))
        except (TypeError, ValueError) as exc:
            raise ToolError("limit 必须是 1~50 的整数") from exc
        records = list_export_records(self.ctx.project_id, n)
        exports = [{
            "name": r.get("name") or "",
            "out_dir": r.get("path") or "",
            "output_name": r.get("output_name") or r.get("name") or "",
            "format": r.get("format") or "",
            "media_type": r.get("media_type") or "image",
            "export_kind": r.get("export_kind") or "",
            "counts": r.get("counts") or {},
            "warnings": r.get("warnings") or [],
            "exported_at": r.get("exported_at"),
            "modified": r.get("modified"),
        } for r in records]
        return {
            "project_id": self.ctx.project_id,
            "count": len(exports),
            "exports": exports,
            "note": "这是只读查询，不会触发导出。"
                    if exports else
                    "当前项目还没有带项目归属信息的导出记录。",
        }

    # ------------------------------------------------------------------ #
    # 模型记忆：状态 / 训练 / 选择 / 回滚 / 自动化
    # ------------------------------------------------------------------ #

    def _get_model_state(self) -> dict[str, Any]:
        """当前模型与来源、可选模型、自动化和训练就绪度，全部来自后端真实状态。"""
        from ..api import models as models_api
        from ..services import model_registry as mr

        if not mr.model_memory_enabled():
            raise ToolError("模型记忆未启用（model_memory.enabled=false），无法查询模型状态")
        state = models_api.project_model_state(self.ctx.project_id)
        cur = state.get("current")
        current = None
        if cur:
            model = cur.get("model") or {}
            current = {
                "model_id": cur.get("model_id"),
                "label": model.get("label") or cur.get("model_id"),
                "kind": model.get("kind"),
                "source": cur.get("source"),
                "source_label": cur.get("source_label"),
                "reason_label": cur.get("reason_label"),
                "threshold": cur.get("threshold"),
                "description": model.get("description") or "",
                "classes": model.get("classes") or [],
            }
        options = []
        for opt in state.get("model_options") or []:
            prov = opt.get("provenance") or {}
            gate = prov.get("gate") or {}
            options.append({
                "model_id": opt.get("model_id"),
                "label": opt.get("label"),
                "kind": opt.get("kind"),
                "status": opt.get("status"),
                "scope": opt.get("scope"),
                "classes": opt.get("classes") or [],
                "bindable_classes": opt.get("bindable_classes") or [],
                "disabled": bool(opt.get("disabled")),
                "disabled_reason": opt.get("disabled_reason") or "",
                "description": opt.get("description") or "",
                "gate": _compact_gate(gate) if gate else {},
            })
        training = state.get("training") or {}
        return {
            "current": current,
            "current_models": state.get("current_models") or [],
            "bindings": [
                {
                    "class_name": b.get("class_name"),
                    "model_id": b.get("model_id"),
                    "label": (b.get("model") or {}).get("label") or b.get("model_id"),
                    "source_label": b.get("source_label"),
                    "reason_label": b.get("reason_label"),
                    "threshold": b.get("threshold"),
                }
                for b in (state.get("bindings") or [])
            ],
            "model_options": options,
            "auto_route": state.get("auto_route") or {},
            "auto_train": training.get("auto_train") or {},
            "training": {
                "status": training.get("status"),
                "reason": training.get("reason") or "",
                "media_type": training.get("media_type") or self.media_type,
                "confirmed_unit": training.get("confirmed_unit") or (
                    "帧" if self.is_video else "张"),
                "can_manual": bool(training.get("can_manual")),
                "manual_reason": training.get("manual_reason") or "",
                "confirmed_images": training.get("confirmed_images"),
                "confirmed_frames": training.get("confirmed_frames",
                                                 training.get("confirmed_images")),
                "confirmed_tracks": training.get("confirmed_tracks", 0),
                "min_images": training.get("min_images"),
                "min_manual_images": training.get("min_manual_images"),
                "max_video_frames": training.get("max_video_frames", 0),
                "covered_classes": training.get("covered_classes") or [],
                "counts": training.get("counts") or {},
                "positive_counts": training.get("positive_counts") or {},
                "class_counts": training.get("class_counts") or {},
                "classes": training.get("classes") or [],
                "data_fingerprint": training.get("data_fingerprint") or "",
                "warnings": training.get("warnings") or [],
                "active_run": _compact_training_run(training.get("active_run")),
                "latest_run": _compact_training_run(training.get("latest_run")),
            },
            "note": (
                "汇报模型与训练情况时使用这些字段；选择/回滚/训练/自动化修改请直接调用"
                "对应工具，自动模式由系统自动批准执行，不要等待用户确认。"
                if self.is_auto_mode
                else "汇报模型与训练情况时使用这些字段；选择/回滚/训练/自动化修改必须调用"
                     "对应工具生成确认卡片，等用户确认后才能说已生效。"
            ),
        }

    def _get_training_status(self, run_id: int | None = None) -> dict[str, Any]:
        from ..services import model_training as training_mod

        runs = training_mod.list_runs(self.ctx.project_id, limit=5)
        run: dict[str, Any] | None = None
        if run_id is not None:
            run = training_mod.get_run(int(run_id))
            if run is None or run.get("project_id") != self.ctx.project_id:
                raise ToolError(f"训练任务不存在或不属于当前项目：{run_id}")
        else:
            state = training_mod.training_state(self.ctx.project_id)
            run = state.get("active_run") or state.get("latest_run")
            if run is None and runs:
                run = runs[0]
        if run is None:
            return {"run": None, "recent_runs": [],
                    "note": "项目还没有训练任务。"}
        return {
            "run": _compact_training_run(run, details=True),
            "recent_runs": [_compact_training_run(r) for r in runs],
            "note": ("state=queued/running 表示队列/训练中；done 时看 gate 每类结论与"
                     "binding 是否已自动绑定。gate 未通过的类别保持原绑定。"),
        }

    def _start_training(self, reason: str = "") -> dict[str, Any]:
        from ..services import model_registry as mr
        from ..services import model_training as training_mod

        cfg = get_config()
        if not mr.model_memory_enabled(cfg):
            raise ToolError("模型记忆未启用（model_memory.enabled=false）")
        settings = training_mod.training_settings(cfg)
        if not settings.get("enabled", True):
            raise ToolError("模型训练未启用（model_memory.training.enabled=false）")
        state = training_mod.training_state(self.ctx.project_id, cfg)
        active = state.get("active_run")
        if active:
            raise ToolError(
                f"已有训练任务 #{active.get('id')}（{active.get('state')}），"
                "等它结束后再提交新训练；可用 get_training_status 查看进度。"
            )
        if not state.get("can_manual"):
            raise ToolError(state.get("manual_reason") or "当前不满足手动训练条件")
        fp = str(state.get("data_fingerprint") or "")
        if fp and training_mod._already_trained(self.ctx.project_id, fp):
            raise ToolError("当前已确认数据（相同数据指纹）已经训练过，无需重复提交；"
                            "补充或修正已确认标注后再训练。")
        training_payload = {
            "media_type": state.get("media_type") or self.media_type,
            "confirmed_unit": state.get("confirmed_unit") or (
                "帧" if self.is_video else "张"),
            "confirmed_images": state.get("confirmed_images"),
            "confirmed_frames": state.get("confirmed_frames",
                                          state.get("confirmed_images")),
            "confirmed_tracks": state.get("confirmed_tracks", 0),
            "min_images": state.get("min_images"),
            "min_manual_images": state.get("min_manual_images"),
            "max_video_frames": state.get("max_video_frames", 0),
            "covered_classes": state.get("covered_classes") or [],
            "classes": state.get("classes") or [],
            "counts": state.get("counts") or {},
            "positive_counts": state.get("positive_counts") or {},
            "class_counts": state.get("class_counts") or {},
            "data_fingerprint": fp,
            "warnings": state.get("warnings") or [],
            "auto_route": state.get("auto_route") or {},
            "auto_train": state.get("auto_train") or {},
            "reason": reason,
        }
        return {
            "needs_confirmation": True,
            "action": "start_training",
            "media_type": state.get("media_type") or self.media_type,
            "training": training_payload,
            "note": "已生成训练确认卡片，等待用户确认。确认前不要声称已提交训练；"
                    "训练是一个项目级多类模型，完成后按类别闸门评估，不会自动重跑标注。",
        }

    def _select_model(self, model_id: str, reason: str = "") -> dict[str, Any]:
        from ..api import models as models_api
        from ..services import model_registry as mr

        cfg = get_config()
        if not mr.model_memory_enabled(cfg):
            raise ToolError("模型记忆未启用（model_memory.enabled=false）")
        mid = str(model_id or "").strip()
        if mid in ("base", "基座", "sam3", "SAM3"):
            mid = mr.BASE_MODEL_ID
        classes = repo.list_classes(self.ctx.project_id)
        class_names = [c["name"] for c in classes]
        artifacts = mr.list_artifacts()
        options = models_api._model_options(self.ctx.project_id, class_names, artifacts)
        opt = next((o for o in options if o.get("model_id") == mid), None)
        if opt is None:
            available = "、".join(f"{o.get('model_id')}（{o.get('label')}）"
                                  for o in options) or "（无）"
            raise ToolError(f"模型不存在或已退役：{mid}。可选模型：{available}")
        if opt.get("disabled") and mid != mr.BASE_MODEL_ID:
            raise ToolError(opt.get("disabled_reason") or "该模型当前不可绑定")
        if mid == mr.BASE_MODEL_ID:
            targets = ["*"] + class_names
        else:
            targets = list(opt.get("bindable_classes") or [])
            if not targets:
                if class_names:
                    raise ToolError("该模型不覆盖本项目的任何可用类别")
                targets = ["*"]

        def effective(class_name: str) -> dict[str, Any] | None:
            b = mr.get_binding(self.ctx.project_id, class_name)
            if b is None and class_name != "*":
                b = mr.get_binding(self.ctx.project_id, "*")
            return b

        if all((effective(cn) or {}).get("model_id") == mid for cn in targets):
            return {"ok": True, "changed": False, "model_id": mid,
                    "classes": targets,
                    "note": "当前项目已经是该模型，无需切换。"}
        state = models_api.project_model_state(self.ctx.project_id)
        prov = opt.get("provenance") or {}
        gate = prov.get("gate") or {}
        cur = state.get("current")
        current = None
        if cur:
            model = cur.get("model") or {}
            current = {
                "model_id": cur.get("model_id"),
                "label": model.get("label") or cur.get("model_id"),
                "source_label": cur.get("source_label"),
                "threshold": cur.get("threshold"),
            }
        return {
            "needs_confirmation": True,
            "action": "select_model",
            "model_id": mid,
            "model": {
                "model_id": mid,
                "label": opt.get("label"),
                "kind": opt.get("kind"),
                "status": opt.get("status"),
                "scope": opt.get("scope"),
                "description": opt.get("description") or "",
                "classes": opt.get("classes") or [],
                "bindable_classes": opt.get("bindable_classes") or [],
                "gate": _compact_gate(gate) if gate else {},
            },
            "classes": targets,
            "current": current,
            "current_models": state.get("current_models") or [],
            "reason": reason,
            "note": "已生成模型切换确认卡片，等待用户确认。确认前不要声称已切换；"
                    "不覆盖的类别保持原绑定。",
        }

    def _rollback_model(self, reason: str = "") -> dict[str, Any]:
        from ..api import models as models_api
        from ..services import model_registry as mr

        cfg = get_config()
        if not mr.model_memory_enabled(cfg):
            raise ToolError("模型记忆未启用（model_memory.enabled=false）")
        classes = repo.list_classes(self.ctx.project_id)
        class_names = [c["name"] for c in classes]
        bindings = {str(b.get("class_name")): b for b in mr.list_bindings(self.ctx.project_id)}

        def effective(cn: str) -> dict[str, Any] | None:
            return bindings.get(cn) or (bindings.get("*") if cn != "*" else None)

        targets_cn = class_names or ["*"]
        if all((effective(cn) or {}).get("model_id", mr.BASE_MODEL_ID) == mr.BASE_MODEL_ID
               for cn in ["*"] + targets_cn):
            return {"ok": True, "changed": False, "model_id": mr.BASE_MODEL_ID,
                    "note": "当前已经全部使用基座模型，无需回滚。"}
        state = models_api.project_model_state(self.ctx.project_id)
        cur = state.get("current")
        current = None
        if cur:
            model = cur.get("model") or {}
            current = {
                "model_id": cur.get("model_id"),
                "label": model.get("label") or cur.get("model_id"),
                "source_label": cur.get("source_label"),
                "threshold": cur.get("threshold"),
            }
        base = models_api._artifact_provenance(self.ctx.project_id, mr.BASE_MODEL_ID)
        return {
            "needs_confirmation": True,
            "action": "rollback_model",
            "target": {
                "model_id": mr.BASE_MODEL_ID,
                "label": base.get("label") or "SAM3 基座模型",
                "description": base.get("description") or "",
            },
            "classes": ["*"] + class_names,
            "current": current,
            "current_models": state.get("current_models") or [],
            "reason": reason,
            "note": "已生成回滚确认卡片，等待用户确认。确认前不要声称已回滚；"
                    "回滚会把项目所有类别恢复到 SAM3 基座模型。",
        }

    def _set_model_automation(
        self,
        project_auto_route: bool | None = None,
        project_auto_train: bool | None = None,
        global_auto_route: bool | None = None,
        global_auto_train: bool | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        from ..services import model_registry as mr
        from ..services import model_router as router_mod
        from ..services import model_training as training_mod

        cfg = get_config()
        if not mr.model_memory_enabled(cfg):
            raise ToolError("模型记忆未启用（model_memory.enabled=false）")
        requested = {
            "project_auto_route": project_auto_route,
            "project_auto_train": project_auto_train,
            "global_auto_route": global_auto_route,
            "global_auto_train": global_auto_train,
        }
        if all(v is None for v in requested.values()):
            raise ToolError("至少提供一个要修改的自动化开关")
        current = {
            "project_auto_route": router_mod.project_auto_route_enabled(self.ctx.project_id),
            "project_auto_train": training_mod.project_auto_train_enabled(self.ctx.project_id),
            "global_auto_route": router_mod.global_auto_route_enabled(cfg),
            "global_auto_train": training_mod.global_auto_train_enabled(cfg),
        }
        meta = {
            "project_auto_route": ("project", "auto_route", "项目自动绑定"),
            "project_auto_train": ("project", "auto_train", "项目自动训练"),
            "global_auto_route": ("global", "auto_route", "全局自动绑定（所有项目）"),
            "global_auto_train": ("global", "auto_train", "全局自动训练（所有项目）"),
        }
        changes = []
        for key, value in requested.items():
            if value is None:
                continue
            want = bool(value)
            if want == bool(current[key]):
                continue
            scope, setting_key, label = meta[key]
            changes.append({
                "scope": scope, "key": setting_key, "name": key,
                "label": label, "from": bool(current[key]), "to": want,
            })
        if not changes:
            return {"ok": True, "changed": False, "settings": current,
                    "note": "这些自动化开关已经是目标状态，无需修改。"}
        return {
            "needs_confirmation": True,
            "action": "set_model_automation",
            "automation": {"changes": changes, "settings": current},
            "reason": reason,
            "note": "已生成自动化设置确认卡片，等待用户确认。确认前不要声称已生效；"
                    "全局开关会影响所有项目，请在汇报里明确提醒。",
        }

    def _ask_human(self, question: str, options: list[str] | None = None) -> dict[str, Any]:
        """挂起会话等用户答复。

        这里只返回一个标记，真正的「挂起」由 loop 层处理——
        工具本身不该知道会话状态机怎么运转。
        """
        return {
            # action 必须显式给出：loop.confirm() 靠它决定怎么处理这次挂起。
            # 早先漏了这个字段，导致用户回答之后 loop 匹配不到分支、
            # 回灌给模型的是「未知的待确认动作：None」，用户的答案被丢掉。
            "action": "ask_human",
            "awaiting_human": True,
            "question": question,
            "options": options or [],
            "note": "会话已挂起，等待用户答复。",
        }


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #

def _sample_frame_indices(total_frames: int, n: int) -> list[int]:
    """在 0..total_frames-1 均匀抽取最多 n 个不同帧索引（含首尾）。"""
    total = int(total_frames or 0)
    if total <= 0:
        return []
    count = max(1, min(int(n or 1), total))
    if count == 1:
        return [0]
    raw = [round(i * (total - 1) / (count - 1)) for i in range(count)]
    out: list[int] = []
    for idx in raw:
        v = max(0, min(total - 1, int(idx)))
        if v not in out:
            out.append(v)
    return sorted(out)


def _estimate_minutes(n_images: int, seconds_per_image: float = 3.5,
                      *, classes: int = 1, tiling: bool = False) -> float:
    """粗略估计标注耗时，用于让用户判断代价。

    实测（2080 Ti / fp16 / 1280x1024）：模型加载完成后约 3~4 秒一张。
    多类别复用 image encoder，从第二类起每类约 1~1.5 秒；分块按默认 2×2
    粗乘。这是量级估计，不是承诺，多 worker 并行会相应缩短。
    """
    per_image = seconds_per_image + max(0, int(classes) - 1) * 1.2
    if tiling:
        per_image *= 4
    return round(n_images * per_image / 60, 1)


def _decode_mask(rle: dict):
    """把 worker 返回的 RLE 解码成布尔 mask（用于画拼图）。"""
    from ..utils import rle as rle_utils

    try:
        return rle_utils.decode(rle)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# 由 probe 统计驱动的策略（纯函数；不按类别名/数据集名分支）
# --------------------------------------------------------------------------- #

_PLAN_POLICY_DEFAULTS: dict[str, float] = {
    "min_zero_gain": 0.10,
    "max_det_inflation": 2.0,
    "max_score_drop": 0.10,
    "max_clip_margin_drop": 0.05,
    "max_low_margin_rate_increase": 0.25,
    "zero_rate_target": 0.10,
    "gray_quantile": 0.10,
    "small_box_quantile": 0.10,
    "gray_band_max": 0.20,
    "max_box_ratio_for_tiling": 0.15,
}


def _plan_policy() -> dict[str, float]:
    out = dict(_PLAN_POLICY_DEFAULTS)
    override = get_config().get("agent.plan_policy", {}) or {}
    if isinstance(override, dict):
        for key, value in override.items():
            if key in out:
                try:
                    out[key] = float(value)
                except (TypeError, ValueError):
                    continue
    return out


def _percentile(values: list[float], q: float) -> float | None:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    q = min(1.0, max(0.0, float(q)))
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def _quantiles(values: list[float], qs: list[float]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for q in qs:
        value = _percentile(values, q)
        out[f"p{int(round(q * 100))}"] = round(value, 4) if value is not None else None
    return out


def _normalize_thresholds(values: list[float] | None) -> list[float]:
    """阈值档位：去重、排序、限制在 0.01~1.0，最多 5 档。"""
    out: list[float] = []
    for value in values or []:
        try:
            f = float(value)
        except (TypeError, ValueError):
            continue
        f = round(min(1.0, max(0.01, f)), 4)
        if f not in out:
            out.append(f)
    return sorted(out)[:5]


def _threshold_scan(
    scores_by_image: list[list[float]], thresholds: list[float],
) -> list[dict[str, Any]]:
    """按分数分档统计（同一批推理结果的后过滤，不额外跑模型）。"""
    rows: list[dict[str, Any]] = []
    n_images = len(scores_by_image)
    for threshold in thresholds:
        counts = [sum(1 for s in scores if s >= threshold)
                  for scores in scores_by_image]
        total = sum(counts)
        zero = sum(1 for c in counts if c == 0)
        rows.append({
            "threshold": float(threshold),
            "total_detections": total,
            "mean_per_image": round(total / n_images, 2) if n_images else None,
            "images_with_zero_detection": zero,
            "zero_rate": round(zero / n_images, 3) if n_images else None,
        })
    return rows


def _recommend_confidence(
    stats: dict[str, Any], policy: dict[str, float],
) -> dict[str, Any]:
    """从 threshold_scan 选阈值：优先满足零检出目标的最低档，否则取拐点。"""
    rows = [r for r in (stats.get("threshold_scan") or [])
            if r.get("threshold") is not None]
    fallback = float(stats.get("confidence") or 0.35)
    if not rows:
        return {"confidence": fallback, "reason": "没有 threshold_scan，沿用 probe 阈值"}
    target = float(policy["zero_rate_target"])
    eligible = [r for r in rows if float(r.get("zero_rate") or 0.0) <= target]
    if eligible:
        chosen = min(eligible, key=lambda r: float(r["threshold"]))
        return {
            "confidence": float(chosen["threshold"]),
            "reason": (
                f"最低满足零检出率≤{target:.0%} 的档位：阈值 {chosen['threshold']}，"
                f"零检出 {chosen.get('zero_rate')}，每图 {chosen.get('mean_per_image')} 个"
            ),
        }
    best = rows[0]
    best_drop = -1.0
    prev = None
    for row in sorted(rows, key=lambda r: float(r["threshold"])):
        total = float(row.get("total_detections") or 0)
        if prev is not None:
            drop = float(prev.get("total_detections") or 0) - total
            if drop > best_drop:
                best_drop = drop
                best = row
        prev = row
    return {
        "confidence": float(best["threshold"]),
        "reason": (
            f"没有档位满足零检出率≤{target:.0%}；取检出数下降最陡的拐点 "
            f"阈值 {best['threshold']}（零检出 {best.get('zero_rate')}）"
        ),
    }


def _choose_variant(rows: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """从 probe_variants 的统计里确定性地选一个提示词。"""
    def zero(r: dict[str, Any]) -> float:
        value = r.get("zero_rate")
        return float(value) if value is not None else 1.0

    def mean(r: dict[str, Any]) -> float:
        value = r.get("mean_per_image")
        return float(value) if value is not None else 0.0

    usable = {k: v for k, v in rows.items() if mean(v) > 0 and zero(v) <= 0.5}
    if not usable:
        best = sorted(rows, key=lambda k: (zero(rows[k]), k))[0]
        return best, (
            "所有变体零检出率都偏高或没有检出；选零检出率最低的一个，"
            "建议让用户确认说法，或换一个类别/说法重新探测"
        )

    with_margin = {
        k: v for k, v in usable.items() if v.get("clip_margin_median") is not None
    }
    if with_margin:
        best = sorted(
            with_margin,
            key=lambda k: (
                -float(with_margin[k]["clip_margin_median"]), zero(with_margin[k]), k,
            ),
        )[0]
        r = with_margin[best]
        return best, (
            f"CLIP margin 中位数最高（{float(r['clip_margin_median']):.3f}），"
            f"零检出率 {zero(r):.0%}、每图 {mean(r):.1f} 个"
        )

    means = sorted(mean(v) for v in usable.values())
    median = means[len(means) // 2] or 1.0
    pool = {k: v for k, v in usable.items() if mean(v) <= 1.5 * median} or usable
    best = sorted(pool, key=lambda k: (zero(pool[k]), mean(pool[k]), k))[0]
    r = pool[best]
    return best, (
        f"CLIP 不可用；选零检出率最低（{zero(r):.0%}）且每图检出 "
        f"{mean(r):.1f} 个（未明显多检）的变体"
    )


def _tiling_advice(
    off: dict[str, Any], on: dict[str, Any], policy: dict[str, float],
) -> dict[str, Any]:
    """比较 tiling 开/关；只有收益覆盖代价时才建议开启。"""
    off_total = float(off.get("total_detections") or 0)
    on_total = float(on.get("total_detections") or 0)
    inflation = (on_total + 1.0) / (off_total + 1.0)
    zero_gain = float(off.get("zero_rate") or 0.0) - float(on.get("zero_rate") or 0.0)
    off_score = off.get("median_of_medians_score")
    on_score = on.get("median_of_medians_score")
    score_drop = (
        float(off_score) - float(on_score)
        if off_score is not None and on_score is not None else 0.0
    )
    off_margin = off.get("clip_margin_median")
    on_margin = on.get("clip_margin_median")
    margin_drop = (
        float(off_margin) - float(on_margin)
        if off_margin is not None and on_margin is not None else 0.0
    )

    def _low_rate(stats: dict[str, Any]) -> float | None:
        scored = stats.get("clip_scored")
        if not scored:
            return None
        return float(stats.get("low_clip_margin_count") or 0) / float(scored)

    off_low, on_low = _low_rate(off), _low_rate(on)
    low_rate_increase = (
        (on_low or 0.0) - (off_low or 0.0)
        if off_low is not None or on_low is not None else 0.0
    )
    ratio_p50 = off.get("box_min_side_ratio_p50")
    metrics = {
        "det_inflation": round(inflation, 3),
        "zero_gain": round(zero_gain, 3),
        "score_drop": round(score_drop, 3),
        "clip_margin_drop": round(margin_drop, 3),
        "low_margin_rate_increase": round(low_rate_increase, 3),
        "box_min_side_ratio_p50": ratio_p50,
        "off_total": int(off_total),
        "on_total": int(on_total),
    }
    failures: list[str] = []
    if zero_gain < float(policy["min_zero_gain"]):
        failures.append(f"零检出改善 {zero_gain:+.3f} < {policy['min_zero_gain']:.2f}")
    if inflation > float(policy["max_det_inflation"]):
        failures.append(f"检出膨胀 {inflation:.2f}x > {policy['max_det_inflation']:.2f}x")
    if (
        ratio_p50 is not None
        and float(ratio_p50) >= float(policy["max_box_ratio_for_tiling"])
    ):
        failures.append(
            f"目标短边中位数已达图像短边的 {float(ratio_p50):.0%} "
            f"≥ {policy['max_box_ratio_for_tiling']:.0%}，分块无收益且易产生碎片"
        )
    if score_drop > float(policy["max_score_drop"]):
        failures.append(f"分数下降 {score_drop:.3f} > {policy['max_score_drop']:.2f}")
    if margin_drop > float(policy["max_clip_margin_drop"]):
        failures.append(
            f"clip margin 下降 {margin_drop:.3f} > {policy['max_clip_margin_drop']:.2f}"
        )
    if low_rate_increase > float(policy["max_low_margin_rate_increase"]):
        failures.append(
            f"低 margin 比例增加 {low_rate_increase:+.3f} > "
            f"{policy['max_low_margin_rate_increase']:.2f}"
        )
    return {
        "enabled": not failures,
        "reason": (
            "tiling 的零检出收益覆盖了膨胀/分数/clip 代价"
            if not failures else "；".join(failures)
        ),
        "metrics": metrics,
    }


def _review_calibration(
    stats: dict[str, Any], policy: dict[str, float],
    threshold: float | None = None,
) -> dict[str, Any]:
    """从 probe 统计生成 per-task 复核校准值（不是类别常量）。

    ``threshold`` 是计划实际使用的 confidence；灰区下界必须相对它计算，
    否则 probe 阈值和任务阈值不同时灰区会失效。
    """
    n = int(stats.get("sampled") or 0)
    zero = int(stats.get("images_with_zero_detection") or 0)
    absence = round((zero + 1.0) / (n + 2.0), 4) if n else None

    box_qs = stats.get("box_min_side_quantiles") or {}
    box_key = f"p{int(round(float(policy['small_box_quantile']) * 100))}"
    small_box = box_qs.get(box_key)
    small_box_px = round(float(small_box), 2) if small_box is not None else None

    base_threshold = threshold if threshold is not None else stats.get("confidence")
    score_qs = stats.get("score_quantiles") or {}
    score_key = f"p{int(round(float(policy['gray_quantile']) * 100))}"
    score_p = score_qs.get(score_key)
    gray_floor = None
    if base_threshold is not None and score_p is not None:
        base = float(base_threshold)
        if float(score_p) > base + 0.01:
            gray_floor = round(
                min(float(score_p), base + float(policy["gray_band_max"])), 4,
            )

    # 每图平均检出数：取 threshold_scan 里最接近任务阈值的那一档，
    # 没有扫描结果时退回 stats 顶层（probe 默认阈值的值）。
    expected_mean = stats.get("mean_per_image")
    scan = stats.get("threshold_scan") or []
    if base_threshold is not None and scan:
        nearest = min(
            scan, key=lambda r: abs(float(r.get("threshold") or 0) - float(base_threshold)),
        )
        expected_mean = nearest.get("mean_per_image", expected_mean)
    try:
        expected_mean_f = (
            round(float(expected_mean), 4) if expected_mean is not None else None
        )
    except (TypeError, ValueError):
        expected_mean_f = None

    return {
        "expected_absence_rate": absence,
        "small_box_px": small_box_px,
        "score_gray_floor": gray_floor,
        "expected_mean_per_image": expected_mean_f,
        "probe_n": n,
        "probe_zero_rate": stats.get("zero_rate"),
    }


def _merge_review_calibrations(
    calibrations: list[dict[str, Any]],
) -> dict[str, Any]:
    """把多个类别的 probe 校准合成任务级复核校准。

    - 每图平均检出：各类之和；
    - 零检出率：各类都不存在时才零检出，按独立事件取 ``1-Π(1-a_i)``；
    - 小目标阈值：各类最小值（任一类出现小目标都应提示）；
    - 灰区下界：各类阈值不同，单一全局值会跨类误报，置空；
    - 其余字段无法有意义聚合，置空。
    """
    if not calibrations:
        return {}
    if len(calibrations) == 1:
        return calibrations[0]

    absences = [c.get("expected_absence_rate") for c in calibrations]
    absence = None
    if all(v is not None for v in absences):
        remain = 1.0
        for value in absences:
            remain *= max(0.0, 1.0 - float(value))
        absence = round(1.0 - remain, 4)

    means = [c.get("expected_mean_per_image") for c in calibrations]
    mean = (
        round(sum(float(v) for v in means), 4)
        if all(v is not None for v in means) else None
    )

    smalls = [c.get("small_box_px") for c in calibrations
              if c.get("small_box_px") is not None]
    small_box = round(min(float(v) for v in smalls), 2) if smalls else None

    probe_ns = [c.get("probe_n") for c in calibrations
                if c.get("probe_n") is not None]

    return {
        "expected_absence_rate": absence,
        "small_box_px": small_box,
        "score_gray_floor": None,
        "expected_mean_per_image": mean,
        "probe_n": int(min(probe_ns)) if probe_ns else None,
        "probe_zero_rate": None,
    }


def _slim_probe(stats: dict[str, Any]) -> dict[str, Any]:
    """去掉 per_image，避免 compare_tiling 的两次结果撑爆上下文。"""
    return {k: v for k, v in stats.items() if k != "per_image"}


def _parse_annotation(path: Path, width: int, height: int) -> list[dict[str, Any]]:
    """解析标注文件，统一成像素坐标的框列表。"""
    boxes: list[dict[str, Any]] = []
    suffix = path.suffix.lower()

    try:
        if suffix == ".txt":
            # YOLO：`cls cx cy w h`（归一化）或 `cls x1 y1 x2 y2 ...`（分割）
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                vals = [float(v) for v in parts[1:]]
                if len(vals) == 4:
                    cx, cy, w, h = vals
                    boxes.append({
                        "class_id": cls,
                        "bbox": [(cx - w / 2) * width, (cy - h / 2) * height,
                                 (cx + w / 2) * width, (cy + h / 2) * height],
                    })
                elif len(vals) >= 6:
                    xs = vals[0::2]
                    ys = vals[1::2]
                    boxes.append({
                        "class_id": cls,
                        "bbox": [min(xs) * width, min(ys) * height,
                                 max(xs) * width, max(ys) * height],
                        "polygon_points": len(xs),
                    })
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            boxes.extend(_parse_json_annotation(data, width, height))
        elif suffix == ".xml":
            from xml.etree import ElementTree as ET

            root = ET.parse(path).getroot()
            for obj in root.findall("object"):
                name = obj.findtext("name", "")
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                boxes.append({
                    "class_name": name,
                    "bbox": [float(bb.findtext("xmin", 0)), float(bb.findtext("ymin", 0)),
                             float(bb.findtext("xmax", 0)), float(bb.findtext("ymax", 0))],
                })
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"解析标注文件失败：{exc}") from exc

    return boxes


def _parse_json_annotation(data: Any, width: int, height: int) -> list[dict[str, Any]]:
    """COCO / LabelMe 两种 JSON 都认。"""
    boxes: list[dict[str, Any]] = []

    if isinstance(data, dict) and "shapes" in data:
        # LabelMe
        for sh in data["shapes"]:
            pts = sh.get("points") or []
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append({
                "class_name": sh.get("label", ""),
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "shape_type": sh.get("shape_type", "polygon"),
            })
        return boxes

    if isinstance(data, dict) and "annotations" in data:
        # COCO：类别 id -> 名字
        cats = {c["id"]: c.get("name", "") for c in data.get("categories", [])}
        for ann in data["annotations"]:
            b = ann.get("bbox")
            if not b:
                continue
            x, y, w, h = b
            boxes.append({
                "class_id": ann.get("category_id"),
                "class_name": cats.get(ann.get("category_id"), ""),
                "bbox": [x, y, x + w, y + h],
            })
        return boxes

    # 退一步：可能是我们自己导出的 annotation 数组
    if isinstance(data, list):
        for ann in data:
            b = ann.get("bbox")
            if b:
                boxes.append({"class_id": ann.get("class_id"), "bbox": list(b)})
    return boxes

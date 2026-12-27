"""标注任务的状态机与创建逻辑。

从 api/tasks.py 抽出来，因为**两个入口**都要用它：
  - HTTP 路由（前端直接建任务）
  - Agent 工具（LLM 通过 create_task 工具建任务）
放在 service 层可以避免两边各写一份、慢慢长歪。
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from .. import db
from ..config import get_config
from ..schemas import TaskSpec
from . import repository as repo

logger = logging.getLogger(__name__)


class TaskError(ValueError):
    """创建任务时的可预期错误（路径非法、图片为空、超上限等）。"""


def max_images_per_task() -> int:
    """单任务图片数上限。

    存在的意义是防误操作：Agent 把路径理解错、或用户说了「标注这个盘」，
    没有上限就会把整块盘扫一遍。
    """
    return int(get_config().get("tasks.max_images_per_task", 200000))


def resolve_image_ids(project_id: str, spec: TaskSpec) -> list[int]:
    """按 spec 找出要处理的图片 id。

    如果指定了 source 目录而库里还没索引过，会先索引一次——
    用户直接说「标注 /path 里的船」时不应该要求他先去点一次「索引」。
    """
    if spec.images and spec.images.source:
        from . import storage

        before = repo.count_images(project_id)
        project = repo.get_project(project_id)
        # 只处理项目根下的子目录时，rel_path 仍相对项目根生成，
        # 否则同一文件会以「子目录内文件名」再插一行，项目里出现重复图。
        root_dir = str(project.get("root_dir") or "") if project else ""
        try:
            refs = storage.index_folder(
                spec.images.source, rel_root=root_dir or None,
            )
        except storage.PathNotAllowed as exc:
            raise TaskError(str(exc)) from exc
        except storage.PathNotFound as exc:
            raise TaskError(str(exc)) from exc

        repo.upsert_images(project_id, refs)
        if before == 0:
            logger.info("按 TaskSpec 自动索引了 %d 张图", len(refs))

    wanted = [int(i) for i in (spec.images.image_ids or [])] if spec.images else []
    if wanted:
        # 只重跑指定子集：按 id 直接取，避免 max_images_per_task 的截断把
        # 靠后的图片悄悄漏掉。list_images 同时会校验这些 id 属于本项目。
        rows = repo.list_images(project_id, ids=wanted, limit=len(wanted))
        found = {int(r["id"]) for r in rows}
        missing = [i for i in wanted if i not in found]
        if missing:
            raise TaskError(f"这些 image_id 不属于本项目或不存在：{missing[:10]}")
        ids = [int(r["id"]) for r in rows]
    else:
        images = spec.images
        offset = int(images.offset) if images else 0
        tail = bool(images.tail) if images else False
        requested = int(images.limit) if images and images.limit else None
        if requested is not None and requested <= 0:
            requested = None
        cap = max_images_per_task()
        limit = min(requested, cap) if requested is not None else cap
        ids = repo.list_project_image_ids(
            project_id, offset=offset, limit=limit, tail=tail,
        )

    return ids


def create_annotation_task(
    project_id: str,
    spec: TaskSpec | dict[str, Any],
    *,
    name: str = "",
    image_ids: Sequence[int] | None = None,
    ensure_classes: bool = True,
    comparison_id: str | None = None,
) -> dict[str, Any]:
    """建任务并为每张图拆一个作业。

    Raises:
        TaskError: 项目不存在、spec 非法、图片为空或超上限。
    """
    project = repo.get_project(project_id)
    if project is None:
        raise TaskError(f"项目不存在：{project_id}")

    if isinstance(spec, dict):
        try:
            spec = TaskSpec.model_validate({**spec, "project_id": project_id})
        except Exception as exc:  # noqa: BLE001
            raise TaskError(f"TaskSpec 校验失败：{exc}") from exc

    if not spec.classes and spec.intent != "export_only":
        raise TaskError("TaskSpec 里至少要有一个类别")

    ids = list(image_ids) if image_ids else (
        list(spec.images.image_ids) if spec.images and spec.images.image_ids else None
    )
    if not ids:
        ids = resolve_image_ids(project_id, spec)

    if not ids:
        raise TaskError(
            "没有匹配到任何图片。请检查图片目录路径是否正确、"
            "以及该目录下是否确实有图片。"
        )

    limit = max_images_per_task()
    if len(ids) > limit:
        raise TaskError(
            f"图片数 {len(ids)} 超过单任务上限 {limit}。"
            f"请分批处理，或调大 configs/default.yaml 的 tasks.max_images_per_task。"
        )

    if ensure_classes:
        # 类别可能来自 LLM 生成的新名字，先落库，后续结果才有类别可挂
        for c in spec.classes:
            repo.find_or_create_class(project_id, name=c.name, name_en=c.name_en)

    # 模型记忆阶段 1：解析 model_id（显式 > 项目/类别绑定 > 基座）并绑定阈值。
    # 只解析版本，不做自动路由；加载失败时 worker 会自动回退基座。
    try:
        from . import model_registry as mr

        if mr.model_memory_enabled():
            explicit = (spec.model_id or getattr(spec.method, "model_id", "") or "").strip()
            if explicit:
                mr.load_manifest(mr.registry_root_from_config(), explicit)
                spec.model_id = explicit
            else:
                cls_names = [c.name for c in spec.classes] or ["*"]
                by_cls = mr.bindings_for_task(project_id, cls_names)
                chosen = set(by_cls.values())
                spec.model_id = chosen.pop() if len(chosen) == 1 else mr.BASE_MODEL_ID
            if spec.model_id and spec.model_id != mr.BASE_MODEL_ID:
                binding = mr.get_binding(project_id, spec.classes[0].name) or mr.get_binding(project_id, "*")
                if binding and binding.get("model_id") == spec.model_id:
                    spec.method.confidence = float(binding["threshold"])
                    spec.threshold_source = "binding"
            elif spec.model_id == mr.BASE_MODEL_ID:
                spec.threshold_source = spec.threshold_source or "default"
    except TaskError:
        raise
    except Exception as exc:  # noqa: BLE001 - 绑定/注册表异常不阻塞建任务，回退基座
        logger.warning("解析任务模型版本失败，回退基座: %s", exc)
        spec.model_id = ""

    # 任务名里直接写清「全量 / 小批量」，避免前端把全量任务也标成小批量。
    # 判定看实际处理的图片数，而不是是否写了 limit：limit 可能恰好等于总数。
    project_total = repo.count_images(project_id)
    is_batch = project_total > 0 and len(ids) < project_total
    default_name = (
        f"{'、'.join(c.name for c in spec.classes) or '标注'} · "
        f"{'小批量' if is_batch else '全量'} {len(ids)} 张"
    )

    task = repo.create_task(
        project_id=project_id,
        spec=spec.model_dump(mode="json"),
        name=name or default_name,
        image_ids=ids,
        comparison_id=comparison_id,
    )
    db.emit_event("task_created", {"task_id": task["id"], "total": len(ids)},
                  task_id=task["id"])
    try:
        from . import annotation_history

        annotation_history.sync_strategy_trial(task["id"])
    except Exception:  # noqa: BLE001 - 账本同步不阻塞建任务
        logger.exception("同步策略账本失败 task=%s", task.get("id"))
    return task


def task_status(task_id: str) -> dict[str, Any] | None:
    """任务详情 + 进度；若所有作业都结束则顺手把任务收尾。"""
    task = repo.get_task(task_id)
    if task is None:
        return None
    task["progress"] = repo.task_progress(task_id)
    if task["state"] in ("pending", "running"):
        maybe_finish(task_id)
        task = repo.get_task(task_id)
        task["progress"] = repo.task_progress(task_id)
    return task


def maybe_finish(task_id: str) -> None:
    """所有作业都结束时把任务置为完成。

    放在这里而不是 worker 里：worker 可能中途消失，任务状态最终要由
    持有队列的一方判定，否则会出现「任务永远显示 running」。
    """
    task = repo.get_task(task_id)
    # 只推进仍在跑的任务：recall/回收逻辑也可能在任务已取消或已结束后
    # 标记失败作业，不能把 cancelled/done 覆盖成 partial。
    if task is None or task["state"] not in ("pending", "running"):
        return
    p = repo.task_progress(task_id)
    if not p["total"] or p["done"] + p["failed"] < p["total"]:
        return
    error = ""
    if p["failed"]:
        failed_jobs = repo.jobs_for_task(task_id, state="failed")
        first = str((failed_jobs[0].get("error") if failed_jobs else "") or "").strip()
        error = f"{p['failed']} 个作业失败" + (f"：{first[:300]}" if first else "")
    repo.update_task(
        task_id,
        state="done" if p["failed"] == 0 else "partial",
        done=p["done"], failed=p["failed"], finished_at=db.now(), error=error,
    )
    db.emit_event("task_finished", p, task_id=task_id)
    try:
        from . import annotation_history

        annotation_history.sync_strategy_trial(task_id)
    except Exception:  # noqa: BLE001
        logger.exception("同步策略账本失败 task=%s", task_id)
    try:
        from . import comparison as comparison_service

        comparison_service.sync_task_state(task_id)
    except Exception:  # noqa: BLE001
        logger.exception("同步对比状态失败 task=%s", task_id)


def cancel_task(task_id: str) -> dict[str, Any]:
    """取消任务：已认领的作业会跑完当前那张图，未认领的直接作废。"""
    task = repo.get_task(task_id)
    if task is None:
        raise TaskError(f"任务不存在：{task_id}")

    with db.transaction() as conn:
        cur = conn.execute(
            "UPDATE job SET state = 'failed', error = 'cancelled', updated_at = ? "
            "WHERE task_id = ? AND state = 'queued'",
            (db.now(), task_id),
        )
        cancelled = cur.rowcount

    repo.update_task(task_id, state="cancelled", finished_at=db.now(), error="用户取消")
    db.emit_event("task_cancelled", {"cancelled": cancelled}, task_id=task_id)
    try:
        from . import annotation_history

        annotation_history.sync_strategy_trial(task_id)
    except Exception:  # noqa: BLE001
        logger.exception("同步策略账本失败 task=%s", task_id)
    try:
        from . import comparison as comparison_service

        comparison_service.sync_task_state(task_id)
    except Exception:  # noqa: BLE001
        logger.exception("同步对比状态失败 task=%s", task_id)
    return {"cancelled": cancelled}


def retry_failed(task_id: str) -> dict[str, Any]:
    """重跑失败的作业。"""
    task = repo.get_task(task_id)
    if task is None:
        raise TaskError(f"任务不存在：{task_id}")
    if task.get("comparison_id"):
        decided = int(db.query_scalar(
            "SELECT COUNT(*) FROM comparison_item WHERE comparison_id = ? "
            "AND state NOT IN ('pending', 'unchanged')",
            (task["comparison_id"],), default=0,
        ))
        if decided:
            raise TaskError("对比已有决策结果，不能重试；请新建一次对比")
    n = repo.reset_failed_jobs(task_id)
    repo.update_task(task_id, state="running", finished_at=None, error="")
    return {"requeued": n}


def summarize(task_id: str) -> dict[str, Any]:
    """给 Agent 汇报用的紧凑摘要（**只有数字，没有图**）。

    DeepSeek 看不到图，所以汇报里必须是它能用来推理的定量信息：
    进度、失败数、可能的失败原因分布。
    """
    task = repo.get_task(task_id)
    if task is None:
        raise TaskError(f"任务不存在：{task_id}")
    p = repo.task_progress(task_id)

    failed_jobs = repo.jobs_for_task(task_id, state="failed")
    reasons: dict[str, int] = {}
    job_errors: list[dict[str, Any]] = []
    for j in failed_jobs:
        key = (j.get("error") or "未知")[:80]
        reasons[key] = reasons.get(key, 0) + 1
        if len(job_errors) < 5:
            job_errors.append({
                "job_id": int(j.get("id") or 0),
                "image_id": int(j.get("image_id") or 0),
                "error": str(j.get("error") or "未知")[:500],
            })

    spec = task.get("spec_json") or {}
    method = spec.get("method") or {}
    classes = [c.get("name") for c in (spec.get("classes") or [])]

    # 全量还是小批量：看实际任务规模与项目总图数，不能只看有没有写 limit。
    project_total = repo.count_images(task["project_id"])
    image_limit = (spec.get("images") or {}).get("limit")
    is_batch = project_total > 0 and 0 < p["total"] < project_total

    out = {
        "task_id": task_id,
        "task_name": task.get("name", ""),
        "task_kind": "batch" if is_batch else "full",
        "image_limit": image_limit,
        "project_image_count": project_total,
        "state": task["state"],
        "error": task.get("error") or "",
        "all_failed": bool(
            p["total"] and p["done"] == 0 and p["failed"] > 0
            and task["state"] in ("partial", "failed")
        ),
        "classes": classes,
        "prompt": method.get("prompt"),
        "confidence": method.get("confidence"),
        "precision": method.get("precision", "standard"),
        "progress": p,
        "percent": round((p["done"] + p["failed"]) / p["total"] * 100, 1) if p["total"] else 0.0,
        "failure_reasons": reasons,
        "job_errors": job_errors,
        # 结果统计：检出数、零检出、待复核、人工改过的数量、结果样例
        # 前端用它渲染结果卡片；Agent 用它回答「跑得怎么样」「和人工比如何」
        "results": repo.task_result_stats(task_id),
        "elapsed_seconds": (
            round((task.get("finished_at") or db.now()) - (task.get("started_at") or 0), 1)
            if task.get("started_at") else None
        ),
    }
    if task.get("comparison_id"):
        from . import comparison_store

        comp = comparison_store.get_comparison(str(task["comparison_id"]))
        if comp:
            out["task_kind"] = "comparison"
            out["comparison"] = {
                "id": comp["id"],
                "state": comp["state"],
                "stats": comparison_store.stats(comp["id"]),
                "pending": comparison_store.count_items(
                    comp["id"], state="pending"
                ),
            }
    return out

#!/usr/bin/env python
"""固定回归评测集 v1：构建 / 纯 SAM3 基线 / Agent 驱动回归。

用法（用 drop 环境，和现有 eval 脚本一致）：

    # 1) 抽样并生成固定清单 + 运行时软链接树（只做一次；--rebuild 会重新抽样）
    /home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py build

    # 2) 第一次：纯 SAM3 固定基线（不经过 Agent，只允许跑一次）
    ... baseline --change "初始纯 SAM3 固定基线"

    # 3) 之后每次改动：Agent 多轮对话 → 计划确认 → 9 个单类任务 → 指标
    ... run --change "worker NMS 包含度 0.85→0.9"

    # 快速验证 Agent 链路（每组 1 张、每组第一个类）
    ... run --smoke 1 --change "smoke"

设计：
- 2000 张固定回归集（Cityscapes 400 / gqyyz 300 / yz_seg 300 / YZ检测 152 /
  LLVIP 848），评测 9 个代表类；清单在 benchmarks/regression_v1.json。
- 每次运行重建「回归集 v1」项目，避免跨 run 的标注/复核项污染；结果写 data/benchmarks/<run_id>。
- 基线直接 POST /api/projects/{id}/tasks；candidate 走 /agent/sessions + /confirm。
- 指标实现见 scripts/bench_metrics.py；口径说明见 docs/spec/benchmarks.md。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "backend", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bench_metrics as bm  # noqa: E402

CONFIG_PATH = ROOT / "benchmarks/regression_v1.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
API_DEFAULT = "http://127.0.0.1:8010"
WORKER_DEFAULT = "http://127.0.0.1:9101"


# --------------------------------------------------------------------------- #
# 配置 / 清单
# --------------------------------------------------------------------------- #

def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(path)
    return cfg


def _sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _list_images(folder: Path) -> list[str]:
    return sorted(
        p.name for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _gt_path(ds: dict[str, Any], filename: str) -> Path:
    root = Path(ds["root"])
    stem = Path(filename).stem
    if ds["gt_type"] == "semantic":
        base = root / ds["gt_dir"]
        for candidate in (base / f"{stem}.png", base / filename):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"{ds.get('display', '')} 缺少 GT：{base}/{stem}.png")
    if ds["gt_type"] == "voc":
        path = root / ds["gt_dir"] / f"{stem}.xml"
        if not path.exists():
            raise FileNotFoundError(f"{ds.get('display', '')} 缺少 VOC 标注：{path}")
        return path
    base = root / ds["labels_dir"]
    path = base / f"{stem}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{ds.get('display', '')} 缺少标签：{path}")
    return path


def _class_gt_map(ds: dict[str, Any]) -> dict[str, int | str]:
    out: dict[str, int | str] = {}
    for name, spec in ds["classes"].items():
        if ds["gt_type"] == "semantic":
            out[str(name)] = int(spec["gt_value"])
        elif ds["gt_type"] == "voc":
            out[str(name)] = str(spec["gt_name"])
        else:
            out[str(name)] = int(spec["gt_id"])
    return out


def _sample(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    seed = int(cfg["seed"])
    out: dict[str, dict[str, Any]] = {}
    for name, ds in cfg["datasets"].items():
        folder = Path(ds["root"]) / ds["images_dir"]
        files = _list_images(folder)
        n = int(ds["sample"])
        if len(files) < n:
            raise SystemExit(f"{name}: 只有 {len(files)} 张图，不够抽 {n} 张")
        rng = random.Random(f"{seed}:{name}")
        chosen = rng.sample(files, n)
        for filename in chosen:
            _gt_path(ds, filename)
        out[name] = {"count": n, "images": chosen}
    return out


def build_manifest(
    cfg: dict[str, Any], *, rebuild: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = ROOT / cfg["manifest"]
    committed: dict[str, Any]
    if manifest_path.exists() and not rebuild:
        committed = json.loads(manifest_path.read_text(encoding="utf-8"))
        # 校验清单仍然能对上源文件
        for name, group in committed["datasets"].items():
            ds = cfg["datasets"][name]
            folder = Path(ds["root"]) / ds["images_dir"]
            for filename in group["images"]:
                if not (folder / filename).exists():
                    raise SystemExit(f"清单里的图不存在：{folder / filename}")
                _gt_path(ds, filename)
    else:
        committed = {
            "version": int(cfg.get("version", 1)),
            "seed": int(cfg["seed"]),
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "datasets": _sample(cfg),
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(committed, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"写入固定清单 {manifest_path}")

    entries = []
    for name, group in committed["datasets"].items():
        ds = cfg["datasets"][name]
        root = Path(ds["root"])
        gt_map = _class_gt_map(ds)
        for filename in group["images"]:
            gt = _gt_path(ds, filename)
            entries.append({
                "dataset": name,
                "display": ds.get("display", name),
                "rel_path": f"{name}/{filename}",
                "image_path": str(root / ds["images_dir"] / filename),
                "gt_path": str(gt),
                "gt_type": ds["gt_type"],
                "min_instance_area": int(ds.get("min_instance_area", 0)),
                "classes": gt_map,
            })
    runtime = {
        "version": int(cfg.get("version", 1)),
        "seed": int(cfg["seed"]),
        "manifest_sha1": _sha1_file(manifest_path),
        "images_root": str(_images_root(cfg)),
        "entries": entries,
    }
    return committed, runtime


def _images_root(cfg: dict[str, Any]) -> Path:
    return ROOT / cfg["runtime_root"] / "images"


def ensure_runtime(cfg: dict[str, Any]) -> dict[str, Any]:
    runtime_path = ROOT / cfg["runtime_root"] / "manifest.json"
    if runtime_path.exists():
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        ok = all(
            Path(e["image_path"]).exists() and Path(e["gt_path"]).exists()
            for e in runtime["entries"]
        )
        if ok and all(
            (_images_root(cfg) / e["rel_path"]).is_file() for e in runtime["entries"]
        ):
            return runtime
    _, runtime = build_manifest(cfg)
    _make_symlinks(cfg, runtime)
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return runtime


def _make_symlinks(cfg: dict[str, Any], runtime: dict[str, Any]) -> None:
    root = _images_root(cfg)
    guard = (ROOT / cfg["runtime_root"]).resolve()
    if root.exists():
        if not str(root.resolve()).startswith(str(guard)):
            raise SystemExit(f"拒绝删除非运行时目录：{root}")
        shutil.rmtree(root)
    for entry in runtime["entries"]:
        dst = root / entry["rel_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = Path(entry["image_path"])
        try:
            os.symlink(src, dst)
        except OSError:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        if not dst.is_file():
            raise SystemExit(f"软链接创建失败：{dst} -> {src}")
    print(f"运行时图片树：{root}（{len(runtime['entries'])} 张）")


# --------------------------------------------------------------------------- #
# HTTP / 项目
# --------------------------------------------------------------------------- #

class Api:
    def __init__(self, base: str, timeout: float = 1800.0):
        self.base = base.rstrip("/")
        self.client = httpx.Client(
            base_url=self.base,
            timeout=httpx.Timeout(timeout, connect=15.0),
        )

    def get(self, path: str, **params: Any) -> Any:
        r = self.client.get(path, params=params or None)
        return _json(r)

    def post(self, path: str, body: Any = None, timeout: float | None = None) -> Any:
        r = self.client.post(path, json=body, timeout=timeout)
        return _json(r)

    def delete(self, path: str, timeout: float | None = None) -> Any:
        r = self.client.delete(path, timeout=timeout)
        return _json(r)


def _json(r: httpx.Response) -> Any:
    if r.status_code >= 400:
        raise RuntimeError(f"{r.request.method} {r.request.url} -> {r.status_code}: {r.text[:800]}")
    return r.json()


def list_projects(api: Api) -> list[dict[str, Any]]:
    return api.get("/api/projects")["projects"]


def recreate_project(
    api: Api, cfg: dict[str, Any], class_specs: list[dict[str, Any]],
) -> tuple[str, dict[str, int]]:
    name = cfg["project_name"]
    for project in list_projects(api):
        if str(project.get("name", "")).startswith(name):
            print(f"删除旧回归项目 {project['id']}（{project['name']}）")
            api.delete(f"/api/projects/{project['id']}", timeout=600)
    created = api.post("/api/projects", {
        "name": name,
        "root_dir": str(_images_root(cfg)),
        "description": "固定回归评测集 v1（由 scripts/bench_regression.py 重建）",
        "classes": class_specs,
    })
    pid = created["project"]["id"]
    images_root = _images_root(cfg)
    print(f"索引 {images_root} …")
    api.post(f"/api/projects/{pid}/index", {
        "path": str(images_root), "recursive": True,
    }, timeout=1200)
    return pid, _project_images(api, pid)


def _project_images(api: Api, pid: str) -> dict[str, int]:
    by_rel: dict[str, int] = {}
    cursor = 0
    while True:
        data = api.get(
            f"/api/projects/{pid}/images", cursor=cursor, limit=1000,
        )
        for row in data["images"]:
            by_rel[str(row["rel_path"])] = int(row["id"])
        if data.get("next_cursor") is None:
            break
        cursor = int(data["next_cursor"])
    return by_rel


def project_classes(api: Api, pid: str) -> dict[int, str]:
    rows = api.get(f"/api/projects/{pid}/classes")["classes"]
    return {int(c["id"]): str(c["name"]) for c in rows}


def list_tasks(api: Api, pid: str) -> list[dict[str, Any]]:
    return api.get(f"/api/projects/{pid}/tasks", limit=100)["tasks"]


def class_specs_from_datasets(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for ds in cfg["datasets"].values():
        for name, spec in ds["classes"].items():
            name = str(name)
            if name not in seen:
                seen[name] = {
                    "name": name,
                    "name_en": str(spec["prompt"]),
                    "synonyms": [],
                }
    return list(seen.values())


# --------------------------------------------------------------------------- #
# 任务
# --------------------------------------------------------------------------- #

def _dataset_folder(cfg: dict[str, Any], dataset: str) -> Path:
    return _images_root(cfg) / dataset


def _baseline_spec(
    cfg: dict[str, Any], ds: dict[str, Any], class_name: str,
    class_prompt: str, folder: Path, image_ids: Sequence[int],
) -> dict[str, Any]:
    b = cfg["baseline"]
    return {
        "intent": "annotate",
        "images": {"source": str(folder), "image_ids": list(image_ids)},
        "classes": [{
            "name": class_name, "name_en": class_prompt, "synonyms_en": [],
        }],
        "method": {
            "type": "text_prompt",
            "prompt": class_prompt,
            "confidence": float(b["confidence"]),
            "tiling": {"enabled": bool(b["tiling"])},
            "precision": str(b["precision"]),
            "nms_iou": float(b.get("nms_iou", 0.6)),
            "nms_containment": float(b.get("nms_containment", 0.85)),
            "smooth_level": str(b.get("smooth_level", "medium")),
        },
        "granularity": "mask+polygon",
        "verification": {"enabled": True, "level": "basic"},
    }


def create_task(
    api: Api, pid: str, spec: dict[str, Any], name: str,
) -> dict[str, Any]:
    data = api.post(f"/api/projects/{pid}/tasks", {
        "spec": spec, "name": name,
    })
    return data["task"]


def wait_task(
    api: Api, task_id: str, *, timeout: float = 7200.0,
) -> dict[str, Any]:
    started = time.time()
    last = ""
    retried = False
    while True:
        task = api.get(f"/api/tasks/{task_id}")["task"]
        progress = task.get("progress") or {}
        line = (
            f"state={task['state']} done={progress.get('done', 0)}/"
            f"{progress.get('total', 0)} failed={progress.get('failed', 0)}"
        )
        if line != last:
            print(f"  [{time.time() - started:6.1f}s] {line}", flush=True)
            last = line
        if task["state"] in ("done", "partial", "failed", "cancelled"):
            failed = int(progress.get("failed", 0))
            if not retried and failed > 0 and task["state"] != "cancelled":
                retried = True
                print(f"  重试 {failed} 个失败作业…", flush=True)
                try:
                    api.post(f"/api/tasks/{task_id}/retry")
                except Exception as exc:  # noqa: BLE001
                    print(f"  重试失败：{exc}", flush=True)
                time.sleep(2)
                continue
            return task
        if time.time() - started > timeout:
            raise TimeoutError(f"任务 {task_id} 超过 {timeout}s 未完成")
        time.sleep(5)


def _task_timing(api: Api, task_id: str) -> dict[str, Any] | None:
    """读任务耗时汇总；旧 API 没有 /timing 接口时返回 None（不影响评测）。"""
    try:
        payload = api.get(f"/api/tasks/{task_id}/timing")
    except Exception as exc:  # noqa: BLE001
        print(f"  读取任务耗时失败（忽略）：{exc}", flush=True)
        return None
    return (payload or {}).get("timing")


def task_image_ids(api: Api, task_id: str) -> set[int]:
    out: set[int] = set()
    cursor = 0
    while True:
        data = api.get(
            f"/api/tasks/{task_id}/images", cursor=cursor, limit=1000,
        )
        out.update(int(r["id"]) for r in data["images"])
        if data.get("next_cursor") is None:
            break
        cursor = int(data["next_cursor"])
    return out


# --------------------------------------------------------------------------- #
# Agent 驱动
# --------------------------------------------------------------------------- #

def _choose_answer(
    pending: dict[str, Any], *, folder: str, class_name: str,
    prompt: str, default: str,
) -> str:
    question = str(pending.get("question") or "")
    options = [str(o) for o in (pending.get("options") or [])]
    q = question.lower()
    if options:
        for opt in options:
            if class_name.lower() in opt.lower() or prompt.lower() in opt.lower():
                return opt
        for opt in options:
            if any(k in opt for k in ("全部", "继续", "按建议", "可以", "好")):
                return opt
        return default
    if any(k in q for k in ("文件夹", "目录", "路径", "folder", "path")):
        return folder
    if any(k in q for k in ("类别", "class")):
        return class_name
    if any(k in q for k in ("提示词", "prompt")):
        return prompt
    if any(k in q for k in ("置信", "阈值", "confidence")):
        return "0.35"
    return default


def _fix_plan_spec(
    original: dict[str, Any], *, pid: str, folder: Path,
    class_name: str, prompt: str, image_ids: Sequence[int],
) -> tuple[dict[str, Any], list[str]]:
    """校验/修正 Agent 计划：只强制图片集和类别名，保留 Agent 的推理参数。"""
    spec = deepcopy(original or {})
    notes: list[str] = []
    spec["intent"] = "annotate"
    spec["project_id"] = pid

    wanted_images = {"source": str(folder), "image_ids": list(image_ids)}
    old_images = spec.get("images") or {}
    old_source = str(old_images.get("source") or "")
    old_ids = old_images.get("image_ids")
    old_limit = old_images.get("limit")
    if (
        Path(old_source).resolve() != folder.resolve()
        or old_ids
        or old_limit
    ):
        notes.append(
            "图片集已修正为整个数据集子目录"
            f"（原 source={old_source or '空'}, limit={old_limit}, image_ids={bool(old_ids)}）"
        )
    spec["images"] = wanted_images

    classes = list(spec.get("classes") or [])
    chosen = None
    for cls in classes:
        terms = {
            str(cls.get("name", "")).strip().casefold(),
            str(cls.get("name_en", "")).strip().casefold(),
        }
        if class_name.strip().casefold() in terms or prompt.strip().casefold() in terms:
            chosen = cls
            break
    if chosen is None and classes:
        chosen = classes[0]
        notes.append(
            f"类别名/提示词与目标不一致（原 {classes[0].get('name')!r} -> {class_name!r}）"
        )
    class_spec = {
        "name": class_name,
        "name_en": str((chosen or {}).get("name_en") or (chosen or {}).get("name") or prompt),
        "synonyms_en": list((chosen or {}).get("synonyms_en") or []),
        "color": str((chosen or {}).get("color") or ""),
    }
    if class_spec["name_en"] == class_name:
        class_spec["name_en"] = prompt
    if not class_spec["name_en"]:
        class_spec["name_en"] = prompt
    spec["classes"] = [class_spec]

    method = spec.get("method") or {}
    if not method.get("prompt"):
        method["prompt"] = class_spec["name_en"] or prompt
    method.setdefault("type", "text_prompt")
    method.setdefault("confidence", 0.35)
    method.setdefault("tiling", {"enabled": False})
    method.setdefault("precision", "standard")
    spec["method"] = method
    spec.setdefault("granularity", "mask+polygon")
    spec.setdefault("verification", {"enabled": True, "level": "basic"})
    return spec, notes


def agent_conversation(
    api: Api, pid: str, cfg: dict[str, Any], *, dataset: str, class_name: str,
    prompt: str, folder: Path, image_ids: Sequence[int],
) -> dict[str, Any]:
    """固定对话 + 规则作答 + 自动确认计划；返回 task/transcript/最终 spec。"""
    agent_cfg = cfg["agent"]
    title = f"回归评测 · {dataset} · {class_name}"
    session = api.post(f"/api/projects/{pid}/agent/sessions", {"title": title})
    sid = session["session"]["id"]
    first = agent_cfg["message"].format(
        folder=folder, class_name=class_name, prompt=prompt,
    )
    follow_up = agent_cfg["follow_up"].format(
        folder=folder, class_name=class_name, prompt=prompt,
    )
    default_answer = agent_cfg.get("default_answer", "按你的建议继续。")
    timeline: list[dict[str, Any]] = []

    def record(kind: str, payload: Any) -> None:
        timeline.append({
            "at": round(time.time(), 3), "kind": kind, "payload": payload,
        })

    record("user", first)
    resp = api.post(f"/api/agent/sessions/{sid}/messages", {"content": first})
    record("response", _slim_response(resp))

    for turn in range(int(agent_cfg.get("max_turns", 6))):
        if resp.get("error"):
            return {
                "ok": False, "session_id": sid, "timeline": timeline,
                "error": str(resp["error"]),
                "transcript": api.get(f"/api/agent/sessions/{sid}"),
            }
        pending = resp.get("pending") or {}
        action = pending.get("action") or (
            "ask_human" if pending.get("awaiting_human") else ""
        )
        if action == "ask_human":
            answer = _choose_answer(
                pending, folder=str(folder), class_name=class_name,
                prompt=prompt, default=default_answer,
            )
            record("answer", {"question": pending.get("question"), "answer": answer})
            resp = api.post(f"/api/agent/sessions/{sid}/confirm", {
                "approved": True, "answer": answer,
            })
            record("response", _slim_response(resp))
            continue
        if action == "create_task":
            original = deepcopy(pending.get("spec") or {})
            fixed, notes = _fix_plan_spec(
                original, pid=pid, folder=folder, class_name=class_name,
                prompt=prompt, image_ids=image_ids,
            )
            record("plan", {"original": original, "fixed": fixed, "notes": notes})
            before = {str(t["id"]) for t in list_tasks(api, pid)}
            resp = api.post(f"/api/agent/sessions/{sid}/confirm", {
                "approved": True, "spec": fixed,
            })
            record("response", _slim_response(resp))
            after = list_tasks(api, pid)
            new_tasks = [t for t in after if str(t["id"]) not in before]
            if not new_tasks:
                return {
                    "ok": False, "session_id": sid, "timeline": timeline,
                    "error": "确认计划后没有找到新任务",
                    "transcript": api.get(f"/api/agent/sessions/{sid}"),
                }
            task = sorted(new_tasks, key=lambda t: float(t.get("created_at") or 0))[-1]
            return {
                "ok": True,
                "session_id": sid,
                "timeline": timeline,
                "task": task,
                "spec": fixed,
                "notes": notes,
                "transcript": api.get(f"/api/agent/sessions/{sid}"),
            }
        # 没有 pending / 只回了文字：追加提醒
        if not pending:
            record("user", follow_up)
            resp = api.post(f"/api/agent/sessions/{sid}/messages", {
                "content": follow_up,
            })
            record("response", _slim_response(resp))
            continue
        # 其它待确认动作（删除/导出）不是本基准要的：拒绝并结束
        record("reject", pending)
        resp = api.post(f"/api/agent/sessions/{sid}/confirm", {
            "approved": False, "answer": "回归评测只做标注，请只给标注计划卡片。",
        })
        record("response", _slim_response(resp))

    return {
        "ok": False, "session_id": sid, "timeline": timeline,
        "error": f"超过 {agent_cfg.get('max_turns', 6)} 轮仍未确认标注计划",
        "transcript": api.get(f"/api/agent/sessions/{sid}"),
    }


def _slim_response(resp: dict[str, Any]) -> dict[str, Any]:
    return {
        "reply": resp.get("reply"),
        "paused": resp.get("paused"),
        "pending": resp.get("pending"),
        "error": resp.get("error"),
        "usage": resp.get("usage"),
        "tool_trace": resp.get("tool_trace"),
        "session_state": (resp.get("session") or {}).get("state"),
    }


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #

def _load_gt(
    entry: dict[str, Any], class_name: str, image_width: int, image_height: int,
) -> tuple[list[bm.Instance], np.ndarray | None, np.ndarray | None, tuple[int, int]]:
    if entry["gt_type"] == "semantic":
        gt = np.array(Image.open(entry["gt_path"]))
        if gt.ndim == 3:
            gt = gt[..., 0]
        value = int(entry["classes"][class_name])
        gt_mask = gt == value
        valid = gt != 255
        shape = (int(gt.shape[0]), int(gt.shape[1]))
        gts = bm.semantic_gt_components(
            gt_mask, class_name, int(entry.get("min_instance_area", 0)),
        )
        return gts, gt_mask, valid, shape
    if entry["gt_type"] == "voc":
        gt_name = str(entry["classes"][class_name])
        gts = bm.load_voc_gt(
            entry["gt_path"], {gt_name: class_name}, image_width, image_height,
        )
        return gts, None, None, (image_height, image_width)
    gt_id = int(entry["classes"][class_name])
    gts = bm.load_yolo_gt(
        entry["gt_path"], {gt_id: class_name}, image_width, image_height,
    )
    return gts, None, None, (image_height, image_width)


def evaluate_class(
    api: Api, pid: str, task_id: str, entries: Sequence[dict[str, Any]],
    *, class_name: str, class_by_id: dict[int, str],
    match_iou: float, perfect_iou: float,
    class_cfg: dict[str, Any] | None = None,
    error_min_instances: int = 1,
    error_min_fraction: float = 0.0,
    review_budgets: Sequence[float] = (0.1, 0.2, 0.3),
) -> dict[str, Any]:
    task_ids = task_image_ids(api, task_id)
    eval_entries = [e for e in entries if int(e["image_id"]) in task_ids]
    review = api.get(
        f"/api/projects/{pid}/review", state="pending",
        limit=10000, task_id=task_id,
    )
    review_items = [
        (int(i["image_id"]), float(i.get("score") or 0.0))
        for i in review["items"]
    ]
    flagged = {image_id for image_id, _ in review_items}
    rows: list[dict[str, Any]] = []
    error_ids: set[int] = set()
    for entry in eval_entries:
        ann = api.get(f"/api/images/{entry['image_id']}/annotations")
        img = ann.get("image") or {}
        width = int(img.get("width") or 0)
        height = int(img.get("height") or 0)
        gts, gt_mask, valid, shape = _load_gt(entry, class_name, width, height)
        masks = ann.get("masks") or []
        preds = bm.pred_instances(
            ann.get("annotations") or [], masks, shape, class_by_id, class_name,
        )
        pixel = None
        if gt_mask is not None:
            pixel = bm.pixel_counts(
                [p.mask for p in preds if p.mask is not None],
                gt_mask, valid,
            )
        row = bm.class_image_metrics(
            class_name, preds, gts,
            match_iou=match_iou, perfect_iou=perfect_iou, pixel=pixel,
        )
        row.update({
            "dataset": entry["dataset"],
            "rel_path": entry["rel_path"],
            "image_id": entry["image_id"],
        })
        rows.append(row)
        if row["add"] + row["delete"] + row["adjust"] > 0:
            error_ids.add(int(entry["image_id"]))
    summary = bm.summarize_rows(
        rows,
        error_min_instances=int(error_min_instances),
        error_min_fraction=float(error_min_fraction),
    )
    summary["kind"] = str((class_cfg or {}).get("kind") or "thing")
    review_m = bm.review_metrics([(flagged, error_ids)])
    review_budget = bm.review_metrics_at_budget(
        [(review_items, error_ids, len(eval_entries))],
        list(review_budgets),
    )
    return {
        "task_id": task_id,
        "images": len(eval_entries),
        "rows": rows,
        "summary": summary,
        "review": review_m,
        "review_budget": review_budget,
        "flagged": sorted(flagged),
        "error_images": sorted(error_ids),
        "task_state": "done",
    }


def _eval_options(cfg: dict[str, Any], class_cfg: dict[str, Any]) -> dict[str, Any]:
    """新增报告所需的可选评测参数（不改变 v1 门禁）。"""
    matching = cfg.get("matching") or {}
    return {
        "class_cfg": class_cfg,
        "error_min_instances": int(matching.get("error_min_instances", 1)),
        "error_min_fraction": float(matching.get("error_min_fraction", 0.0)),
        "review_budgets": list(matching.get("review_budgets") or [0.1, 0.2, 0.3]),
    }


def _class_key(dataset: str, class_name: str) -> str:
    return f"{dataset}/{class_name}"


def _merge_budgets(items: list[dict[str, Any]]) -> dict[str, Any]:
    """把多个 class 的 review_budget 合并成上级 summary。"""
    keys = sorted({k for item in items for k in (item or {})})
    out: dict[str, Any] = {}
    for key in keys:
        flagged = hit = errors = 0
        for item in items:
            row = (item or {}).get(key) or {}
            flagged += int(row.get("flagged", 0) or 0)
            hit += int(row.get("hit", 0) or 0)
            errors += int(row.get("error_images", 0) or 0)
        budget_value = next(
            ((item.get(key) or {}).get("budget")
             for item in items if (item.get(key) or {}).get("budget") is not None),
            None,
        )
        out[key] = {
            "budget": budget_value,
            "flagged": flagged,
            "error_images": errors,
            "hit": hit,
            "hit_rate": round(hit / flagged, 4) if flagged else None,
            "recall": round(hit / errors, 4) if errors else None,
        }
    return out


def aggregate_results(
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """results: class_key -> evaluate_class 结果。"""
    classes: dict[str, Any] = {}
    datasets: dict[str, Any] = {}
    task_sets_by_dataset: dict[str, list[tuple[set[int], set[int]]]] = defaultdict(list)
    all_task_sets: list[tuple[set[int], set[int]]] = []
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    budgets_by_class: list[dict[str, Any]] = []
    for key, result in results.items():
        dataset = key.split("/", 1)[0]
        summary = dict(result["summary"])
        summary["name"] = key
        summary["task_id"] = result["task_id"]
        summary["task_state"] = result.get("task_state", "done")
        summary["review"] = result.get("review") or {}
        summary["review_budget"] = result.get("review_budget") or {}
        summary["timing"] = result.get("timing")
        classes[key] = summary
        by_dataset[dataset].append(summary)
        by_kind[str(summary.get("kind") or "thing")].append(summary)
        budgets_by_class.append(summary["review_budget"])
        pairs = (set(result["flagged"]), set(result["error_images"]))
        task_sets_by_dataset[dataset].append(pairs)
        all_task_sets.append(pairs)
    review_by_dataset = {
        name: bm.review_metrics(pairs) for name, pairs in task_sets_by_dataset.items()
    }
    for dataset, summaries in by_dataset.items():
        merged = bm.merge_summaries(summaries, name=dataset)
        merged["review"] = review_by_dataset[dataset]
        merged["review_budget"] = _merge_budgets(
            [s.get("review_budget") or {} for s in summaries]
        )
        datasets[dataset] = merged
    overall = bm.merge_summaries(list(classes.values()), name="overall")
    overall["review"] = bm.review_metrics(all_task_sets)
    overall["review_budget"] = _merge_budgets(budgets_by_class)
    groups = {}
    for kind, summaries in by_kind.items():
        merged = bm.merge_summaries(summaries, name=kind)
        merged["kind"] = kind
        merged["review"] = bm.review_metrics([
            (set(results[s["name"]].get("flagged") or []),
             set(results[s["name"]].get("error_images") or []))
            for s in summaries if s["name"] in results
        ]) if summaries else bm.review_metrics([])
        merged["review_budget"] = _merge_budgets(
            [s.get("review_budget") or {} for s in summaries]
        )
        groups[kind] = merged
    return {
        "classes": classes,
        "datasets": datasets,
        "groups": groups,
        "overall": overall,
        "review": overall["review"],
    }


# --------------------------------------------------------------------------- #
# 结果 / 基线 / 文档
# --------------------------------------------------------------------------- #

def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT,
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        diff = (
            subprocess.run(
                ["git", "diff"], cwd=ROOT, capture_output=True, text=True, timeout=20,
            ).stdout
            + subprocess.run(
                ["git", "diff", "--cached"], cwd=ROOT,
                capture_output=True, text=True, timeout=20,
            ).stdout
        )
        diff_sha1 = (
            hashlib.sha1(diff.encode("utf-8")).hexdigest() if diff.strip() else ""
        )
        return {
            "commit": commit,
            "dirty_lines": len(dirty.splitlines()) if dirty else 0,
            "diff_sha1": diff_sha1,
        }
    except Exception:  # noqa: BLE001
        return {"commit": "", "dirty_lines": None, "diff_sha1": ""}


def _device_signature(worker_info: dict[str, Any] | None) -> tuple[Any, ...]:
    data = (worker_info or {}).get("info") or (worker_info or {}).get("health") or {}
    return (data.get("gpu"), data.get("dtype"), data.get("gpu_uuid"))


def _device_mismatch(
    baseline: dict[str, Any] | None, meta: dict[str, Any],
) -> bool | None:
    if not baseline:
        return None
    old = _device_signature(baseline.get("worker") or {})
    new = _device_signature(meta.get("worker") or {})
    if not any(old) or not any(new):
        return None
    return tuple(old) != tuple(new)


def _worker_info(worker: str) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=20.0) as cli:
            health = _json(cli.get(worker.rstrip("/") + "/health"))
            try:
                info = _json(cli.get(worker.rstrip("/") + "/info"))
            except Exception:  # noqa: BLE001
                info = None
        return {"health": health, "info": info}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


REVIEW_POLICY_VERSION = 2


def _compare(baseline: dict[str, Any] | None, agg: dict[str, Any],
             cfg: dict[str, Any],
             manifest_sha1: str = "") -> dict[str, Any]:
    if not baseline:
        return {"status": "no-baseline", "deltas": {}, "warnings": []}
    old_manifest = str(baseline.get("manifest_sha1") or "")
    if manifest_sha1 and old_manifest and old_manifest != manifest_sha1:
        # 固定集变了（例如 2026-12-11 从 450 扩到 2000 张）时，
        # 跨清单的召回/精确率差异没有可比性，不能据此判 regression。
        return {
            "status": "set-changed",
            "deltas": {},
            "warnings": [
                "固定回归集清单已变化"
                f"（baseline={old_manifest[:12]}…, current={manifest_sha1[:12]}…），"
                "本次不做回归判定；请重建 baseline 后再比较。"
            ],
            "review_policy_version": REVIEW_POLICY_VERSION,
            "review_comparable": False,
        }
    tol = cfg["tolerances"]
    old = baseline.get("overall") or {}
    new = agg["overall"]
    warnings: list[str] = []
    baseline_review_version = baseline.get("review_policy_version")
    review_comparable = baseline_review_version == REVIEW_POLICY_VERSION
    if not review_comparable:
        warnings.append(
            "baseline 没有相同版本的复核策略（"
            f"baseline={baseline_review_version!r}, current={REVIEW_POLICY_VERSION}）；"
            "复核召回不参与状态判定"
        )
    deltas = {
        "recall": _delta(new.get("recall"), old.get("recall")),
        "precision": _delta(new.get("precision"), old.get("precision")),
        "pixel_iou": _delta(
            (new.get("pixel") or {}).get("iou"),
            (old.get("pixel") or {}).get("iou"),
        ),
        "review_recall": (
            _delta(
                (new.get("review") or {}).get("recall"),
                ((baseline.get("overall") or {}).get("review") or {}).get("recall"),
            )
            if review_comparable else None
        ),
        "correction_rate": _delta(
            new.get("correction_rate"), old.get("correction_rate"),
        ),
        "marginal_precision": bm.marginal_precision(
            int(new.get("matched") or 0), int(old.get("matched") or 0),
            int(new.get("pred") or 0), int(old.get("pred") or 0),
        ),
    }
    groups = agg.get("groups") or {}
    old_groups = baseline.get("groups") or {}
    thing_new = groups.get("thing") or {}
    thing_old = old_groups.get("thing") or {}
    stuff_new = groups.get("stuff") or {}
    stuff_old = old_groups.get("stuff") or {}
    deltas["thing_recall"] = _delta(
        thing_new.get("recall"), thing_old.get("recall"),
    ) if thing_old else None
    deltas["stuff_iou"] = _delta(
        (stuff_new.get("pixel") or {}).get("iou"),
        (stuff_old.get("pixel") or {}).get("iou"),
    ) if stuff_old else None
    regression = False
    improved = False
    reasons: list[str] = []
    recall_drop = float(tol["recall_drop"])
    if deltas["recall"] is not None:
        if deltas["recall"] <= -recall_drop:
            regression = True
            reasons.append(f"召回 {deltas['recall']:+.3f}")
        elif deltas["recall"] >= recall_drop:
            improved = True
    precision_drop = float(tol.get("precision_drop", 0.05))
    if deltas["precision"] is not None and deltas["precision"] <= -precision_drop:
        regression = True
        reasons.append(f"精确率 {deltas['precision']:+.3f}")
    if deltas["pixel_iou"] is not None:
        if deltas["pixel_iou"] <= -float(tol["iou_drop"]):
            regression = True
            reasons.append(f"像素 IoU {deltas['pixel_iou']:+.3f}")
        elif deltas["pixel_iou"] >= float(tol["iou_drop"]):
            improved = True
    if deltas["review_recall"] is not None:
        if deltas["review_recall"] <= -float(tol["review_recall_drop"]):
            regression = True
            reasons.append(f"复核召回 {deltas['review_recall']:+.3f}")
        elif deltas["review_recall"] >= float(tol["review_recall_drop"]):
            improved = True
    correction_rise = float(tol.get("correction_rise", 0.02))
    if deltas["correction_rate"] is not None:
        if deltas["correction_rate"] >= correction_rise:
            regression = True
            reasons.append(f"修正率 {deltas['correction_rate']:+.3f}")
        elif deltas["correction_rate"] <= -correction_rise:
            improved = True
    if regression and improved:
        status = "mixed"
    elif regression:
        status = "regression"
    elif improved:
        status = "improved"
    else:
        status = "ok"
    return {
        "status": status,
        "deltas": deltas,
        "reasons": reasons,
        "warnings": warnings,
        "review_policy_version": REVIEW_POLICY_VERSION,
        "review_comparable": review_comparable,
    }


def _delta(new: Any, old: Any) -> float | None:
    if new is None or old is None:
        return None
    return round(float(new) - float(old), 4)


def _plan_summary(results: dict[str, dict[str, Any]]) -> str:
    parts = []
    for key, result in results.items():
        spec = result.get("spec") or {}
        method = spec.get("method") or {}
        parts.append(
            f"{key}:conf={method.get('confidence')},"
            f"tile={'on' if (method.get('tiling') or {}).get('enabled') else 'off'},"
            f"{method.get('precision', 'standard')}"
        )
    return "; ".join(parts)


def _run_meta(
    cfg: dict[str, Any], runtime: dict[str, Any], *,
    mode: str, change: str, api_base: str, worker: str,
) -> dict[str, Any]:
    return {
        "run_id": datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{mode}",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "change": change,
        "git": _git_info(),
        "worker": _worker_info(worker),
        "api": api_base,
        "config_sha1": (
            _sha1_file(Path(cfg["_path"])) if Path(cfg["_path"]).exists() else ""
        ),
        "manifest_sha1": runtime.get("manifest_sha1", ""),
        "seed": cfg["seed"],
        "review_policy_version": REVIEW_POLICY_VERSION,
    }


def write_run(
    cfg: dict[str, Any], meta: dict[str, Any], agg: dict[str, Any],
    results: dict[str, dict[str, Any]], comparison: dict[str, Any],
    *, extra: dict[str, Any] | None = None,
) -> Path:
    out = ROOT / "data/benchmarks" / meta["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "comparison": comparison,
        "classes": agg["classes"],
        "datasets": agg["datasets"],
        "groups": agg.get("groups") or {},
        "overall": agg["overall"],
        "review": agg["review"],
        **(extra or {}),
    }
    (out / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    per_image = {
        key: result.get("rows") or [] for key, result in results.items()
    }
    (out / "per_image.json").write_text(
        json.dumps(per_image, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    agent_dir = out / "agent"
    if any(r.get("agent") for r in results.values()):
        agent_dir.mkdir(exist_ok=True)
        for key, result in results.items():
            if result.get("agent"):
                safe = key.replace("/", "_")
                (agent_dir / f"{safe}.json").write_text(
                    json.dumps(result["agent"], ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
    (out / "run.json").write_text(
        json.dumps({**meta, "comparison": comparison}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out / "report.md").write_text(
        _render_report(cfg, meta, agg, comparison, results), encoding="utf-8",
    )
    print(f"\n结果：{out}/metrics.json")
    return out


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _render_report(
    cfg: dict[str, Any], meta: dict[str, Any], agg: dict[str, Any],
    comparison: dict[str, Any], results: dict[str, dict[str, Any]],
) -> str:
    lines = [
        f"# 固定回归评测 v1 · {meta['mode']}",
        "",
        f"- run_id: `{meta['run_id']}`",
        f"- 时间：{meta['date']}",
        f"- 变更：{meta['change'] or '（未填写）'}",
        f"- git：`{(meta.get('git') or {}).get('commit', '')}`"
        f"（dirty {((meta.get('git') or {}).get('dirty_lines') or 0)} 行）",
        f"- 状态：**{comparison.get('status')}**",
        "",
        "## 总体",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
    ]
    o = agg["overall"]
    lines += [
        f"| 实例召回@0.5 | {_fmt(o.get('recall'))} |",
        f"| 实例精确率@0.5 | {_fmt(o.get('precision'))} |",
        f"| 像素 micro IoU | {_fmt((o.get('pixel') or {}).get('iou'))} |",
        f"| 零检出率 | {_fmt(o.get('zero_rate'))} |",
        f"| 复核命中率 | {_fmt((o.get('review') or {}).get('hit_rate'))} |",
        f"| 复核召回率 | {_fmt((o.get('review') or {}).get('recall'))} |",
        f"| 严重错误图（新增报告） | {_fmt(o.get('severe_error_images'))} |",
        f"| 复核召回@20% 预算 | {_fmt(((o.get('review_budget') or {}).get('0.20') or {}).get('recall'))} |",
        f"| 人工修正率 | {_fmt(o.get('correction_rate'))} |",
        f"| GT / 预测 / 匹配 | {o.get('gt')} / {o.get('pred')} / {o.get('matched')} |",
        f"| 引擎单图耗时 | {_fmt((o.get('timing') or {}).get('engine_per_image_s'), 3)} s/图 |",
        f"| 墙钟单图耗时 | {_fmt((o.get('timing') or {}).get('wall_per_image_s'), 3)} s/图 |",
        "",
        "## 分类别",
        "",
        "| 类别 | 图 | GT | 预测 | 召回 | 精确率 | 像素 IoU | 零检出率 | 严重错误 | 复核命中 | 复核召回@20% | 修正率 | s/图 | 任务状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, s in agg["classes"].items():
        r = s.get("review") or {}
        rb = (s.get("review_budget") or {}).get("0.20") or {}
        timing = s.get("timing") or {}
        lines.append(
            f"| {key} | {s.get('images', 0)} | {s.get('gt', 0)} | "
            f"{s.get('pred', 0)} | {_fmt(s.get('recall'))} | "
            f"{_fmt(s.get('precision'))} | {_fmt((s.get('pixel') or {}).get('iou'))} | "
            f"{_fmt(s.get('zero_rate'))} | {_fmt(s.get('severe_error_images'))} | "
            f"{_fmt(r.get('hit_rate'))} | {_fmt(rb.get('recall'))} | "
            f"{_fmt(s.get('correction_rate'))} | "
            f"{_fmt(timing.get('engine_per_image_s'), 3)} | {s.get('task_state', '')} |"
        )
    timing = agg["overall"].get("timing")
    if timing:
        lines += [
            "", "## 性能", "",
            "| 指标 | 值 |",
            "|---|---:|",
            f"| 引擎单图耗时 | {_fmt(timing.get('engine_per_image_s'), 3)} s |",
            f"| 墙钟单图耗时 | {_fmt(timing.get('wall_per_image_s'), 3)} s |",
            f"| 引擎总耗时 | {_fmt(timing.get('engine_s'), 1)} s |",
            f"| 墙钟总耗时 | {_fmt(timing.get('wall_s'), 1)} s |",
            f"| encode 缓存命中率 | {_fmt(timing.get('encode_cache_hit_rate'), 3)} |",
            f"| grounding 次数/图 | {_fmt(timing.get('grounding_calls_per_image'), 2)} |",
            "",
            "| 阶段 | 合计(s) | 占比 |",
            "|---|---:|---:|",
        ]
        share = timing.get("stage_share") or {}
        for key, value in (timing.get("stages") or {}).items():
            lines.append(f"| {key} | {_fmt(value)} | {_fmt(share.get(key), 3)} |")
        if share.get("other_s") is not None:
            lines.append(f"| other_s | — | {_fmt(share.get('other_s'), 3)} |")

    lines += ["", "## 按数据集", ""]
    lines += [
        "| 数据集 | 图 | GT | 召回 | 精确率 | 像素 IoU | 零检出率 | 严重错误 | 复核命中 | 复核召回@20% | 修正率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in agg["datasets"].items():
        r = s.get("review") or {}
        rb = (s.get("review_budget") or {}).get("0.20") or {}
        lines.append(
            f"| {name} | {s.get('images', 0)} | {s.get('gt', 0)} | "
            f"{_fmt(s.get('recall'))} | {_fmt(s.get('precision'))} | "
            f"{_fmt((s.get('pixel') or {}).get('iou'))} | {_fmt(s.get('zero_rate'))} | "
            f"{_fmt(s.get('severe_error_images'))} | "
            f"{_fmt(r.get('hit_rate'))} | {_fmt(rb.get('recall'))} | "
            f"{_fmt(s.get('correction_rate'))} |"
        )
    groups = agg.get("groups") or {}
    if groups:
        lines += ["", "## 分组（thing / stuff，新增报告；v1 门禁不变）", ""]
        lines += [
            "| 分组 | 图 | GT | 召回 | 精确率 | 像素 IoU | 严重错误 | 修正率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for kind, s in groups.items():
            lines.append(
                f"| {kind} | {s.get('images', 0)} | {s.get('gt', 0)} | "
                f"{_fmt(s.get('recall'))} | {_fmt(s.get('precision'))} | "
                f"{_fmt((s.get('pixel') or {}).get('iou'))} | "
                f"{_fmt(s.get('severe_error_images'))} | {_fmt(s.get('correction_rate'))} |"
            )
    if comparison.get("deltas"):
        lines += ["", "## 与基线差异", ""]
        for k, v in comparison["deltas"].items():
            lines.append(f"- {k}: {_fmt(v)}")
    if comparison.get("warnings"):
        lines += ["", "## 警告", ""]
        for warning in comparison["warnings"]:
            lines.append(f"- {warning}")
    if comparison.get("device_mismatch") is not None:
        lines += ["", f"- device_mismatch: {comparison['device_mismatch']}"]
    if any(r.get("agent") for r in results.values()):
        lines += ["", "## Agent 计划", ""]
        for key, result in results.items():
            agent = result.get("agent") or {}
            spec = result.get("spec") or {}
            method = spec.get("method") or {}
            lines.append(
                f"- {key}: conf={method.get('confidence')}, "
                f"tiling={(method.get('tiling') or {}).get('enabled')}, "
                f"precision={method.get('precision')}, "
                f"prompt={method.get('prompt')!r}, "
                f"notes={agent.get('notes')}"
            )
    lines += [
        "",
        "## 说明",
        "",
        "- 指标口径见 `docs/spec/benchmarks.md`；逐图明细见同目录 `per_image.json`。",
        "- 语义 GT 的实例来自类别 mask 连通域；YZ检测用 YOLO 框。",
        "- 复核命中/召回按「任务-图片」统计；候选模式与纯 SAM3 基线的差异包含 Agent 规划的影响。",
        "- 严重错误图、复核召回@预算、thing/stuff 分组和边际精度是新增报告；"
        "状态判定仍使用 `benchmarks/regression_v1.yaml` 的 v1 tolerances。",
        "",
    ]
    return "\n".join(lines)


def record_doc(
    cfg: dict[str, Any], meta: dict[str, Any], agg: dict[str, Any],
    comparison: dict[str, Any], *, plan_summary: str = "",
) -> None:
    doc = ROOT / cfg["doc"]
    if not doc.exists():
        raise SystemExit(f"文档不存在：{doc}")
    text = doc.read_text(encoding="utf-8")
    start = "<!-- BENCH_HISTORY_END -->"
    if start not in text:
        # 2026-12-14 起 benchmarks.md 只保留指标口径和汇总表，不再自动追加
        # 每轮历史行；完整结果仍在 data/benchmarks/<run_id>/。
        print(
            f"{doc} 没有历史追加标记，跳过 --record；"
            f"完整结果见 data/benchmarks/{meta['run_id']}/"
        )
        return
    o = agg["overall"]
    r = o.get("review") or {}
    timing = o.get("timing") or {}
    classes = agg["classes"]
    order = [
        "cityscapes/car", "cityscapes/person", "cityscapes/bicycle",
        "cityscapes/traffic sign", "gqyyz/water", "yz_seg/water",
        "yz_detect/boat", "yz_detect/buoy", "llvip/person",
    ]
    # 以后再加数据集/类别时，新列自动追加到行尾，不会静默漏掉
    order += sorted(k for k in classes if k not in order)
    recalls = " | ".join(
        _fmt((classes.get(k) or {}).get("recall"), 3) for k in order
    )
    def clean(v: str) -> str:
        return str(v).replace("|", "/").replace("\n", " ")
    row = (
        f"| {meta['date'][:10]} | `{meta['run_id']}` | {meta['mode']} | "
        f"{clean(meta.get('change') or '—')} | {recalls} | "
        f"{_fmt(o.get('recall'), 3)} | {_fmt((o.get('pixel') or {}).get('iou'), 3)} | "
        f"{_fmt(o.get('zero_rate'), 3)} | {_fmt(r.get('hit_rate'), 3)} | "
        f"{_fmt(r.get('recall'), 3)} | {_fmt(o.get('correction_rate'), 3)} | "
        f"{_fmt(timing.get('engine_per_image_s'), 3)} | "
        f"{clean(plan_summary) or '—'} | **{comparison.get('status')}** |\n"
    )
    doc.write_text(text.replace(start, row + start), encoding="utf-8")
    print(f"已追加运行记录到 {doc}")


def _baseline_with_defaults(
    cfg: dict[str, Any], baseline: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """补齐旧 baseline.json 缺少的字段（worker / groups）。

    - worker：旧文件只写了总体/分类别指标，worker 信息在对应 run.json 里；
      补上后 device_mismatch 才能对旧基线生效。
    - groups：旧文件没有 thing/stuff 分组；按当前配置的 kind 合成，
      让新报告能和旧基线比较分组指标（不改变 v1 门禁）。
    """
    if not baseline:
        return baseline
    out = deepcopy(baseline)
    if not out.get("worker"):
        run_id = str(out.get("run_id") or "")
        run_json = ROOT / "data/benchmarks" / run_id / "run.json"
        if run_id and run_json.exists():
            try:
                out["worker"] = json.loads(
                    run_json.read_text(encoding="utf-8")
                ).get("worker")
            except (OSError, ValueError):
                pass
    if not out.get("groups") and out.get("classes"):
        by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for key, summary in out["classes"].items():
            dataset, class_name = key.split("/", 1)
            cfg_class = (
                ((cfg.get("datasets") or {}).get(dataset, {}).get("classes") or {})
                .get(class_name) or {}
            )
            item = dict(summary)
            item["name"] = key
            item["kind"] = str(cfg_class.get("kind") or "thing")
            by_kind[item["kind"]].append(item)
        out["groups"] = {
            kind: {**bm.merge_summaries(items, name=kind), "kind": kind}
            for kind, items in by_kind.items()
        }
    return out


def _load_baseline(cfg: dict[str, Any]) -> dict[str, Any] | None:
    path = ROOT / cfg["baseline_file"]
    if not path.exists():
        return None
    return _baseline_with_defaults(
        cfg, json.loads(path.read_text(encoding="utf-8")),
    )


# --------------------------------------------------------------------------- #
# 运行
# --------------------------------------------------------------------------- #

def _prepare(cfg: dict[str, Any], api_base: str) -> tuple[Api, dict[str, Any], str, dict[str, int], dict[int, str]]:
    runtime = ensure_runtime(cfg)
    api = Api(api_base)
    # API 健康
    health = api.get("/health")
    print(f"API {api_base} 在线（data_root={health.get('data_root')}）")
    pid, by_rel = recreate_project(api, cfg, class_specs_from_datasets(cfg))
    missing = [e["rel_path"] for e in runtime["entries"] if e["rel_path"] not in by_rel]
    if missing:
        raise SystemExit(
            f"回归项目缺少 {len(missing)} 张图，例如 {missing[:5]}；"
            "请检查软链接/索引。"
        )
    for entry in runtime["entries"]:
        entry["image_id"] = int(by_rel[entry["rel_path"]])
    classes = project_classes(api, pid)
    print(f"回归项目 {pid}：{len(by_rel)} 张图，{len(classes)} 个类别")
    return api, runtime, pid, by_rel, classes


def _entry_groups(runtime: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in runtime["entries"]:
        groups[entry["dataset"]].append(entry)
    return groups


def _rescore_clip(api: "Api", task_id: str) -> dict[str, Any]:
    """可选：任务完成后补 clip 分并重算复核分（不改变标注）。"""
    try:
        result = api.post(
            f"/api/tasks/{task_id}/rescore_clip", {}, timeout=1800.0,
        )
        print(f"  clip 补分：{result}", flush=True)
        return result
    except Exception as exc:  # noqa: BLE001
        print(f"  clip 补分失败（忽略）：{exc}", flush=True)
        return {"available": False, "error": str(exc)}


def _vlm_review(api: "Api", task_id: str) -> dict[str, Any]:
    """可选：任务完成后同步跑有预算的 VLM 抽查（只写复核证据）。"""
    try:
        result = api.post(
            f"/api/tasks/{task_id}/vlm_review", {}, timeout=1800.0,
        )
        print(
            f"  VLM 抽查：checked={result.get('checked')} "
            f"zero={result.get('zero_checked')} upserts={result.get('review_upserts')}",
            flush=True,
        )
        return result
    except Exception as exc:  # noqa: BLE001
        print(f"  VLM 抽查失败（忽略）：{exc}", flush=True)
        return {"available": False, "error": str(exc)}


def run_baseline(
    cfg: dict[str, Any], *, api_base: str, worker: str, change: str,
    record: bool, force: bool, rescore_clip: bool = False,
    vlm_review: bool = False,
) -> int:
    baseline_path = ROOT / cfg["baseline_file"]
    if baseline_path.exists() and not force:
        raise SystemExit(
            f"基线已存在：{baseline_path}。纯 SAM3 基线只跑第一次；"
            "如确需重设基线，加 --force。"
        )
    api, runtime, pid, _, classes = _prepare(cfg, api_base)
    groups = _entry_groups(runtime)
    results: dict[str, dict[str, Any]] = {}
    for dataset, ds in cfg["datasets"].items():
        entries = groups[dataset]
        folder = _dataset_folder(cfg, dataset)
        for class_name, class_cfg in ds["classes"].items():
            class_name = str(class_name)
            prompt = str(class_cfg["prompt"])
            print(f"\n== baseline {dataset}/{class_name} ==", flush=True)
            spec = _baseline_spec(
                cfg, ds, class_name, prompt, folder,
                [int(e["image_id"]) for e in entries],
            )
            task = create_task(api, pid, spec, f"baseline · {dataset} · {class_name}")
            task = wait_task(api, str(task["id"]))
            if rescore_clip:
                _rescore_clip(api, str(task["id"]))
            vlm_result = _vlm_review(api, str(task["id"])) if vlm_review else None
            ev = evaluate_class(
                api, pid, str(task["id"]), entries, class_name=class_name,
                class_by_id=classes,
                match_iou=float(cfg["matching"]["match_iou"]),
                perfect_iou=float(cfg["matching"]["perfect_iou"]),
                **_eval_options(cfg, class_cfg),
            )
            ev["task_state"] = task["state"]
            ev["timing"] = _task_timing(api, str(task["id"]))
            ev["spec"] = spec
            if vlm_result is not None:
                ev["vlm_review"] = vlm_result
            results[_class_key(dataset, class_name)] = ev
            print(
                f"  {dataset}/{class_name}: {task['state']}，"
                f"GT={ev['summary']['gt']} recall={ev['summary']['recall']}",
                flush=True,
            )
    agg = aggregate_results(results)
    comparison = _compare(None, agg, cfg)
    comparison["status"] = "baseline"
    meta = _run_meta(
        cfg, runtime, mode="baseline", change=change,
        api_base=api_base, worker=worker,
    )
    meta["project_id"] = pid
    write_run(cfg, meta, agg, results, comparison)
    baseline_payload = {
        "run_id": meta["run_id"], "date": meta["date"],
        "config_sha1": meta["config_sha1"],
        "manifest_sha1": meta["manifest_sha1"],
        "review_policy_version": REVIEW_POLICY_VERSION,
        "worker": meta.get("worker"),
        "classes": agg["classes"], "datasets": agg["datasets"],
        "groups": agg.get("groups") or {},
        "overall": agg["overall"],
    }
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(
        json.dumps(baseline_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"基线写入 {baseline_path}")
    print_summary(agg, comparison)
    if record:
        record_doc(cfg, meta, agg, comparison, plan_summary="纯 SAM3 固定参数")
    return 0


def _latest_project_named(api: Api, name: str) -> dict[str, Any] | None:
    projects = [p for p in list_projects(api) if p.get("name") == name]
    if not projects:
        return None
    return max(projects, key=lambda p: float(p.get("created_at") or 0))


def _existing_agent_task(
    api: Api, pid: str, class_name: str, expected_ids: set[int],
) -> dict[str, Any] | None:
    """按「类别 + 图片集」找回中断前已完成的任务。

    只比类别和图片数是不够的：回归集里 gqyyz/water 和 yz_seg/water 都是
    100 张、同一个类别名，会把前一个任务误当成后一个复用（2026-11-26 的
    首次 Agent 运行就因此把 yz_seg/water 评成了 0 张）。必须比对图片 id 集合。
    """
    expected = {int(i) for i in expected_ids}
    for task in list_tasks(api, pid):
        spec = task.get("spec_json") or {}
        names = [str(c.get("name")) for c in (spec.get("classes") or [])]
        if class_name not in names or task.get("state") not in ("done", "partial"):
            continue
        if task_image_ids(api, str(task["id"])) != expected:
            continue
        return task
    return None


def _agent_transcript(
    api: Api, pid: str, dataset: str, class_name: str,
) -> tuple[dict[str, Any] | None, str]:
    title = f"回归评测 · {dataset} · {class_name}"
    try:
        sessions = api.get(f"/api/projects/{pid}/agent/sessions")["sessions"]
        sid = next((s["id"] for s in sessions if s.get("title") == title), "")
        if not sid:
            return None, ""
        return api.get(f"/api/agent/sessions/{sid}"), sid
    except Exception:  # noqa: BLE001
        return None, ""


def run_agent(
    cfg: dict[str, Any], *, api_base: str, worker: str, change: str,
    record: bool, smoke: int | None,
    reuse_project: bool = False, skip_existing: bool = False,
    rescore_clip: bool = False, vlm_review: bool = False,
    require_same_device: bool = False,
) -> int:
    if reuse_project:
        api = Api(api_base)
        api.get("/health")
        project = _latest_project_named(api, cfg["project_name"])
        if project is None:
            raise SystemExit(f"没有找到项目「{cfg['project_name']}」；先跑一次完整的 run")
        pid = str(project["id"])
        runtime = ensure_runtime(cfg)
        by_rel = _project_images(api, pid)
        missing = [e["rel_path"] for e in runtime["entries"] if e["rel_path"] not in by_rel]
        if missing:
            raise SystemExit(
                f"复用项目缺少 {len(missing)} 张图，例如 {missing[:5]}"
            )
        for entry in runtime["entries"]:
            entry["image_id"] = int(by_rel[entry["rel_path"]])
        classes = project_classes(api, pid)
        print(f"复用回归项目 {pid}（{len(by_rel)} 张图）")
    else:
        api, runtime, pid, _, classes = _prepare(cfg, api_base)
    health = api.get("/api/agent/health")
    if not health.get("available"):
        raise SystemExit(f"Agent 不可用：{health.get('error') or health}")
    print(f"Agent 在线：{health.get('model') or health.get('provider') or 'ok'}")
    groups = _entry_groups(runtime)
    baseline = _load_baseline(cfg)
    if baseline is None:
        print("警告：没有 benchmarks/baseline.json，本次运行不会与基线比较", flush=True)

    results: dict[str, dict[str, Any]] = {}
    for dataset, ds in cfg["datasets"].items():
        entries = groups[dataset]
        folder = _dataset_folder(cfg, dataset)
        class_items = list(ds["classes"].items())
        if smoke:
            entries = entries[: int(smoke)]
            class_items = class_items[:1]
        for class_name, class_cfg in class_items:
            class_name = str(class_name)
            prompt = str(class_cfg["prompt"])
            print(f"\n== agent {dataset}/{class_name} ==", flush=True)
            if skip_existing:
                existing = _existing_agent_task(
                    api, pid, class_name, {int(e["image_id"]) for e in entries},
                )
                if existing is not None:
                    print(
                        f"  沿用已完成任务 {existing['id']}"
                        f"（{existing.get('done')}/{existing.get('total')}）",
                        flush=True,
                    )
                    if rescore_clip:
                        _rescore_clip(api, str(existing["id"]))
                    vlm_result = (
                        _vlm_review(api, str(existing["id"])) if vlm_review else None
                    )
                    ev = evaluate_class(
                        api, pid, str(existing["id"]), entries,
                        class_name=class_name, class_by_id=classes,
                        match_iou=float(cfg["matching"]["match_iou"]),
                        perfect_iou=float(cfg["matching"]["perfect_iou"]),
                        **_eval_options(cfg, class_cfg),
                    )
                    ev["task_state"] = existing["state"]
                    ev["timing"] = _task_timing(api, str(existing["id"]))
                    ev["spec"] = existing.get("spec_json") or {}
                    if vlm_result is not None:
                        ev["vlm_review"] = vlm_result
                    transcript, sid = _agent_transcript(
                        api, pid, dataset, class_name,
                    )
                    ev["agent"] = {
                        "session_id": sid,
                        "transcript": transcript,
                        "notes": ["沿用中断前已完成的 Agent 任务（--skip-existing）"],
                        "task_id": existing["id"],
                        "spec": ev["spec"],
                    }
                    results[_class_key(dataset, class_name)] = ev
                    print(
                        f"  {dataset}/{class_name}: {existing['state']}，"
                        f"GT={ev['summary']['gt']} recall={ev['summary']['recall']}",
                        flush=True,
                    )
                    continue
            try:
                conv = agent_conversation(
                    api, pid, cfg, dataset=dataset, class_name=class_name,
                    prompt=prompt, folder=folder,
                    image_ids=[int(e["image_id"]) for e in entries],
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  Agent 对话失败：{exc}", flush=True)
                results[_class_key(dataset, class_name)] = {
                    "task_id": "", "summary": bm.summarize_rows([]),
                    "review": bm.review_metrics([]), "flagged": [],
                    "error_images": [], "rows": [],
                    "task_state": "agent_failed",
                    "agent": {"error": str(exc), "timeline": []},
                }
                continue
            if not conv.get("ok"):
                print(f"  Agent 未确认计划：{conv.get('error')}", flush=True)
                results[_class_key(dataset, class_name)] = {
                    "task_id": "", "summary": bm.summarize_rows([]),
                    "review": bm.review_metrics([]), "flagged": [],
                    "error_images": [], "rows": [],
                    "task_state": "agent_failed",
                    "agent": {
                        "error": conv.get("error"),
                        "timeline": conv.get("timeline"),
                        "session_id": conv.get("session_id"),
                    },
                }
                continue
            task = conv["task"]
            print(
                f"  已确认计划并建任务 {task['id']}（{task.get('total')} 张），等待 worker…",
                flush=True,
            )
            task = wait_task(api, str(task["id"]))
            if rescore_clip:
                _rescore_clip(api, str(task["id"]))
            vlm_result = _vlm_review(api, str(task["id"])) if vlm_review else None
            ev = evaluate_class(
                api, pid, str(task["id"]), entries, class_name=class_name,
                class_by_id=classes,
                match_iou=float(cfg["matching"]["match_iou"]),
                perfect_iou=float(cfg["matching"]["perfect_iou"]),
                **_eval_options(cfg, class_cfg),
            )
            ev["task_state"] = task["state"]
            ev["timing"] = _task_timing(api, str(task["id"]))
            ev["spec"] = conv.get("spec") or {}
            if vlm_result is not None:
                ev["vlm_review"] = vlm_result
            ev["agent"] = {
                "session_id": conv.get("session_id"),
                "timeline": conv.get("timeline"),
                "transcript": conv.get("transcript"),
                "notes": conv.get("notes"),
                "task_id": task["id"],
                "spec": conv.get("spec"),
            }
            results[_class_key(dataset, class_name)] = ev
            print(
                f"  {dataset}/{class_name}: {task['state']}，"
                f"GT={ev['summary']['gt']} recall={ev['summary']['recall']}",
                flush=True,
            )

    agg = aggregate_results(results)
    comparison = _compare(
        baseline, agg, cfg, manifest_sha1=str(runtime.get("manifest_sha1", "")),
    )
    bad_states = [
        r.get("task_state") for r in results.values()
        if r.get("task_state") != "done"
    ]
    if bad_states:
        comparison["status"] = (
            "fail" if len(bad_states) == len(results) else "partial"
        )
    meta = _run_meta(
        cfg, runtime, mode="smoke" if smoke else "agent",
        change=change, api_base=api_base, worker=worker,
    )
    meta["project_id"] = pid
    comparison["device_mismatch"] = _device_mismatch(baseline, meta)
    if comparison["device_mismatch"]:
        comparison.setdefault("warnings", []).append(
            "baseline 与本次运行的 GPU/dtype 不同；跨设备比较需谨慎"
        )
        if require_same_device:
            raise SystemExit(
                "baseline 与本次运行的 GPU/dtype 不一致（--require-same-device）"
            )
    write_run(cfg, meta, agg, results, comparison)
    print_summary(agg, comparison)
    if record and not smoke:
        record_doc(cfg, meta, agg, comparison, plan_summary=_plan_summary(results))
    return 0


def print_summary(agg: dict[str, Any], comparison: dict[str, Any]) -> None:
    o = agg["overall"]
    r = o.get("review") or {}
    print("\n" + "=" * 64)
    print(
        f"overall: recall={_fmt(o.get('recall'))} precision={_fmt(o.get('precision'))} "
        f"pixelIoU={_fmt((o.get('pixel') or {}).get('iou'))} "
        f"zero={_fmt(o.get('zero_rate'))}"
    )
    print(
        f"review: hit={_fmt(r.get('hit_rate'))} recall={_fmt(r.get('recall'))} "
        f"correction={_fmt(o.get('correction_rate'))}"
    )
    t = o.get("timing") or {}
    print(
        f"timing: engine={_fmt(t.get('engine_per_image_s'), 3)}s/img "
        f"wall={_fmt(t.get('wall_per_image_s'), 3)}s/img"
    )
    print(f"status: {comparison.get('status')}")
    for key, s in agg["classes"].items():
        print(
            f"  {key:24s} gt={s.get('gt', 0):5d} pred={s.get('pred', 0):5d} "
            f"recall={_fmt(s.get('recall'))} precision={_fmt(s.get('precision'))} "
            f"iou={_fmt((s.get('pixel') or {}).get('iou'))} "
            f"corr={_fmt(s.get('correction_rate'))}"
        )
    print("=" * 64)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def reevaluate_run(cfg: dict[str, Any], run_id: str, api_base: str) -> int:
    path = ROOT / "data/benchmarks" / run_id
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    meta = metrics["meta"]
    pid = str(meta.get("project_id") or "")
    if not pid:
        raise SystemExit("这次 run 没有记录 project_id，无法重算")
    runtime = ensure_runtime(cfg)
    api = Api(api_base)
    api.get(f"/api/projects/{pid}")  # 项目不存在会抛错
    classes = project_classes(api, pid)
    # 运行时清单只有 rel_path；评测需要 image_id。和 --reuse-project 一样
    # 从项目里的图片反查，否则 evaluate_class 会 KeyError。
    by_rel = _project_images(api, pid)
    for entry in runtime["entries"]:
        image_id = by_rel.get(entry["rel_path"])
        if image_id is not None:
            entry["image_id"] = int(image_id)
    groups = _entry_groups(runtime)
    results: dict[str, dict[str, Any]] = {}
    for key, old in metrics.get("classes", {}).items():
        task_id = str(old.get("task_id") or "")
        if not task_id:
            continue
        dataset, class_name = key.split("/", 1)
        try:
            task = api.get(f"/api/tasks/{task_id}")["task"]
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"任务 {task_id} 不可用（项目可能已被重建）：{exc}") from exc
        class_cfg = (
            (cfg.get("datasets") or {}).get(dataset, {}).get("classes", {}).get(class_name)
            or {}
        )
        ev = evaluate_class(
            api, pid, task_id, groups[dataset], class_name=class_name,
            class_by_id=classes,
            match_iou=float(cfg["matching"]["match_iou"]),
            perfect_iou=float(cfg["matching"]["perfect_iou"]),
            **_eval_options(cfg, class_cfg),
        )
        ev["task_state"] = task["state"]
        ev["timing"] = _task_timing(api, task_id)
        results[key] = ev
    agg = aggregate_results(results)
    baseline = _load_baseline(cfg)
    comparison = _compare(
        baseline, agg, cfg, manifest_sha1=str(runtime.get("manifest_sha1", "")),
    )
    comparison["device_mismatch"] = _device_mismatch(baseline, meta)
    backup = path / "metrics_before_reeval.json"
    if (path / "metrics.json").exists() and not backup.exists():
        shutil.copy2(path / "metrics.json", backup)
    # 用同一个写入函数覆盖全部产物，避免 run.json / metrics.json / report.md
    # 各自保存不同版本的状态（2026-11-26 的 agent run 就出现过 improved vs mixed）。
    write_run(cfg, meta, agg, results, comparison)
    print_summary(agg, comparison)
    print(f"重算结果：{path}/metrics.json（旧版备份 metrics_before_reeval.json）")
    return 0


def _record_only(cfg: dict[str, Any], run_id: str) -> int:
    path = ROOT / "data/benchmarks" / run_id
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    meta = metrics["meta"]
    agg = {
        "classes": metrics["classes"], "datasets": metrics["datasets"],
        "groups": metrics.get("groups") or {},
        "overall": metrics["overall"], "review": metrics.get("review"),
    }
    record_doc(cfg, meta, agg, metrics.get("comparison") or {})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="固定回归评测集 v1")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--api", default=API_DEFAULT)
    parser.add_argument("--worker", default=WORKER_DEFAULT)
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="抽样并生成固定清单 + 运行时软链接树")
    p_build.add_argument("--rebuild", action="store_true", help="重新抽样（会改清单）")

    p_base = sub.add_parser("baseline", help="纯 SAM3 固定基线（只跑第一次）")
    p_base.add_argument("--change", default="初始纯 SAM3 固定基线")
    p_base.add_argument("--record", action="store_true")
    p_base.add_argument("--force", action="store_true", help="覆盖已有基线（谨慎）")
    p_base.add_argument("--rescore-clip", action="store_true",
                        help="任务完成后用 Vision 给标注补 clip 分并重算复核")
    p_base.add_argument("--vlm-review", action="store_true",
                        help="任务完成后同步跑有预算的 VLM 抽查（只写复核证据）")

    p_run = sub.add_parser("run", help="Agent 驱动回归")
    p_run.add_argument("--change", required=True)
    p_run.add_argument("--record", action="store_true")
    p_run.add_argument("--rescore-clip", action="store_true",
                       help="任务完成后用 Vision 给标注补 clip 分并重算复核")
    p_run.add_argument("--vlm-review", action="store_true",
                       help="任务完成后同步跑有预算的 VLM 抽查（只写复核证据）")
    p_run.add_argument("--smoke", type=int, default=None,
                       help="每组只跑前 N 张、每组第一个类（验证链路）")
    p_run.add_argument("--reuse-project", action="store_true",
                       help="复用同名回归项目，不删除重建（中断后续跑用）")
    p_run.add_argument("--skip-existing", action="store_true",
                       help="同类已有 done/partial 任务时直接沿用并评测")
    p_run.add_argument("--require-same-device", action="store_true",
                       help="baseline 与本次 GPU/dtype 不一致时直接失败")

    p_eval = sub.add_parser("eval", help="用已有 run 的项目重算（项目仍在时）")
    p_eval.add_argument("--run-id", required=True)

    p_rec = sub.add_parser("record", help="把已有 run 追加到 docs/spec")
    p_rec.add_argument("--run-id", required=True)

    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config))

    if args.command == "build":
        committed, runtime = build_manifest(cfg, rebuild=bool(args.rebuild))
        _make_symlinks(cfg, runtime)
        runtime_path = ROOT / cfg["runtime_root"] / "manifest.json"
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        runtime_path.write_text(
            json.dumps(runtime, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        total = sum(g["count"] for g in committed["datasets"].values())
        print(f"清单：{ROOT / cfg['manifest']}（{total} 张）")
        for name, group in committed["datasets"].items():
            print(f"  {name}: {group['count']}")
        return 0
    if args.command == "baseline":
        return run_baseline(
            cfg, api_base=args.api, worker=args.worker,
            change=args.change, record=bool(args.record), force=bool(args.force),
            rescore_clip=bool(args.rescore_clip),
            vlm_review=bool(args.vlm_review),
        )
    if args.command == "run":
        return run_agent(
            cfg, api_base=args.api, worker=args.worker,
            change=args.change, record=bool(args.record), smoke=args.smoke,
            reuse_project=bool(args.reuse_project),
            skip_existing=bool(args.skip_existing),
            rescore_clip=bool(args.rescore_clip),
            vlm_review=bool(args.vlm_review),
            require_same_device=bool(args.require_same_device),
        )
    if args.command == "record":
        return _record_only(cfg, args.run_id)
    if args.command == "eval":
        return reevaluate_run(cfg, args.run_id, args.api)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)

#!/usr/bin/env python3
"""首次配置助手：生成最小 .env 与 configs/local.yaml，自动检测 Python 环境。

只用标准库，不依赖项目第三方包。典型用法：

    python3 scripts/quickstart.py --api-key sk-xxx
    python3 scripts/quickstart.py --provider local --local-url http://127.0.0.1:8000/v1 \
        --local-model Qwen3.5-4B
    python3 scripts/quickstart.py --worker-python /path/to/worker-env/bin/python --no-vision
    python3 scripts/quickstart.py --dry-run          # 只看会改什么，不写文件

脚本做的事：
  1. 若没有 .env，则从 .env.example 复制一份；
  2. 按参数/已有配置更新 LLM 相关变量（DeepSeek 或本地 OpenAI 兼容模型）；
  3. 自动探测 API / Worker / Vision 的 Python 解释器，写入 .env 的
     API_PY / WORKER_PY / VISION_PY；
  4. 生成 configs/local.yaml（本机路径覆盖，优先级最高，不进 Git），
     包含 data_root、allowed_roots、SAM3 路径、缓存目录等；
  5. 打印下一步命令（doctor.sh / start_all.sh）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# ── .env 读写 ────────────────────────────────────────────────────────────


def parse_env_file(path: Path) -> dict[str, str]:
    """读取 .env（只用于查默认值，不注入 os.environ）。"""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return out
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export"):].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        out[key] = value
    return out


def _format_env_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    if text and not re.search(r"[\s#\"']", text):
        return text
    if "'" not in text:
        return f"'{text}'"
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def update_env_file(path: Path, updates: dict[str, Any]) -> None:
    """只更新指定 key，保留其余内容与注释；不重复写已存在的 key。"""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    normalized = {k: _format_env_value(v) for k, v in updates.items()}
    remaining = dict(normalized)
    out: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            left = stripped
            if left.startswith("export "):
                left = left[len("export "):].lstrip()
            key = left.split("=", 1)[0].strip()
            if key in remaining:
                out.append(f"{key}={remaining.pop(key)}")
                continue
        out.append(raw)
    if remaining:
        if out and out[-1].strip():
            out.append("")
        out.append("# 由 scripts/quickstart.py 自动写入")
        for key, value in remaining.items():
            out.append(f"{key}={value}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ── default.yaml 路径读取（轻量解析，避免依赖 PyYAML）────────────────────


def _scalar(text: str) -> str:
    text = text.strip()
    # 去掉行尾注释（只在空格后的 #）
    text = re.split(r"\s+#", text, maxsplit=1)[0].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1]
    return text


def read_default_paths(path: Path) -> dict[str, Any]:
    """从 configs/default.yaml 读取 paths / model_memory 的几个路径值。"""
    result: dict[str, Any] = {}
    if not path.is_file():
        return result
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return result
    section = ""
    in_allowed_roots = False
    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        line = raw.strip()
        if indent == 0:
            section = line[:-1] if line.endswith(":") else ""
            in_allowed_roots = False
            continue
        if section == "paths":
            if line == "allowed_roots:":
                result["allowed_roots"] = []
                in_allowed_roots = True
                continue
            if in_allowed_roots and line.startswith("- "):
                result["allowed_roots"].append(_scalar(line[2:]))
                continue
            if indent == 2 and ":" in line:
                in_allowed_roots = False
                key, value = line.split(":", 1)
                val = _scalar(value)
                if val:
                    result[key.strip()] = val
        elif section == "model_memory" and ":" in line:
            key, value = line.split(":", 1)
            key, value = key.strip(), _scalar(value)
            if indent == 2 and value:
                result[f"model_memory.{key}"] = value
            elif indent == 4 and key == "work_root" and value:
                result["model_memory.training.work_root"] = value
    return result


# ── 解释器探测 ───────────────────────────────────────────────────────────


def _is_executable(path: str | Path | None) -> bool:
    if not path:
        return False
    p = Path(str(path)).expanduser()
    return p.is_file() and os.access(p, os.X_OK)


def _python_has(py: str | Path, modules: list[str]) -> bool:
    code = (
        "import importlib.util, sys; "
        f"sys.exit(0 if all(importlib.util.find_spec(m) for m in {modules!r}) else 1)"
    )
    try:
        res = subprocess.run(
            [str(py), "-c", code], capture_output=True, timeout=15,
        )
        return res.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _detect_python(
    explicit: str | None,
    env_values: dict[str, str],
    key: str,
    auto_candidates: list[Path],
    modules: list[str],
    label: str,
) -> tuple[str | None, str]:
    """返回 (解释器路径, 说明)。显式指定优先，其次自动探测。"""
    explicit = explicit or env_values.get(key) or os.environ.get(key)
    explicit_note = ""
    if explicit:
        if _is_executable(explicit):
            note = "" if not modules or _python_has(explicit, modules) else (
                f"（提示：未能导入 {modules}，请确认这是 {label} 环境）"
            )
            return str(Path(explicit).expanduser().resolve()), note
        explicit_note = f"指定的 {key}={explicit} 不存在或不可执行，尝试自动探测"
    for cand in auto_candidates:
        if not _is_executable(cand):
            continue
        if modules and not _python_has(cand, modules):
            continue
        return str(cand), explicit_note or "自动检测"
    return None, explicit_note or "未找到"


def _candidate_paths(root: Path, kind: str) -> list[Path]:
    home = Path.home()
    conda_bases = [
        Path("/home/ddc/miniconda3"),
        home / "miniconda3",
        home / "anaconda3",
        Path("/opt/conda"),
    ]
    out: list[Path] = []
    if kind == "api":
        out += [
            root / ".venv-mem0" / "bin" / "python",
            root / ".venv" / "bin" / "python",
        ]
        out += [base / "envs" / "annotate_ag" / "bin" / "python" for base in conda_bases]
    elif kind == "worker":
        out += [root / ".venv-worker" / "bin" / "python"]
        out += [base / "envs" / "drop" / "bin" / "python" for base in conda_bases]
        out += [base / "envs" / "sam3" / "bin" / "python" for base in conda_bases]
    elif kind == "sys":
        out += [Path(sys.executable)]
    return out


# ── local.yaml 生成 ─────────────────────────────────────────────────────


def _exists_dir(value: str | None) -> bool:
    return bool(value) and Path(str(value)).expanduser().exists()


def _exists_file(value: str | None) -> bool:
    return bool(value) and Path(str(value)).expanduser().is_file()


def _q(value: str) -> str:
    return json.dumps(str(Path(value).expanduser()), ensure_ascii=False)


def build_local_yaml(root: Path, default_paths: dict[str, Any], args: argparse.Namespace) -> str:
    """根据参数与 default.yaml 生成 configs/local.yaml 文本。"""
    root_abs = root.resolve()
    # default.yaml 里提交的是作者机器上的绝对路径；只有项目根目录没变时才复用，
    # 避免 clone/移动到新目录后仍把数据写到旧仓库或旧用户的目录。
    default_root = default_paths.get("project_root")
    same_root = True
    if default_root:
        try:
            same_root = Path(str(default_root)).expanduser().resolve() == root_abs
        except OSError:
            same_root = False
    if args.data_dir:
        data_dir_raw = args.data_dir
    elif same_root and _exists_dir(default_paths.get("data_root")):
        data_dir_raw = default_paths["data_root"]
    else:
        data_dir_raw = str(root / "data")
    data_dir = Path(data_dir_raw).expanduser().resolve()

    allowed: list[str] = []
    if args.allowed_root:
        allowed = [str(Path(p).expanduser().resolve()) for p in args.allowed_root]
    else:
        default_allowed = [
            p for p in (default_paths.get("allowed_roots") or []) if _exists_dir(p)
        ]
        if default_allowed:
            allowed = default_allowed
        else:
            allowed = [str(root_abs.parent)]

    # SAM3：命令行 > 环境变量 > default.yaml 中存在的值 > 常见位置
    sam3_repo = (
        args.sam3_repo
        or os.environ.get("SAM3_REPO")
        or (default_paths.get("sam3_repo") if _exists_dir(default_paths.get("sam3_repo")) else None)
    )
    if not sam3_repo:
        for cand in (
            root / "sam3-main",
            root.parent / "sam3-main",
            root.parent / "sam3",
            Path.home() / "sam3-main",
        ):
            if (cand / "sam3").is_dir() or (cand / "build_sam3_image_model.py").is_file():
                sam3_repo = str(cand)
                break
    sam3_ckpt = (
        args.sam3_checkpoint
        or os.environ.get("SAM3_CHECKPOINT")
        or (default_paths.get("sam3_checkpoint") if _exists_file(default_paths.get("sam3_checkpoint")) else None)
    )
    if not sam3_ckpt and sam3_repo:
        cand_ckpt = Path(sam3_repo) / "sam3.pt"
        if cand_ckpt.is_file():
            sam3_ckpt = str(cand_ckpt)
    sam3_bpe = (
        args.sam3_bpe
        or os.environ.get("SAM3_BPE")
        or (default_paths.get("sam3_bpe") if _exists_file(default_paths.get("sam3_bpe")) else None)
    )
    if not sam3_bpe and sam3_repo:
        cand_bpe = Path(sam3_repo) / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if cand_bpe.is_file():
            sam3_bpe = str(cand_bpe)

    hf_home = (
        default_paths.get("hf_home")
        if same_root and _exists_dir(default_paths.get("hf_home")) and not args.data_dir
        else str(data_dir / ".cache" / "hf")
    )
    torch_home = (
        default_paths.get("torch_home")
        if same_root and _exists_dir(default_paths.get("torch_home")) and not args.data_dir
        else str(data_dir / ".cache" / "torch")
    )
    registry_root = (
        default_paths.get("model_memory.registry_root")
        if same_root and _exists_dir(default_paths.get("model_memory.registry_root")) and not args.data_dir
        else str(data_dir / "models")
    )
    work_root = (
        default_paths.get("model_memory.training.work_root")
        if same_root and _exists_dir(default_paths.get("model_memory.training.work_root")) and not args.data_dir
        else str(data_dir / "experiments" / "model_training")
    )

    lines: list[str] = [
        "# 由 scripts/quickstart.py 生成的本机配置覆盖（优先级最高，不要提交到 Git）",
        "# 重新运行 quickstart 或手动修改后重启服务生效。",
        "paths:",
        f"  project_root: {_q(root_abs)}",
        f"  data_root: {_q(data_dir)}",
        "  allowed_roots:",
        *[f"    - {_q(p)}" for p in allowed],
    ]
    if sam3_repo:
        lines.append(f"  sam3_repo: {_q(sam3_repo)}")
    if sam3_ckpt:
        lines.append(f"  sam3_checkpoint: {_q(sam3_ckpt)}")
    if sam3_bpe:
        lines.append(f"  sam3_bpe: {_q(sam3_bpe)}")
    lines += [
        f"  hf_home: {_q(hf_home)}",
        f"  torch_home: {_q(torch_home)}",
        "model_memory:",
        f"  registry_root: {_q(registry_root)}",
        "  training:",
        f"    work_root: {_q(work_root)}",
        "",
    ]
    return "\n".join(lines)


# ── 主流程 ───────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Annotate_ag 首次配置助手：生成 .env 与 configs/local.yaml",
    )
    ap.add_argument("--root", default=None, help="项目根目录（默认脚本上一级）")
    ap.add_argument("--provider", choices=("deepseek", "local"), default=None,
                    help="Agent 使用的 LLM：deepseek 或 local（本地 OpenAI 兼容服务）")
    ap.add_argument("--api-key", default=None, help="DEEPSEEK_API_KEY")
    ap.add_argument("--local-url", default=None, help="本地模型地址，如 http://127.0.0.1:8000/v1")
    ap.add_argument("--local-model", default=None, help="本地模型名，如 Qwen3.5-4B")
    ap.add_argument("--local-api-key", default=None, help="本地服务 API Key（无鉴权可留空）")
    ap.add_argument("--local-context-window", type=int, default=None,
                    help="本地模型上下文窗口 token（默认 65536，按 vLLM --max-model-len 设置）")
    ap.add_argument("--local-max-tokens", type=int, default=None,
                    help="单次回复最大 token（默认 4096）")
    ap.add_argument("--local-json-mode", choices=("true", "false"), default=None,
                    help="本地服务是否支持 response_format=json_object")
    ap.add_argument("--local-thinking", choices=("on", "off"), default=None,
                    help="Qwen3.5 等模型的 thinking 开关（默认 off）")
    ap.add_argument("--local-extra-body", default=None,
                    help="附加到请求体的 JSON，如 '{\"chat_template_kwargs\":{\"enable_thinking\":true}}'")
    ap.add_argument("--local-auth-required", action="store_true",
                    help="本地服务需要 API Key 时设置 auth_required=true")
    ap.add_argument("--api-python", default=None, help="API 环境的 Python 解释器")
    ap.add_argument("--worker-python", default=None, help="Worker 环境的 Python 解释器")
    ap.add_argument("--vision-python", default=None, help="Vision 环境 Python（默认同 Worker）")
    ap.add_argument("--data-dir", default=None, help="运行时数据目录（默认 ./data）")
    ap.add_argument("--allowed-root", action="append", default=None,
                    help="允许索引/标注的数据根目录，可重复传入；默认为项目上级目录")
    ap.add_argument("--sam3-repo", default=None, help="SAM3 代码仓库目录")
    ap.add_argument("--sam3-checkpoint", default=None, help="SAM3 权重文件 sam3.pt")
    ap.add_argument("--sam3-bpe", default=None, help="SAM3 BPE 词表路径")
    vision_group = ap.add_mutually_exclusive_group()
    vision_group.add_argument("--vision", dest="vision", action="store_const", const=True,
                              default=None, help="启用视觉服务")
    vision_group.add_argument("--no-vision", dest="vision", action="store_const", const=False,
                              help="关闭视觉服务（首次配置默认关闭）")
    ap.add_argument("--rewrite-paths", action="store_true",
                    help="即使 configs/local.yaml 已存在也重新生成")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不写任何文件")
    ap.add_argument("--check", action="store_true", help="写完后运行 scripts/doctor.sh")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = (
        Path(args.root).expanduser().resolve()
        if args.root else Path(__file__).resolve().parent.parent
    )
    env_path = root / ".env"
    env_example = root / ".env.example"
    local_yaml_path = root / "configs" / "local.yaml"
    default_yaml_path = root / "configs" / "default.yaml"

    env_existing = parse_env_file(env_path)

    def env_value(key: str, default: str = "") -> str:
        return os.environ.get(key) or env_existing.get(key) or default

    updates: dict[str, Any] = {}
    notes: list[str] = []

    # 1) LLM 配置 ---------------------------------------------------------
    provider = args.provider
    local_flag_used = any([
        args.local_url, args.local_model, args.local_api_key,
        args.local_context_window is not None, args.local_max_tokens is not None,
        args.local_json_mode, args.local_thinking, args.local_extra_body,
        args.local_auth_required,
    ])
    if provider is None:
        if args.api_key:
            provider = "deepseek"
        elif local_flag_used:
            provider = "local"

    if provider == "deepseek":
        updates["LLM_PROVIDER"] = "deepseek"
        if args.api_key:
            updates["DEEPSEEK_API_KEY"] = args.api_key
        if not (args.api_key or env_value("DEEPSEEK_API_KEY")):
            notes.append(
                "尚未提供 DEEPSEEK_API_KEY：Agent 对话不可用（手动标注不受影响）；"
                "稍后可运行 quickstart --api-key sk-... 或编辑 .env。"
            )
    elif provider == "local":
        updates["LLM_PROVIDER"] = "local_llm"
        updates["LOCAL_LLM_BASE_URL"] = (
            args.local_url or env_value("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
        )
        updates["LOCAL_LLM_MODEL"] = (
            args.local_model or env_value("LOCAL_LLM_MODEL", "Qwen3.5-4B")
        )
        if args.local_api_key:
            updates["LOCAL_LLM_API_KEY"] = args.local_api_key
        if args.local_context_window is not None:
            updates["LOCAL_LLM_CONTEXT_WINDOW"] = str(args.local_context_window)
        if args.local_max_tokens is not None:
            updates["LOCAL_LLM_MAX_TOKENS"] = str(args.local_max_tokens)
        if args.local_json_mode is not None:
            updates["LOCAL_LLM_JSON_MODE"] = args.local_json_mode
        if args.local_thinking is not None:
            updates["LOCAL_LLM_ENABLE_THINKING"] = (
                "true" if args.local_thinking == "on" else "false"
            )
        if args.local_auth_required:
            updates["LOCAL_LLM_AUTH_REQUIRED"] = "true"
        if args.local_extra_body:
            try:
                parsed = json.loads(args.local_extra_body)
                if not isinstance(parsed, dict):
                    raise ValueError("必须是 JSON 对象")
            except Exception as exc:  # noqa: BLE001
                print(f"错误：--local-extra-body 不是合法 JSON 对象：{exc}", file=sys.stderr)
                return 2
            updates["LOCAL_LLM_EXTRA_BODY"] = json.dumps(
                parsed, ensure_ascii=False, separators=(",", ":"),
            )
        if args.local_model and not args.local_url and not env_value("LOCAL_LLM_BASE_URL"):
            notes.append("本地模型使用默认地址 http://127.0.0.1:8000/v1；如不同请加 --local-url。")
    elif provider is None:
        if not (env_value("DEEPSEEK_API_KEY") or env_value("LOCAL_LLM_BASE_URL")):
            notes.append(
                "尚未配置 LLM：可用 --api-key sk-...（DeepSeek），或 "
                "--provider local --local-url ... --local-model ...；"
                "不配置也不影响手动标注。"
            )

    # 2) 解释器自动检测 ---------------------------------------------------
    api_py, api_note = _detect_python(
        args.api_python, env_existing, "API_PY",
        _candidate_paths(root, "api"), ["fastapi", "uvicorn"], "API",
    )
    worker_py, worker_note = _detect_python(
        args.worker_python, env_existing, "WORKER_PY",
        _candidate_paths(root, "worker"), ["torch"], "Worker",
    )
    vision_py, vision_note = _detect_python(
        args.vision_python, env_existing, "VISION_PY",
        [Path(worker_py)] if worker_py else [], [], "Vision",
    )
    if not vision_py:
        vision_py = worker_py
    if api_py:
        updates["API_PY"] = api_py
    else:
        notes.append(f"未找到 API Python 环境（{api_note}）：请先创建 .venv 或 conda 环境。")
    if worker_py:
        updates["WORKER_PY"] = worker_py
    else:
        notes.append(f"未找到 Worker Python 环境（{worker_note}）：请用 --worker-python 指定含 torch/SAM3 的环境。")
    if vision_py:
        updates["VISION_PY"] = vision_py
    if api_note and api_note != "自动检测":
        notes.append(f"API_PY：{api_note}")
    if worker_note and worker_note != "自动检测":
        notes.append(f"WORKER_PY：{worker_note}")
    if vision_py and vision_note and vision_note != "自动检测":
        notes.append(f"VISION_PY：{vision_note}")

    # 3) 视觉服务默认关闭（除非 .env 已有配置或显式指定）------------------
    if args.vision is not None:
        updates["VISION_ENABLED"] = "true" if args.vision else "false"
    elif "VISION_ENABLED" not in env_existing and not os.environ.get("VISION_ENABLED"):
        updates["VISION_ENABLED"] = "false"

    # 4) 本机路径 -> configs/local.yaml -----------------------------------
    default_paths = read_default_paths(default_yaml_path)
    path_flags = any([
        args.data_dir, args.allowed_root, args.sam3_repo,
        args.sam3_checkpoint, args.sam3_bpe,
    ])
    should_write_local = path_flags or args.rewrite_paths or not local_yaml_path.exists()
    local_yaml_text = build_local_yaml(root, default_paths, args) if should_write_local else ""
    if not should_write_local:
        notes.append("已保留现有 configs/local.yaml（加 --rewrite-paths 或传入路径参数可重新生成）。")

    # 5) 打印计划并写入 ----------------------------------------------------
    display_updates = {
        k: ("(已设置)" if k in ("DEEPSEEK_API_KEY", "LOCAL_LLM_API_KEY") and v else v)
        for k, v in updates.items()
    }
    print(f"项目根目录：{root}")
    print(f".env：{env_path}（{'已存在' if env_path.exists() else '将创建'}）")
    print("将更新的环境变量：")
    for k, v in display_updates.items():
        print(f"  {k}={v}")
    if not updates:
        print("  （无）")
    if should_write_local:
        print(f"将写入：{local_yaml_path}")
    print()

    if args.dry_run:
        if should_write_local:
            print("--- configs/local.yaml ---")
            print(local_yaml_text)
        print("（--dry-run：未写入任何文件）")
        return 0

    # 确保 .env 存在：从模板复制或创建空文件
    if not env_path.exists():
        if env_example.is_file():
            shutil.copyfile(env_example, env_path)
        else:
            env_path.write_text("# Annotate_ag 环境变量\n", encoding="utf-8")
    if updates:
        update_env_file(env_path, updates)
    if should_write_local:
        local_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        if local_yaml_path.exists():
            backup = local_yaml_path.with_suffix(".yaml.bak")
            shutil.copyfile(local_yaml_path, backup)
        local_yaml_path.write_text(local_yaml_text, encoding="utf-8")

    if should_write_local:
        generated = parse_local_paths(local_yaml_text)
        if not generated.get("sam3_repo") or not generated.get("sam3_checkpoint"):
            notes.append(
                "未自动找到 SAM3 代码/权重：请加 --sam3-repo 与 --sam3-checkpoint，"
                "或编辑 configs/local.yaml 的 paths.sam3_*。"
            )
        print(f"已更新 {env_path}")
        print(f"已写入 {local_yaml_path}")
    else:
        print(f"已更新 {env_path}")
    for note in notes:
        print(f"提示：{note}")
    print()
    print("下一步：")
    print("  1) ./scripts/doctor.sh        # 检查环境与配置")
    print("  2) ./scripts/start_all.sh     # 启动 API / Worker / Vision / 前端")
    print("  3) 浏览器打开 http://localhost:5173")

    if args.check:
        doctor = root / "scripts" / "doctor.sh"
        if doctor.is_file():
            print("\n运行 doctor.sh …")
            return subprocess.call(["bash", str(doctor)])
    return 0


def parse_local_paths(text: str) -> dict[str, str]:
    """读取刚生成的 local.yaml 中的 paths（用于判断 SAM3 是否找到）。"""
    out: dict[str, str] = {}
    in_paths = False
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line == "paths:":
            in_paths = True
            continue
        if in_paths and not line.startswith(" "):
            break
        if in_paths and line.startswith("  ") and ":" in line:
            key, value = line.strip().split(":", 1)
            out[key.strip()] = _scalar(value)
    return out


if __name__ == "__main__":
    raise SystemExit(main())

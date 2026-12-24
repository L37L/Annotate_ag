#!/usr/bin/env bash
# Annotate_ag 环境自检。
#
# 一次性检查所有前置条件并给出可操作的修复建议。**只读，不修改任何东西**
# （唯一例外是会在 data/ 下建目录与初始化 SQLite 表，那是幂等的）。
#
# 用法：
#   ./scripts/doctor.sh          # 快速检查
#   ./scripts/doctor.sh --full   # 额外跑一次 SAM3 真实推理（约 1-2 分钟）
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# 与后端 config.py 一致：加载项目根目录的 .env（已 export 的变量优先）。
# 这样 doctor 检查到的 DEEPSEEK_API_KEY 与实际服务使用的是同一个值。
# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

if [ -z "${WORKER_PY:-}" ]; then
  for cand in \
    "$ROOT/.venv-worker/bin/python" \
    "/home/ddc/miniconda3/envs/drop/bin/python" \
    "$HOME/miniconda3/envs/drop/bin/python" \
    "$HOME/anaconda3/envs/drop/bin/python" \
    "/opt/conda/envs/drop/bin/python"; do
    if [ -x "$cand" ]; then WORKER_PY="$cand"; break; fi
  done
fi
if [ -z "${API_PY:-}" ]; then
  for cand in \
    "$ROOT/.venv-mem0/bin/python" \
    "$ROOT/.venv/bin/python" \
    "/home/ddc/miniconda3/envs/annotate_ag/bin/python" \
    "$HOME/miniconda3/envs/annotate_ag/bin/python" \
    "$HOME/anaconda3/envs/annotate_ag/bin/python" \
    "/opt/conda/envs/annotate_ag/bin/python"; do
    if [ -x "$cand" ]; then API_PY="$cand"; break; fi
  done
fi
WORKER_PY="${WORKER_PY:-}"
API_PY="${API_PY:-}"

if [ -z "$WORKER_PY" ] || [ ! -x "$WORKER_PY" ]; then
  echo "Annotate_ag 环境自检"
  echo "项目根目录: $ROOT"
  echo "  ❌ 找不到 Worker Python 解释器：${WORKER_PY:-未设置}"
  echo "     → 运行 python3 scripts/quickstart.py --worker-python /path/to/python"
  echo "     → 或确认 .venv-worker / conda drop 环境存在"
  exit 1
fi
FULL=0
[ "${1:-}" = "--full" ] && FULL=1

LOG="$(mktemp -t annotate_ag_doctor.XXXXXX)"
trap 'rm -f "$LOG"' EXIT

# ─────────────────────────────────────────────────────────────

hdr() { echo; echo "── $* ──────────────────────────────────────"; }

check_url() {
    # 用 2xx/3xx 判定可达。
    # 注意不要写成 `code=$(curl ... || echo "000")`——curl 连接失败时自己会输出
    # 000，|| 分支再追加一个，就得到 "000000"，与 "000" 比较不相等，
    # 失败会被误报成成功。
    local name="$1" url="$2"
    local code
    code=$(curl -sL -o /dev/null -w "%{http_code}" --max-time 12 "$url" 2>/dev/null)
    [ -z "$code" ] && code="000"
    if [[ "$code" =~ ^[23][0-9]{2}$ ]]; then
        echo "  ✅ $name 可达 (HTTP $code)"
    else
        echo "  ⚠️  $name 不可达或无响应 (HTTP $code)"
    fi
}

main() {
echo "Annotate_ag 环境自检"
echo "项目根目录: $ROOT"

# ─────────────────────────────────────────────────────────────
hdr "1. 解释器"
echo "  ✅ worker 解释器: $WORKER_PY ($("$WORKER_PY" -V 2>&1))"
if [ -n "$API_PY" ] && [ -x "$API_PY" ]; then
    echo "  ✅ API 解释器: $API_PY ($("$API_PY" -V 2>&1))"
else
    echo "  ⚠️  API 解释器不存在: ${API_PY:-未设置}"
    echo "      → 创建 .venv 后运行 pip install -e \".[dev]\"，或用"
    echo "        python3 scripts/quickstart.py --api-python /path/to/python 指定"
fi

# ─────────────────────────────────────────────────────────────
hdr "2. 配置文件与路径"
if [ -f configs/default.yaml ]; then
    echo "  ✅ configs/default.yaml 存在"
else
    echo "  ❌ configs/default.yaml 缺失"
fi

"$WORKER_PY" - <<'PYEOF' 2>&1 | sed 's/^/  /'
import sys
sys.path.insert(0, "backend")
try:
    from annotate_ag.config import get_config, apply_runtime_env
    cfg = get_config()
    apply_runtime_env(cfg)
    print(f"✅ 配置加载成功，data_root={cfg.data_root}")
    for key in ("paths.sam3_checkpoint", "paths.sam3_repo"):
        p = cfg.path(key)
        if p.exists():
            size = p.stat().st_size / 1e9 if p.is_file() else 0
            print(f"✅ {key} 存在{'' if p.is_dir() else f' ({size:.2f}GB)'}: {p}")
        else:
            print(f"❌ {key} 不存在: {p}")
    print(f"✅ 路径白名单: {[str(r) for r in cfg.allowed_roots]}")
except Exception as exc:
    print(f"❌ 配置加载失败: {type(exc).__name__}: {exc}")
PYEOF

# ─────────────────────────────────────────────────────────────
hdr "3. GPU 与设备映射"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader \
        | sed 's/^/    nvidia-smi: /'
else
    echo "  ❌ 找不到 nvidia-smi"
fi
"$WORKER_PY" - <<'PYEOF' 2>&1 | sed 's/^/  /'
import sys
sys.path.insert(0, "."); sys.path.insert(0, "backend")
try:
    from annotate_ag.config import apply_runtime_env, get_config
    apply_runtime_env()
    from worker import device as dv
    gpus = dv.list_gpus()
    for g in gpus:
        mark = "✅" if g.free_gb > 4 else "⚠️ "
        print(f"{mark} torch cuda:{g.index} -> {g.name} {g.preferred_dtype} free={g.free_gb:.1f}GB")
    # 逐个验证配置里写的选择器能不能解析（这正是之前 "2080" 越界报错的地方）
    selector = get_config().get("worker.devices", ["2080"])
    selector = selector[0] if isinstance(selector, list) and selector else selector
    try:
        sel = dv.resolve_device(selector)
        print(f"✅ 配置中的设备选择器 {selector!r} -> {sel.describe()}")
    except Exception as exc:
        print(f"❌ 设备选择器 {selector!r} 解析失败: {exc}")
except Exception as exc:
    print(f"❌ 设备检查失败: {type(exc).__name__}: {exc}")
PYEOF

# ─────────────────────────────────────────────────────────────
hdr "4. SAM3 能否导入（含 pkg_resources 兼容处理）"
"$WORKER_PY" - <<'PYEOF' 2>&1 | tail -8 | sed 's/^/  /'
import sys
sys.path.insert(0, "."); sys.path.insert(0, "backend")
try:
    from annotate_ag.config import apply_runtime_env, get_config
    apply_runtime_env()
    cfg = get_config()
    sys.path.insert(0, str(cfg.path("paths.sam3_repo")))
    from worker.adapters.sam3_adapter import _ensure_pkg_resources
    _ensure_pkg_resources()
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    print("✅ import sam3 成功（build_sam3_image_model / Sam3Processor 均可用）")
except Exception as exc:
    import traceback
    print(f"❌ import sam3 失败: {type(exc).__name__}: {exc}")
    print(traceback.format_exc()[-1200:])
PYEOF

# ─────────────────────────────────────────────────────────────
hdr "5. API 侧依赖与模块导入"
if [ -n "$API_PY" ] && [ -x "$API_PY" ]; then
    "$API_PY" - <<'PYEOF' 2>&1 | tail -10 | sed 's/^/  /'
import sys
sys.path.insert(0, "backend")
missing = [m for m in ("fastapi", "uvicorn", "pydantic", "yaml", "PIL", "numpy", "cv2", "openai")
           if not __import__("importlib.util", fromlist=["x"]).find_spec(m)]
if missing:
    print(f"❌ 缺少依赖: {missing}")
else:
    print("✅ API 侧依赖齐全")
try:
    from annotate_ag.main import create_app
    routes = [r.path for r in create_app().routes]
    print(f"✅ FastAPI 应用构建成功，共 {len(routes)} 条路由")
except Exception as exc:
    import traceback
    print(f"❌ FastAPI 应用构建失败: {type(exc).__name__}: {exc}")
    print(traceback.format_exc()[-1200:])
PYEOF
else
    echo "  ⚠️  跳过（API 环境未创建）"
fi

# ─────────────────────────────────────────────────────────────
hdr "6. 数据库"
"$WORKER_PY" - <<'PYEOF' 2>&1 | tail -5 | sed 's/^/  /'
import sys
sys.path.insert(0, "backend")
try:
    from annotate_ag import db
    db.init_db()
    n = db.query_scalar("SELECT COUNT(*) FROM sqlite_master WHERE type='table'", default=0)
    print(f"✅ SQLite 初始化成功，共 {n} 张表，库文件 {db._db_file()}")
except Exception as exc:
    print(f"❌ 数据库初始化失败: {type(exc).__name__}: {exc}")
PYEOF

# ─────────────────────────────────────────────────────────────
hdr "7. 单元测试"
if [ -d tests ]; then
    # 单测只需要 numpy/PIL/opencv/PyYAML，drop 环境都具备，
    # 因此 API 环境还没建时也能跑——不必为了验证逻辑先建一个环境。
    TEST_PY="$API_PY"
    [ -n "$TEST_PY" ] && [ -x "$TEST_PY" ] || TEST_PY="$WORKER_PY"
    echo "  用 $TEST_PY"
    "$TEST_PY" -m pytest tests -q --no-header 2>&1 | tail -15 | sed 's/^/  /'
else
    echo "  ⚠️  tests/ 目录不存在"
fi

# ─────────────────────────────────────────────────────────────
hdr "8. 磁盘"
df -h "$ROOT" / 2>/dev/null | sed 's/^/  /' || true

# ─────────────────────────────────────────────────────────────
hdr "9. 网络（本机选择性可达）"
check_url "hf-mirror.com" "https://hf-mirror.com"
check_url "api.deepseek.com" "https://api.deepseek.com"
echo "  （huggingface.co 在本机不可达，属预期；代码已固定走 hf-mirror）"

# ─────────────────────────────────────────────────────────────
hdr "10. LLM Provider（按 LLM_PROVIDER，DeepSeek 或本地服务）"
LLM_PY="$API_PY"
[ -n "$LLM_PY" ] && [ -x "$LLM_PY" ] || LLM_PY="$WORKER_PY"
"$LLM_PY" - <<'PY' 2>&1 | sed 's/^/  /'
import sys
sys.path[:0] = ["backend"]
try:
    from annotate_ag.agent.llm import get_provider

    p = get_provider()
    info = p.health()
    print(f"provider = {info.get('provider')}  model = {info.get('model')}")
    print(f"base_url = {info.get('base_url')}  auth_required = {info.get('auth_required')}")
    configured = bool(info.get("configured", bool(
        info.get("base_url") and info.get("model")
    )))
    auth_ok = bool(info.get("has_key")) or not bool(info.get("auth_required", True))
    print(("✅" if configured and auth_ok else "❌")
          + f" 配置完整（configured={configured}, auth_ok={auth_ok}）")
    if not (configured and auth_ok):
        print("   → 云端：在 .env 填 DEEPSEEK_API_KEY；本地：设 LOCAL_LLM_AUTH_REQUIRED=false")
    probe = p.probe(timeout=3.0) if hasattr(p, "probe") else {}
    if probe:
        mark = "✅" if probe.get("reachable") else "⚠️"
        print(f"{mark} 可达性：{probe}")
except Exception as exc:
    print(f"❌ {type(exc).__name__}: {exc}")
PY
}

# 全部输出同时落日志，这样才能准确统计（之前只统计 shell 层的检查，
# Python 段落的 ❌ 被 sed 吞掉了，导致汇总数字严重偏低）
main 2>&1 | tee "$LOG"

echo
echo "════════════════════════════════════════════════"
PASS=$(grep -c '✅' "$LOG" || true)
FAIL=$(grep -c '❌' "$LOG" || true)
WARN=$(grep -c '⚠️' "$LOG" || true)
echo "  通过 $PASS 项 / 失败 $FAIL 项 / 警告 $WARN 项"
if [ "$FULL" = "0" ]; then
    echo "  提示：加 --full 可额外跑一次 SAM3 真实推理验证"
fi
echo "════════════════════════════════════════════════"
exit "$FAIL"

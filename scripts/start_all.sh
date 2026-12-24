#!/usr/bin/env bash
# 一键启动 / 停止 / 查看 Annotate_ag 的进程。
#
# 用法：
#   ./scripts/start_all.sh           # 并行启动 API + GPU worker + 视觉服务 + 训练 runner + 前端
#   ./scripts/start_all.sh status    # 查看健康状态
#   ./scripts/start_all.sh stop      # 停止由本脚本启动的进程
#   ./scripts/start_all.sh restart
#
# 服务并行启动，总耗时取决于最慢的一个（API/worker 在本机约 10~15 秒，
# 视觉服务要加载 embedding（本地 SSD 约 15 秒）后后台预加载 VLM，不阻塞就绪）。日志与 PID 都在 data/ 下。
# 没有视觉模型时设 VISION_ENABLED=false 可跳过视觉服务。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$ROOT/data/run"
LOG="$ROOT/data/logs"
mkdir -p "$RUN" "$LOG"

# 与后端一致：加载 .env（已 export 的变量优先）
# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

# 与 user_services.sh 保持一致：存在独立 Mem0 环境时优先用它，否则 start_api
# 会回退到不含 mem0 的 worker 环境，长期记忆会静默降级为空。
# 主工作区没有 venv 时，兼容复用同仓库旧检出里的 .venv-mem0。
if [ -z "${API_PY:-}" ]; then
  for candidate in \
    "$ROOT/.venv-mem0/bin/python" \
    "$ROOT/.venv/bin/python" \
    "$ROOT/../Annotate_ag/.venv-mem0/bin/python"; do
    if [ -x "$candidate" ]; then
      export API_PY="$candidate"
      break
    fi
  done
fi

API_PORT="${API_PORT:-8010}"
WORKER_PORT="${WORKER_PORT:-9101}"
VISION_PORT="${VISION_PORT:-9102}"
WEB_PORT="${WEB_PORT:-5173}"

vision_is_enabled() {
  case "${VISION_ENABLED:-true}" in
    1|true|TRUE|True|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

API_PID="$RUN/api.pid"
WORKER_PID="$RUN/worker.pid"
VISION_PID="$RUN/vision.pid"
WEB_PID="$RUN/web.pid"
TRAINING_PID="$RUN/training_runner.pid"
if [ -z "${WORKER_PY:-}" ]; then
  for candidate in \
    "$ROOT/.venv-worker/bin/python" \
    "/home/ddc/miniconda3/envs/drop/bin/python" \
    "$HOME/miniconda3/envs/drop/bin/python" \
    "$HOME/anaconda3/envs/drop/bin/python" \
    "/opt/conda/envs/drop/bin/python"; do
    if [ -x "$candidate" ]; then
      WORKER_PY="$candidate"
      break
    fi
  done
fi
if [ -z "${WORKER_PY:-}" ] || [ ! -x "$WORKER_PY" ]; then
  if [ "${1:-start}" = "start" ] || [ "${1:-start}" = "restart" ]; then
    echo "✗ 找不到 Worker Python 环境：${WORKER_PY:-未设置}"
    echo "  请先运行 python3 scripts/quickstart.py --worker-python /path/to/python"
    exit 1
  fi
fi
export WORKER_PY="${WORKER_PY:-}"

is_running() {
  local pidfile="$1"
  [ -f "$pidfile" ] || return 1
  local pid
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

# ---- 端口归属判断 ----
# 只凭 curl 判断“前端已在运行”会误把另一个工作区的旧 Vite 当成自己的，
# 结果就是这个工作区改了代码、浏览器里却还是旧页面。这里按监听 PID 的
# cwd / 命令行确认归属；只清理同仓库的 Vite，未知进程绝不误杀。
port_listener_pid() {
  local port="$1"
  ss -lntp 2>/dev/null \
    | grep -F "127.0.0.1:$port " \
    | sed -n 's/.*pid=\([0-9]\+\).*/\1/p' \
    | head -n1
}

# 进程当前监听的所有端口（逗号分隔）
pid_listen_ports() {
  local pid="${1:-}"
  [ -n "$pid" ] || return 0
  ss -lntp 2>/dev/null | awk -v p="pid=$pid" '
    index($0, p ",") || index($0, p ")") {
      n = split($4, a, ":")
      if (n > 1) print a[n]
    }' | sort -u | paste -sd ',' -
}

pid_is_repo_root() {
  local pid="${1:-}" cwd
  cwd="$(pid_cwd "$pid")"
  [ -n "$cwd" ] && [ "$cwd" = "$(readlink -f "$ROOT")" ]
}

report_port_mismatch() {
  local name="$1" pid="$2" ports="$3" port="$4" env_name="$5" default_port="$6"
  echo "  ✗ $name 进程 $pid 正在监听 :$ports，但当前脚本期待 :$port"
  if [ "$port" != "$default_port" ]; then
    echo "    检测到环境变量 $env_name=$port（默认 $default_port），可能来自旧终端/旧工作区；"
    echo "    如非有意指定，请先 unset $env_name 再重试（或先执行 $0 stop）"
  else
    echo "    请检查端口占用或先执行 $0 stop"
  fi
}

pid_cwd() {
  [ -n "${1:-}" ] && readlink -f "/proc/$1/cwd" 2>/dev/null || true
}

pid_cmdline() {
  [ -n "${1:-}" ] && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null || true
}

is_vite_pid() {
  local pid="$1"
  [ -n "$pid" ] && pid_cmdline "$pid" | grep -q "vite"
}

is_local_vite() {
  local pid="$1"
  is_vite_pid "$pid" || return 1
  [ "$(pid_cwd "$pid")" = "$(readlink -f "$ROOT/frontend")" ]
}

is_repo_vite() {
  local pid="$1"
  is_vite_pid "$pid" || return 1
  local cwd parent
  cwd="$(pid_cwd "$pid")"
  parent="$(dirname "$ROOT")"
  [ -n "$cwd" ] || return 1
  case "$cwd" in
    "$(readlink -f "$ROOT/frontend")") return 0 ;;
    "$parent"/Annotate_ag*/frontend) return 0 ;;
  esac
  return 1
}

stop_pid() {
  local pid="$1" name="${2:-进程}"
  echo "    · 停止 $name（pid $pid）"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.15
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "    · $name 未退出，强制结束"
    kill -9 "$pid" 2>/dev/null || true
  fi
}

wait_http() {
  local name="$1" url="$2" tries="${3:-180}"
  local i
  for ((i = 0; i < tries; i++)); do
    if curl -sf --max-time 1 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  echo "  ✗ $name 在 $((tries / 2)) 秒内没有就绪"
  return 1
}

start_api() {
  if curl -sf --max-time 1 "http://127.0.0.1:$API_PORT/health" >/dev/null 2>&1; then
    if is_running "$API_PID"; then
      echo "  · API 已在运行（pid $(cat "$API_PID")）"
    else
      echo "  · API 已在运行（端口 $API_PORT，未记录 PID）"
    fi
    return 0
  fi
  if is_running "$API_PID"; then
    local pid ports
    pid="$(cat "$API_PID")"
    if ! pid_is_repo_root "$pid"; then
      echo "  ! API pidfile 指向其它目录的进程（pid $pid，cwd=$(pid_cwd "$pid")），忽略并重新启动"
      rm -f "$API_PID"
    else
      ports="$(pid_listen_ports "$pid")"
      if [ -n "$ports" ] && [[ ",$ports," != *",$API_PORT,"* ]]; then
        report_port_mismatch "API" "$pid" "$ports" "$API_PORT" "API_PORT" "8010"
        return 1
      fi
      echo "  · API 已在启动中（pid $pid），等待端口 $API_PORT 就绪"
      return 0
    fi
  fi
  echo "  · 启动 API（Python import 约 10~15 秒）"
  PORT="$API_PORT" nohup "$ROOT/scripts/start_api.sh" \
    > "$LOG/api.log" 2>&1 &
  echo $! > "$API_PID"
}

start_worker() {
  if curl -sf --max-time 1 "http://127.0.0.1:$WORKER_PORT/health" >/dev/null 2>&1; then
    if is_running "$WORKER_PID"; then
      echo "  · Worker 已在运行（pid $(cat "$WORKER_PID")）"
    else
      echo "  · Worker 已在运行（端口 $WORKER_PORT，未记录 PID）"
    fi
    return 0
  fi
  if is_running "$WORKER_PID"; then
    local pid ports
    pid="$(cat "$WORKER_PID")"
    if ! pid_is_repo_root "$pid"; then
      echo "  ! Worker pidfile 指向其它目录的进程（pid $pid，cwd=$(pid_cwd "$pid")），忽略并重新启动"
      rm -f "$WORKER_PID"
    else
      ports="$(pid_listen_ports "$pid")"
      if [ -n "$ports" ] && [[ ",$ports," != *",$WORKER_PORT,"* ]]; then
        report_port_mismatch "Worker" "$pid" "$ports" "$WORKER_PORT" "WORKER_PORT" "9101"
        return 1
      fi
      echo "  · Worker 已在启动中（pid $pid），等待端口 $WORKER_PORT 就绪"
      return 0
    fi
  fi
  echo "  · 启动 Worker（Python import 约 10~15 秒）"
  nohup "$ROOT/scripts/start_worker.sh" --port "$WORKER_PORT" \
    > "$LOG/worker.log" 2>&1 &
  echo $! > "$WORKER_PID"
}

start_vision() {
  if ! vision_is_enabled; then
    echo "  · 视觉服务已禁用（VISION_ENABLED=${VISION_ENABLED:-false}）"
    return 0
  fi
  if curl -sf --max-time 1 "http://127.0.0.1:$VISION_PORT/health" >/dev/null 2>&1; then
    if is_running "$VISION_PID"; then
      echo "  · 视觉服务已在运行（pid $(cat "$VISION_PID")）"
    else
      echo "  · 视觉服务已在运行（端口 $VISION_PORT，未记录 PID）"
    fi
    return 0
  fi
  if is_running "$VISION_PID"; then
    local pid ports
    pid="$(cat "$VISION_PID")"
    if ! pid_is_repo_root "$pid"; then
      echo "  ! 视觉服务 pidfile 指向其它目录的进程（pid $pid，cwd=$(pid_cwd "$pid")），忽略并重新启动"
      rm -f "$VISION_PID"
    else
      ports="$(pid_listen_ports "$pid")"
      if [ -n "$ports" ] && [[ ",$ports," != *",$VISION_PORT,"* ]]; then
        report_port_mismatch "视觉服务" "$pid" "$ports" "$VISION_PORT" "VISION_PORT" "9102"
        return 1
      fi
      echo "  · 视觉服务已在启动中（pid $pid），等待端口 $VISION_PORT 就绪"
      return 0
    fi
  fi
  echo "  · 启动视觉服务（embedding 加载约 30 秒）"
  VISION_PORT="$VISION_PORT" nohup "$ROOT/scripts/start_vision.sh" \
    > "$LOG/vision.log" 2>&1 &
  echo $! > "$VISION_PID"
}

training_pid() {
  if is_running "$TRAINING_PID"; then
    cat "$TRAINING_PID"
    return 0
  fi
  local pid
  pid="$(pgrep -f "scripts/model_training_runner.py" 2>/dev/null | head -n1 || true)"
  [ -n "$pid" ] && { echo "$pid"; return 0; }
  return 1
}

start_training_runner() {
  local existing
  if existing="$(training_pid)"; then
    echo "$existing" > "$TRAINING_PID"
    echo "  · Training runner 已在运行（pid $existing）"
    return 0
  fi
  echo "  · 启动 Training runner（模型微调队列）"
  nohup "$WORKER_PY" "$ROOT/scripts/model_training_runner.py" --poll 5 \
    > "$LOG/training_runner.log" 2>&1 &
  echo $! > "$TRAINING_PID"
}

start_web() {
  if is_running "$WEB_PID"; then
    local existing
    existing="$(cat "$WEB_PID")"
    if is_local_vite "$existing" && [ "$(port_listener_pid "$WEB_PORT")" = "$existing" ]; then
      echo "  · 前端已在运行（pid $existing）"
      return 0
    fi
    # pidfile 里是一个已经退出或被复用的进程，不能拿它当依据
    rm -f "$WEB_PID"
  fi

  if curl -sf --max-time 1 "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1; then
    local owner owner_cwd
    owner="$(port_listener_pid "$WEB_PORT")"
    owner_cwd="$(pid_cwd "$owner")"
    if is_local_vite "$owner"; then
      echo "  · 前端已在运行（端口 $WEB_PORT，pid $owner）"
      echo "$owner" > "$WEB_PID"
      return 0
    fi
    if is_repo_vite "$owner"; then
      # 同一个仓库的另一个工作区（例如 practice/u1）的旧 dev server。
      # 保留它只会让用户继续看到旧代码，所以按约定停掉并让当前工作区接管端口。
      echo "  · 端口 $WEB_PORT 被旧前端占用：${owner_cwd:-未知目录}（pid $owner）"
      echo "    停止旧前端，启动当前工作区前端"
      stop_pid "$owner" "旧前端"
      for _ in $(seq 1 20); do
        [ -z "$(port_listener_pid "$WEB_PORT")" ] && break
        sleep 0.15
      done
      if [ -n "$(port_listener_pid "$WEB_PORT")" ]; then
        echo "  ✗ 端口 $WEB_PORT 仍被占用，无法启动当前前端"
        return 1
      fi
    else
      echo "  ✗ 端口 $WEB_PORT 被非 Vite 进程占用（pid ${owner:-未知}）"
      [ -n "$owner" ] && echo "    $(pid_cmdline "$owner")"
      echo "    请先停止该进程，或改用：WEB_PORT=5174 $0"
      return 1
    fi
  fi

  if [ ! -x "$ROOT/frontend/node_modules/.bin/vite" ]; then
    echo "  ✗ 找不到 frontend/node_modules，请先执行：cd frontend && npm install"
    return 1
  fi
  # --strictPort：端口没释放时直接失败，不再让 Vite 悄悄换端口，
  # 否则脚本打印的 URL 和用户实际打开的页面可能不是同一个。
  nohup bash -c "cd '$ROOT/frontend' && exec '$ROOT/frontend/node_modules/.bin/vite' --host 127.0.0.1 --port $WEB_PORT --strictPort" \
    > "$LOG/web.log" 2>&1 &
  echo $! > "$WEB_PID"
}

stop_one() {
  local name="$1" pidfile="$2"
  if ! is_running "$pidfile"; then
    rm -f "$pidfile"
    return 0
  fi
  local pid
  pid="$(cat "$pidfile")"
  echo "  · 停止 $name（pid $pid）"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.25
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "    （未退出，强制结束）"
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$pidfile"
}

status() {
  local ok=0
  if curl -sf --max-time 2 "http://127.0.0.1:$API_PORT/health" >/dev/null 2>&1; then
    echo "  ✓ API      http://127.0.0.1:$API_PORT"
  else
    echo "  ✗ API      未响应 (:$API_PORT)"; ok=1
  fi
  if curl -sf --max-time 2 "http://127.0.0.1:$WORKER_PORT/health" >/dev/null 2>&1; then
    echo "  ✓ Worker   http://127.0.0.1:$WORKER_PORT"
  else
    echo "  ✗ Worker   未响应 (:$WORKER_PORT)"; ok=1
  fi
  if ! vision_is_enabled; then
    echo "  - 视觉服务 已禁用（VISION_ENABLED=${VISION_ENABLED:-false}）"
  elif curl -sf --max-time 2 "http://127.0.0.1:$VISION_PORT/health" >/dev/null 2>&1; then
    echo "  ✓ Vision   http://127.0.0.1:$VISION_PORT"
  else
    echo "  ✗ Vision   未响应 (:$VISION_PORT)"; ok=1
  fi
  local tpid
  if tpid="$(training_pid)"; then
    echo "  ✓ Training runner（pid $tpid）"
  else
    echo "  ✗ Training runner 未运行"; ok=1
  fi
  if curl -sf --max-time 2 "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1; then
    local web_pid
    web_pid="$(port_listener_pid "$WEB_PORT")"
    if is_local_vite "$web_pid"; then
      echo "  ✓ 前端     http://127.0.0.1:$WEB_PORT（pid $web_pid）"
    elif [ -n "$web_pid" ]; then
      echo "  ! 前端     http://127.0.0.1:$WEB_PORT（外部进程 pid $web_pid：$(pid_cwd "$web_pid")）"
      ok=1
    else
      echo "  ! 前端     http://127.0.0.1:$WEB_PORT（未记录 PID）"
      ok=1
    fi
  else
    echo "  ✗ 前端     未响应 (:$WEB_PORT)"; ok=1
  fi
  return "$ok"
}

start_all() {
  echo "启动 Annotate_ag（API :$API_PORT / Worker :$WORKER_PORT / Vision :$VISION_PORT / 前端 :$WEB_PORT / Training runner）"
  local overrides=()
  [ "$API_PORT" != "8010" ] && overrides+=("API_PORT=$API_PORT")
  [ "$WORKER_PORT" != "9101" ] && overrides+=("WORKER_PORT=$WORKER_PORT")
  [ "$VISION_PORT" != "9102" ] && overrides+=("VISION_PORT=$VISION_PORT")
  [ "$WEB_PORT" != "5173" ] && overrides+=("WEB_PORT=$WEB_PORT")
  if [ "${#overrides[@]}" -gt 0 ]; then
    echo "  ! 端口被环境变量覆盖：${overrides[*]}（非有意指定请先 unset 对应变量再启动）"
  fi

  local failed=0 api_ok=0 worker_ok=0 vision_ok=0 web_ok=0
  if start_api; then api_ok=1; else failed=1; fi
  if start_worker; then worker_ok=1; else failed=1; fi
  if start_vision; then vision_ok=1; else failed=1; fi
  start_training_runner
  if start_web; then web_ok=1; else failed=1; fi

  echo "等待服务就绪（并行启动；视觉服务要加载 embedding，通常 20~40 秒）…"
  if [ "$api_ok" -eq 1 ]; then
    wait_http "API" "http://127.0.0.1:$API_PORT/health" 240 || failed=1
  fi
  if [ "$worker_ok" -eq 1 ]; then
    wait_http "Worker" "http://127.0.0.1:$WORKER_PORT/health" 240 || failed=1
  fi
  if vision_is_enabled && [ "$vision_ok" -eq 1 ]; then
    wait_http "Vision" "http://127.0.0.1:$VISION_PORT/health" 360 || failed=1
  fi
  if [ "$web_ok" -eq 1 ]; then
    wait_http "前端" "http://127.0.0.1:$WEB_PORT/" 240 || failed=1
  fi
  if ! training_pid >/dev/null; then
    echo "  ✗ Training runner 未启动"
    failed=1
  fi

  echo
  if [ "$failed" -ne 0 ]; then
    echo "有服务未就绪，最近的日志："
    [ -f "$LOG/api.log" ] && { echo "--- api.log ---"; tail -8 "$LOG/api.log"; }
    [ -f "$LOG/worker.log" ] && { echo "--- worker.log ---"; tail -8 "$LOG/worker.log"; }
    [ -f "$LOG/vision.log" ] && { echo "--- vision.log ---"; tail -12 "$LOG/vision.log"; }
    [ -f "$LOG/training_runner.log" ] && { echo "--- training_runner.log ---"; tail -8 "$LOG/training_runner.log"; }
    [ -f "$LOG/web.log" ] && { echo "--- web.log ---"; tail -8 "$LOG/web.log"; }
    return 1
  fi

  echo "全部就绪："
  echo "  工作台   http://localhost:$WEB_PORT"
  echo "  API      http://127.0.0.1:$API_PORT/health"
  echo "  Worker   http://127.0.0.1:$WORKER_PORT/health"
  if vision_is_enabled; then
    echo "  Vision   http://127.0.0.1:$VISION_PORT/health"
  fi
  echo "  Training runner 运行中"
  echo
  echo "日志：$LOG/{api,worker,vision,training_runner,web}.log"
  echo "停止：$0 stop    状态：$0 status"
}

case "${1:-start}" in
  start) start_all ;;
  stop)
    echo "停止 Annotate_ag"
    stop_one "前端" "$WEB_PID"
    stop_one "Training runner" "$TRAINING_PID"
    stop_one "Vision" "$VISION_PID"
    stop_one "Worker" "$WORKER_PID"
    stop_one "API" "$API_PID"
    ;;
  restart)
    "$0" stop
    sleep 1
    "$0" start
    ;;
  status) status ;;
  *)
    echo "用法：$0 [start|stop|restart|status]"
    exit 2
    ;;
esac

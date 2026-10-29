#!/usr/bin/env bash
# 一键启动 / 停止 / 查看 Annotate_ag 的三个进程。
#
# 用法：
#   ./scripts/start_all.sh           # 并行启动 API + GPU worker + 前端
#   ./scripts/start_all.sh status    # 查看健康状态
#   ./scripts/start_all.sh stop      # 停止由本脚本启动的进程
#   ./scripts/start_all.sh restart
#
# 三个服务并行启动，总耗时取决于最慢的一个（API/worker 在本机约 10~15 秒，
# 主要是 Python/FastAPI 的 import，不是模型加载）。日志与 PID 都在 data/ 下。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$ROOT/data/run"
LOG="$ROOT/data/logs"
mkdir -p "$RUN" "$LOG"

# 与后端一致：加载 .env（已 export 的变量优先）
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/.env"
  set +a
fi

API_PORT="${API_PORT:-8010}"
WORKER_PORT="${WORKER_PORT:-9101}"
WEB_PORT="${WEB_PORT:-5173}"

API_PID="$RUN/api.pid"
WORKER_PID="$RUN/worker.pid"
WEB_PID="$RUN/web.pid"

is_running() {
  local pidfile="$1"
  [ -f "$pidfile" ] || return 1
  local pid
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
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
  if is_running "$API_PID"; then
    echo "  · API 已在运行（pid $(cat "$API_PID")）"
    return 0
  fi
  if curl -sf --max-time 1 "http://127.0.0.1:$API_PORT/health" >/dev/null 2>&1; then
    echo "  · API 已在运行（端口 $API_PORT，未记录 PID）"
    return 0
  fi
  echo "  · 启动 API（Python import 约 10~15 秒）"
  PORT="$API_PORT" nohup "$ROOT/scripts/start_api.sh" \
    > "$LOG/api.log" 2>&1 &
  echo $! > "$API_PID"
}

start_worker() {
  if is_running "$WORKER_PID"; then
    echo "  · Worker 已在运行（pid $(cat "$WORKER_PID")）"
    return 0
  fi
  if curl -sf --max-time 1 "http://127.0.0.1:$WORKER_PORT/health" >/dev/null 2>&1; then
    echo "  · Worker 已在运行（端口 $WORKER_PORT，未记录 PID）"
    return 0
  fi
  echo "  · 启动 Worker（Python import 约 10~15 秒）"
  nohup "$ROOT/scripts/start_worker.sh" --port "$WORKER_PORT" \
    > "$LOG/worker.log" 2>&1 &
  echo $! > "$WORKER_PID"
}

start_web() {
  if is_running "$WEB_PID"; then
    echo "  · 前端已在运行（pid $(cat "$WEB_PID")）"
    return 0
  fi
  if curl -sf --max-time 1 "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1; then
    echo "  · 前端已在运行（端口 $WEB_PORT，未记录 PID）"
    return 0
  fi
  if [ ! -x "$ROOT/frontend/node_modules/.bin/vite" ]; then
    echo "  ✗ 找不到 frontend/node_modules，请先执行：cd frontend && npm install"
    return 1
  fi
  nohup bash -c "cd '$ROOT/frontend' && exec '$ROOT/frontend/node_modules/.bin/vite' --host 127.0.0.1 --port $WEB_PORT" \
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
  if curl -sf --max-time 2 "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1; then
    echo "  ✓ 前端     http://127.0.0.1:$WEB_PORT"
  else
    echo "  ✗ 前端     未响应 (:$WEB_PORT)"; ok=1
  fi
  return "$ok"
}

start_all() {
  echo "启动 Annotate_ag（API :$API_PORT / Worker :$WORKER_PORT / 前端 :$WEB_PORT）"
  start_api
  start_worker
  start_web

  echo "等待服务就绪（并行启动，通常 10~20 秒）…"
  local failed=0
  wait_http "API" "http://127.0.0.1:$API_PORT/health" 240 || failed=1
  wait_http "Worker" "http://127.0.0.1:$WORKER_PORT/health" 240 || failed=1
  wait_http "前端" "http://127.0.0.1:$WEB_PORT/" 240 || failed=1

  echo
  if [ "$failed" -ne 0 ]; then
    echo "有服务未就绪，最近的日志："
    [ -f "$LOG/api.log" ] && { echo "--- api.log ---"; tail -8 "$LOG/api.log"; }
    [ -f "$LOG/worker.log" ] && { echo "--- worker.log ---"; tail -8 "$LOG/worker.log"; }
    [ -f "$LOG/web.log" ] && { echo "--- web.log ---"; tail -8 "$LOG/web.log"; }
    return 1
  fi

  echo "全部就绪："
  echo "  工作台   http://localhost:$WEB_PORT"
  echo "  API      http://127.0.0.1:$API_PORT/health"
  echo "  Worker   http://127.0.0.1:$WORKER_PORT/health"
  echo
  echo "日志：$LOG/{api,worker,web}.log"
  echo "停止：$0 stop    状态：$0 status"
}

case "${1:-start}" in
  start) start_all ;;
  stop)
    echo "停止 Annotate_ag"
    stop_one "前端" "$WEB_PID"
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

#!/usr/bin/env bash
# 无 sudo 的用户级服务守护。
#
# 用于 GPU 机器上 ddc 用户没有 sudo、不能建 system 级 unit 的情况。
# 用 cron @reboot + 每分钟巡检来保证 API / worker / Vision / SSH 隧道在跑。
#
# 用法：
#   ./scripts/user_services.sh start    # 启动缺失的服务（幂等）
#   ./scripts/user_services.sh stop     # 停止 API/worker/Vision/隧道
#   ./scripts/user_services.sh restart  # 先 stop 再 start
#   ./scripts/user_services.sh status   # 查看端口/进程
#
# 需要的环境变量（可写进项目根目录 .env）：
#   TUNNEL_HOST=云服务器公网IP
#   TUNNEL_USER=tunnel                 # 默认 tunnel
#   TUNNEL_PORT=22                     # 云 SSH 端口，默认 22
#   TUNNEL_KEY=$HOME/.ssh/annotate_tunnel
#   API_PY / WORKER_PY / VISION_PY     # 不写则用下面的默认值
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$ROOT/data/run"
LOG="$ROOT/data/logs"
mkdir -p "$RUN" "$LOG"

# 与后端一致：加载 .env（已 export 的同名变量优先）
# shellcheck source=scripts/load_env.sh
. "$ROOT/scripts/load_env.sh"
load_env_file "$ROOT/.env"

pick_python() {
  local cand
  for cand in "$@"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

if [ -z "${API_PY:-}" ]; then
  API_PY="$(pick_python \
    "$ROOT/.venv-mem0/bin/python" \
    "$ROOT/.venv/bin/python" \
    "/home/ddc/miniconda3/envs/annotate_ag/bin/python" \
    "$HOME/miniconda3/envs/annotate_ag/bin/python" \
    "$HOME/anaconda3/envs/annotate_ag/bin/python" \
    "/opt/conda/envs/annotate_ag/bin/python" || true)"
fi
if [ -z "${WORKER_PY:-}" ]; then
  WORKER_PY="$(pick_python \
    "$ROOT/.venv-worker/bin/python" \
    "/home/ddc/miniconda3/envs/drop/bin/python" \
    "$HOME/miniconda3/envs/drop/bin/python" \
    "$HOME/anaconda3/envs/drop/bin/python" \
    "/opt/conda/envs/drop/bin/python" || true)"
fi
if [ -z "${VISION_PY:-}" ]; then
  VISION_PY="${WORKER_PY:-}"
fi
export API_PY WORKER_PY VISION_PY
export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin:${PATH:-}"

VISION_ENABLED="${VISION_ENABLED:-true}"
TUNNEL_HOST="${TUNNEL_HOST:-}"
TUNNEL_USER="${TUNNEL_USER:-tunnel}"
TUNNEL_PORT="${TUNNEL_PORT:-22}"
TUNNEL_KEY="${TUNNEL_KEY:-$HOME/.ssh/annotate_tunnel}"

vision_is_enabled() {
  case "${VISION_ENABLED:-true}" in
    1|true|TRUE|True|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

port_open() {
  ss -lnt 2>/dev/null | grep -q "127.0.0.1:$1 "
}

port_pid() {
  ss -lntp 2>/dev/null \
    | grep -F "127.0.0.1:$1 " \
    | sed -n 's/.*pid=\([0-9]\+\).*/\1/p' \
    | head -n1
}

tunnel_alive() {
  pgrep -f "ssh -N .*127.0.0.1:18010:127.0.0.1:8010" >/dev/null 2>&1
}

start_api() {
  if port_open 8010; then
    echo "· API 已在运行（8010）"
    return 0
  fi
  echo "· 启动 API"
  nohup "$ROOT/scripts/start_api.sh" >>"$LOG/api.log" 2>&1 &
  echo $! >"$RUN/api.pid"
}

start_worker() {
  if port_open 9101; then
    echo "· Worker 已在运行（9101）"
    return 0
  fi
  echo "· 启动 Worker"
  nohup "$ROOT/scripts/start_worker.sh" --port 9101 >>"$LOG/worker.log" 2>&1 &
  echo $! >"$RUN/worker.pid"
}

start_vision() {
  if ! vision_is_enabled; then
    echo "· Vision 已禁用（VISION_ENABLED=$VISION_ENABLED）"
    return 0
  fi
  if port_open 9102; then
    echo "· Vision 已在运行（9102）"
    return 0
  fi
  echo "· 启动 Vision"
  nohup "$ROOT/scripts/start_vision.sh" >>"$LOG/vision.log" 2>&1 &
  echo $! >"$RUN/vision.pid"
}

training_alive() {
  pgrep -f "scripts/model_training_runner.py" >/dev/null 2>&1
}

start_training_runner() {
  if training_alive; then
    echo "· Training runner 已在运行"
    return 0
  fi
  if [ -z "${WORKER_PY:-}" ] || [ ! -x "$WORKER_PY" ]; then
    echo "· 跳过 Training runner：找不到 Worker Python（运行 python3 scripts/quickstart.py）"
    return 1
  fi
  echo "· 启动 Training runner（模型记忆阶段 4）"
  nohup "$WORKER_PY" "$ROOT/scripts/model_training_runner.py" --poll 5 \
    >>"$LOG/training_runner.log" 2>&1 &
  echo $! >"$RUN/training_runner.pid"
}

start_tunnel() {
  if [ -z "$TUNNEL_HOST" ]; then
    echo "· TUNNEL_HOST 未设置，跳过 SSH 隧道"
    return 0
  fi
  if tunnel_alive; then
    echo "· SSH 隧道已在运行"
    return 0
  fi
  echo "· 启动 SSH 隧道 -> $TUNNEL_USER@$TUNNEL_HOST:$TUNNEL_PORT"
  nohup ssh -N \
    -p "$TUNNEL_PORT" \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o BatchMode=yes \
    -i "$TUNNEL_KEY" \
    -R 127.0.0.1:18010:127.0.0.1:8010 \
    "$TUNNEL_USER@$TUNNEL_HOST" >>"$LOG/tunnel.log" 2>&1 &
  echo $! >"$RUN/tunnel.pid"
}

# 停止一个服务：优先 pidfile，其次按端口找 PID，最后按进程名兜底。
# 这样手工启动/start_all.sh 启动的进程也能停掉。
stop_one() {
  local name="$1" pidfile="$2" port="${3:-}" pattern="${4:-}"
  local pid=""

  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile" 2>/dev/null || true)"
  fi
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    echo "· 停止 $name（pid $pid）"
    kill "$pid" 2>/dev/null || true
  elif [ -n "$port" ] && port_open "$port"; then
    pid="$(port_pid "$port")"
    if [ -n "$pid" ]; then
      echo "· 停止 $name（端口 $port，pid $pid）"
      kill "$pid" 2>/dev/null || true
    fi
  fi

  if [ -n "$pid" ]; then
    for _ in 1 2 3 4 5; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "  未退出，强制结束 $pid"
      kill -9 "$pid" 2>/dev/null || true
    fi
  fi

  if [ -n "$pattern" ]; then
    pkill -f "$pattern" 2>/dev/null || true
  fi
  rm -f "$pidfile"
}

stop_all() {
  # 先断隧道，避免公网入口继续转发
  stop_one "SSH 隧道" "$RUN/tunnel.pid" "" \
    "ssh -N .*127.0.0.1:18010:127.0.0.1:8010"
  stop_one "API" "$RUN/api.pid" 8010 "uvicorn annotate_ag.main:app"
  stop_one "Worker" "$RUN/worker.pid" 9101 "python.*-m worker\.server"
  stop_one "Vision" "$RUN/vision.pid" 9102 "worker/vision_server\.py"
  stop_one "Training" "$RUN/training_runner.pid" "" "scripts/model_training_runner\.py"
}

status() {
  printf '%-8s %s\n' "API" "$(port_open 8010 && echo '127.0.0.1:8010 ✓' || echo '未运行')"
  printf '%-8s %s\n' "Worker" "$(port_open 9101 && echo '127.0.0.1:9101 ✓' || echo '未运行')"
  printf '%-8s %s\n' "Vision" "$(port_open 9102 && echo '127.0.0.1:9102 ✓' || echo '未运行/禁用')"
  printf '%-8s %s\n' "Training" "$(training_alive && echo '运行中 ✓' || echo '未运行')"
  printf '%-8s %s\n' "Tunnel" "$(tunnel_alive && echo '18010 ✓' || echo '未运行')"
  if [ -f "$RUN/tunnel.pid" ]; then
    echo "tunnel pid: $(cat "$RUN/tunnel.pid")"
  fi
}

case "${1:-start}" in
  start)
    start_api
    start_worker
    start_vision
    start_training_runner
    start_tunnel
    ;;
  status)
    status
    ;;
  stop)
    stop_all
    echo
    status
    ;;
  restart)
    stop_all
    sleep 1
    start_api
    start_worker
    start_vision
    start_training_runner
    start_tunnel
    echo
    status
    ;;
  *)
    echo "用法: $0 {start|stop|restart|status}" >&2
    exit 2
    ;;
esac

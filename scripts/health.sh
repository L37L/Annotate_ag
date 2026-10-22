#!/usr/bin/env bash
# 检查 API 与 Worker 是否在跑，并打印关键状态。
#
# 把 curl 收敛到一个脚本里，好处是权限白名单只需要一条规则，
# 而且**只访问本机端口**——不必为了查健康状态放开任意外网请求。
set -uo pipefail

API="${API:-http://127.0.0.1:8010}"
WORKER="${WORKER:-http://127.0.0.1:9101}"

PY=/home/ddc/miniconda3/envs/drop/bin/python

# 端口上「有响应」不等于「是我们的服务」：本机有别的项目也占着 8000，
# 返回的是 FastAPI 的 {"detail":"Not Found"}。所以必须校验响应内容里
# 确实有我们自己的字段，否则会把别人的服务当成自己的报「正常」。
probe() {
    local name="$1" url="$2" expect="$3"
    local body
    body=$(curl -s --max-time 5 "$url" 2>/dev/null)
    if [ -z "$body" ]; then
        echo "❌ $name 不可达（$url）"
        return 1
    fi
    if ! echo "$body" | grep -q "\"$expect\""; then
        echo "⚠️  $name 端口有响应，但不是我们的服务（缺少字段 \"$expect\"）"
        echo "    可能是其他程序占用了端口。响应片段：$(echo "$body" | head -c 200)"
        return 1
    fi
    echo "✅ $name 正常（$url）"
    echo "$body" | "$PY" -m json.tool 2>/dev/null | sed 's/^/    /' || echo "    $body"
    return 0
}

rc=0
probe "API" "$API/health" "app" || rc=1
echo
probe "Worker" "$WORKER/health" "worker_id" || rc=1

echo
echo "--- Worker 可见的 GPU ---"
curl -s --max-time 5 "$WORKER/gpus" 2>/dev/null \
    | "$PY" -c "
import json,sys
try:
    for g in json.load(sys.stdin).get('gpus', []):
        print('   ', g.get('describe',''))
except Exception:
    print('    （worker 未运行）')
" 2>/dev/null || echo "    （worker 未运行）"

exit $rc

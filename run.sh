#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--rebuild" ]] || [[ ! -f web/dist/index.html ]]; then
  echo "🔨 构建 Vue 3 + DouUI 前端..."
  (cd frontend && npm run build)
  echo "🔨 编译 Go 服务端二进制..."
  go build -o learn-platform-douui .
elif [[ ! -x ./learn-platform-douui ]]; then
  echo "🔨 编译 Go 服务端二进制..."
  go build -o learn-platform-douui .
fi

if [[ "${1:-}" == "--rebuild" ]]; then
  shift
fi

exec ./learn-platform-douui "$@"

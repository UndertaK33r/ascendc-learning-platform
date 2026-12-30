#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--rebuild" ]] || [[ ! -f web/dist/index.html ]]; then
  echo "构建前端..."
  (cd frontend && npm run build)
  echo "编译服务端..."
  go build -o learn-platform-douui ./cmd/server
elif [[ ! -x ./learn-platform-douui ]]; then
  echo "编译服务端..."
  go build -o learn-platform-douui ./cmd/server
fi

if [[ "${1:-}" == "--rebuild" ]]; then
  shift
fi

exec ./learn-platform-douui "$@"

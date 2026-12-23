#!/usr/bin/env bash
# 用法：bash run.sh            跑完整測試（中斷後再執行同一行就會接著跑）
#       bash run.sh --limit 2  先用 2 組配對試跑
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "找不到 uv。請先依 README 的「第一次準備」安裝。" >&2
  exit 1
fi
CMD=(uv run --frozen --no-dev python -m banklab "$@")
# macOS 閒置睡眠會讓請求卡住並被誤記成逾時，所以跑的時候不讓它睡。
if command -v caffeinate >/dev/null 2>&1; then
  exec caffeinate -i "${CMD[@]}"
fi
exec "${CMD[@]}"

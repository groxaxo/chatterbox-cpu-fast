#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .env ]]; then
  set -a
  source ./.env
  set +a
fi

exec python chatterbox_cpu_fast_v3.py \
  --serve \
  --host 0.0.0.0 \
  --port 8000 \
  --provider "${PROVIDER:-cpu}" \
  --lm "${LM_VARIANT:-q4}" \
  --cache-dir "${CACHE_DIR:-./cb_cache}"

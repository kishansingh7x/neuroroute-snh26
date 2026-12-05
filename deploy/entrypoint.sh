#!/bin/sh
# Point the mutable state (SQLite traces/cache/bandit, embedded Qdrant index) at the persistent volume.
# Every other setting comes from backend/config.json unchanged.
set -eu
STATE_DIR="${NEUROROUTE_STATE_DIR:-/app/state}"
mkdir -p "$STATE_DIR"
python - "$STATE_DIR" <<'PY'
import json, sys
from pathlib import Path
state = Path(sys.argv[1])
cfg = json.loads(Path("backend/config.json").read_text(encoding="utf-8"))
cfg["cache"]["sqlite_path"] = str(state / "traces.db")
cfg["rag"]["qdrant_path"] = str(state / "qdrant_db")
(state / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PY
export NEUROROUTE_CONFIG_PATH="$STATE_DIR/config.json"
exec "$@"

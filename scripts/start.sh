#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENARIO="${1:-}"
TRACE_SCENARIO="${SCENARIO:-${TRACE_SCENARIO:-interactive}}"
export TRACE_SCENARIO
cd "$ROOT_DIR"

case "$SCENARIO" in
  ""|readiness|missing-config|service-selector|healthy) ;;
  *)
    echo "Usage: ./scripts/start.sh [readiness|missing-config|service-selector|healthy]" >&2
    exit 2
    ;;
esac

if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  echo "Docker Desktop must be installed and running." >&2
  exit 1
fi
if [[ ! -f .env ]]; then
  echo "Missing .env. Create it from .env.example and add OPENAI_API_KEY and API_TOKEN." >&2
  exit 1
fi
if [[ ! -f .credentials/reader.yaml || ! -f .credentials/writer.yaml ]]; then
  echo "Demo credentials are missing. Run ./scripts/demo.sh readiness once to set up the demo." >&2
  exit 1
fi

# Supplying a scenario is an explicit request to reset the local test workload.
if [[ -n "$SCENARIO" ]]; then
  docker compose run --rm setup scenario "$SCENARIO"
fi

# Reuse the local backend. This command does not rebuild images, refresh tokens,
# or change the active Kubernetes scenario unless one was explicitly selected above.
docker compose up -d --wait qdrant agent
docker compose run --rm cli chat

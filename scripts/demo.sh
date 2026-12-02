#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLUSTER_NAME="kube-agent-personal"
SCENARIO="${1:-readiness}"

case "$SCENARIO" in
  readiness|missing-config|service-selector|healthy) ;;
  *) echo "Usage: ./scripts/demo.sh [readiness|missing-config|service-selector|healthy]" >&2; exit 2 ;;
esac

cd "$ROOT_DIR"

if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  echo "Docker Desktop must be installed and running." >&2
  exit 1
fi
if ! command -v kind >/dev/null 2>&1; then
  echo "kind is missing. Install it once with: brew install kind" >&2
  exit 1
fi
if [[ ! -f .env ]]; then
  echo "Missing .env. Copy .env.example to .env and add OPENAI_API_KEY and API_TOKEN." >&2
  exit 1
fi

mkdir -p .credentials
chmod 700 .credentials

if ! kind get clusters | grep -Fxq "$CLUSTER_NAME"; then
  kind create cluster \
    --name "$CLUSTER_NAME" \
    --image kindest/node:v1.34.0 \
    --kubeconfig .credentials/admin-host.yaml
fi

kind get kubeconfig --internal --name "$CLUSTER_NAME" > .credentials/admin.yaml
chmod 600 .credentials/admin*.yaml

docker compose build agent setup
docker build -t kube-agent-demo:local demo
kind load docker-image kube-agent-demo:local --name "$CLUSTER_NAME"

docker compose run --rm setup bootstrap
docker compose run --rm setup rbac
docker compose run --rm setup scenario "$SCENARIO"
docker compose up -d --wait qdrant agent
docker compose run --rm cli doctor

echo "Scenario '$SCENARIO' is ready. Starting chat; type /exit to leave."
TRACE_SCENARIO="$SCENARIO" ./scripts/start.sh

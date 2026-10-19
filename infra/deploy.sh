#!/usr/bin/env bash
# Deploy / update Sensor Fusion Lab on the server.
#   Run as root on the server:  cd /opt/sensor-fusion-lab && infra/deploy.sh
set -euo pipefail

APP_DIR=/opt/sensor-fusion-lab
COMPOSE=(podman-compose -f compose.yaml -f infra/compose.prod.yaml)
IMAGE=localhost/sensor-fusion-lab:latest

cd "$APP_DIR"
# One deploy on the whole server, of this or any other project, manual or from CI: two
# image builds at once do not fit in memory and the OOM killer takes one of them. Every
# deploy on the host takes this same lock
exec 9>/run/lock/dovbeta-deploy.lock
if ! flock -n 9; then
  echo ">>> Another deploy is running on the server, waiting up to 30 min..."
  flock -w 1800 9 || { echo "Gave up waiting for the other deploy" >&2; exit 1; }
fi

git pull --ff-only

# Build outside podman-compose: podman's isolated build network breaks pip/npm
# registry lookups on this host, so build with the host network.
podman build --network=host --target runtime -t "$IMAGE" -f Containerfile .

"${COMPOSE[@]}" down || true
for attempt in 1 2 3; do
  if timeout 180 "${COMPOSE[@]}" up -d; then break; fi
  echo "podman-compose up failed (attempt $attempt), retrying..."
  sleep 5
done

echo "Waiting for the app to become healthy..."
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null; then echo "app is up"; break; fi
  sleep 2
done
curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null || { echo "app did not become healthy" >&2; exit 1; }

# Sync the Caddy site file; reload Caddy only when it changed.
if ! cmp -s infra/sfl.caddy /etc/caddy/conf.d/sfl.caddy; then
  cp infra/sfl.caddy /etc/caddy/conf.d/sfl.caddy
  caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
  systemctl reload caddy
  echo "Caddy reloaded"
fi

podman image prune -f >/dev/null || true
echo "Deployed $(git rev-parse --short HEAD)"

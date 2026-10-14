#!/usr/bin/env bash
# One-time, idempotent setup of Sensor Fusion Lab on the shared dovbeta.com host
# (Podman, podman-compose and Caddy are already installed there).
#   Run as root on the server:  bash infra/setup-server.sh
set -euo pipefail

APP_DIR=/opt/sensor-fusion-lab
AUTH_FILE=/etc/caddy/sfl-auth.conf
CREDENTIALS=/root/sfl-credentials.txt
USER_NAME=lab

cd "$APP_DIR"
mkdir -p artifacts
chown 1000:1000 artifacts   # the container runs as uid 1000 ("app")

if [[ ! -f "$AUTH_FILE" ]]; then
  password="$(head -c 24 /dev/urandom | base64 | tr -d '/+=' | head -c 24)"
  hash="$(caddy hash-password --plaintext "$password")"
  printf 'basic_auth {\n\t%s %s\n}\n' "$USER_NAME" "$hash" > "$AUTH_FILE"
  chmod 640 "$AUTH_FILE"
  chgrp caddy "$AUTH_FILE" 2>/dev/null || true
  printf 'https://sfl.dovbeta.com\nuser: %s\npassword: %s\n' "$USER_NAME" "$password" > "$CREDENTIALS"
  chmod 600 "$CREDENTIALS"
  echo "Basic-auth credentials written to $CREDENTIALS"
else
  echo "Basic-auth file $AUTH_FILE already exists - keeping it"
fi

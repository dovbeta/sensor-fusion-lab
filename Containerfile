# Sensor Fusion Lab - Streamlit app image (CPU only).
#
# Stages:
#   runtime - production-like image: app code baked in, runtime deps only.
#   dev     - runtime + pytest; used by compose.dev.yaml, which bind-mounts
#             the source so code changes need no rebuild.
#
# Build directly:  podman build -t sensor-fusion-lab:latest --target runtime .

ARG PYTHON_IMAGE=docker.io/library/python:3.12-slim-bookworm

FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONPATH=/app/src:/app \
    SFL_ARTIFACTS_DIR=/app/artifacts

WORKDIR /app

# Dependencies first: this layer is cached until the lock file changes.
COPY requirements.lock ./
RUN pip install -r requirements.lock

# Unprivileged user. UID 1000 matches the default user inside WSL/Linux,
# which keeps bind-mounted artifact files owned by you.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/artifacts \
    && chown app:app /app/artifacts

COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app .streamlit ./.streamlit
COPY --chown=app:app src ./src
COPY --chown=app:app ui ./ui
COPY --chown=app:app app_pages ./app_pages
COPY --chown=app:app configs ./configs
COPY --chown=app:app app.py ./
COPY --chown=app:app infra/healthcheck.py ./healthcheck.py

USER app
EXPOSE 8501
VOLUME ["/app/artifacts"]

# Health check is defined in compose.yaml: Podman's default OCI image format
# does not store a Containerfile HEALTHCHECK.

# 0.0.0.0 inside the container; the host side is restricted to 127.0.0.1 in compose.yaml.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]


FROM runtime AS dev
USER root
COPY requirements-dev.lock ./
RUN pip install -r requirements-dev.lock
COPY --chown=app:app tests ./tests
USER app

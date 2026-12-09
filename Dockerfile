# syntax=docker/dockerfile:1

# Define Python version as an argument
ARG PYTHON_VERSION=3.14

## Builder image with python and uv
FROM python:${PYTHON_VERSION}-slim AS builder
# Pinned to the 0.13 line (matches uv_build>=0.13.10,<0.14 in pyproject.toml)
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
RUN <<EOF
    uv --version
    python --version
EOF

ENV \
    UV_CACHE_DIR=/cache \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LOCKED=1 \
    UV_PROJECT_ENVIRONMENT=/app

# Install only the dependencies into /app.
# The project itself is not installed: the app runs straight from src/
# (gui.py and its pages import `assistant.*`, `ui.*` and `views/` relative to src/), so only the libraries are needed.
#
# `UV_LOCKED=1` - makes sure the uv.lock file is in sync with `pyproject.toml`
# `UV_PROJECT_ENVIRONMENT=/app` - installs the environment into /app
RUN --mount=type=cache,target=/cache \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --no-dev --no-install-project


## Runtime image
FROM python:${PYTHON_VERSION}-slim

# Dependencies from the builder
COPY --from=builder /app/ /app/
ENV PATH=/app/bin:$PATH

# Application code - run from src/ so `from assistant... import ...` works
COPY src/ /src/
WORKDIR /src

ENV PYTHONUNBUFFERED=1

EXPOSE 8501

# "::" listens on IPv6 and IPv4, so http://localhost:8501 works on the host
# (localhost resolves to ::1 first; binding only 0.0.0.0 makes it reset)
ENTRYPOINT ["streamlit", "run", "gui.py", \
    "--server.address=::", \
    "--server.port=8501", \
    "--server.headless=true"]

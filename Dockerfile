FROM python:3.11-slim-bookworm

# The Azure Speech SDK needs OpenSSL, CA certificates, and ALSA at runtime on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libssl3 libasound2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY src ./src
COPY web ./web
RUN uv sync --frozen --no-default-groups

RUN useradd --create-home lahja && mkdir -p /data && chown lahja /data
USER lahja

ENV DATABASE_URL=sqlite:////data/lahja.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "lahja.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /usr/local/bin/

WORKDIR /app

# Install dependencies first for better layer caching.
# Includes the dev group (pytest/ruff/mypy): this single image is used both to run the
# app and, via `make test`/`make lint`, to run tests and lint inside the same container.
# A Day-2+ improvement would split this into separate dev/runtime images to keep the
# production image slim.
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-install-project --all-groups || uv sync --no-install-project --all-groups

COPY . .

ENV PATH="/opt/venv/bin:${PATH}"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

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

ENV PATH="/opt/venv/bin:${PATH}"

# tiktoken fetches its BPE file from the network the first time an encoding is
# used. Baking it in at build time means neither a container nor CI ever needs
# egress to count tokens - and a token count is on the critical path of every
# ingestion job, so a network failure there would fail real work.
# litellm downloads its model-cost map from GitHub on first use unless told to use
# the copy it already ships (~21s of cold start, and a hard dependency on GitHub
# being reachable from every worker).
ENV LITELLM_LOCAL_MODEL_COST_MAP=True

ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
RUN mkdir -p "${TIKTOKEN_CACHE_DIR}" \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base').encode('warm the cache')"

# The ONNX cross-encoder used for reranking, baked in at build time.
#
# Same reasoning as the tiktoken cache above: a chat request must not depend on
# huggingface.co being reachable, and CI must not download 90 MB per job. The
# model is ~22 MB; fastembed caches it under this directory and finds it there at
# runtime because FASTEMBED_CACHE_PATH points at it.
ENV FASTEMBED_CACHE_PATH=/opt/fastembed-cache
ENV HF_HUB_DISABLE_TELEMETRY=1
RUN mkdir -p "${FASTEMBED_CACHE_PATH}" \
    && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2').rerank('warm', ['warm the cache'])"

COPY . .

# Uploaded originals live here, on the `uploads` named volume shared with the
# worker. Created (and owned) at build time so neither service has to mkdir the
# mount root at runtime.
RUN mkdir -p /data/uploads

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

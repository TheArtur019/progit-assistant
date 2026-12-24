# syntax=docker/dockerfile:1

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/artifacts/huggingface \
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app

# git нужен для scripts/fetch_corpus.py; ca-certificates — для HTTPS-загрузок моделей и корпуса.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY scripts ./scripts
COPY data/eval ./data/eval
COPY data/processed ./data/processed
COPY results/reference ./results/reference

RUN uv sync --frozen --no-dev

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py"]

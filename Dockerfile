FROM ghcr.io/astral-sh/uv:0.9.26 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends graphviz && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH" RERANKER_CACHE=/opt/flashrank TIKTOKEN_CACHE_DIR=/opt/tiktoken EMBEDDING_CACHE=/opt/fastembed
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --no-dev
RUN .venv/bin/python -c "from flashrank import Ranker; Ranker(model_name='ms-marco-TinyBERT-L-2-v2', cache_dir='/opt/flashrank')"
RUN .venv/bin/python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
RUN .venv/bin/python -m kube_agent.embeddings
COPY runbooks ./runbooks
COPY evaluations ./evaluations
RUN mkdir /data && chown 65532:65532 /data && chmod -R a+rX /opt/flashrank /opt/fastembed
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"]
CMD ["uvicorn", "kube_agent.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--ws-max-size", "8192"]

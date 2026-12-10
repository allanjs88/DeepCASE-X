FROM docker.io/library/node:22-bookworm-slim AS web
WORKDIR /build
RUN npm install --global pnpm@10.33.0
COPY web/package.json web/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY web/ ./
RUN pnpm build

FROM docker.io/library/python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DEEPCASE_REVIEW_MODE=exp1 \
    DEEPCASE_TRAINING_DIR=/artifacts/training \
    DEEPCASE_WEB_DIR=/app/web
WORKDIR /app
COPY requirements/ /app/requirements/
COPY api/ /app/api/
RUN pip install -c /app/requirements/constraints-python312-cpu.txt /app/api \
    && useradd --uid 10001 --create-home review
COPY --from=web /build/dist/ /app/web/
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/ready', timeout=3)"
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

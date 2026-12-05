FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DEEPCASE_CLUSTERS_DIR=/artifacts/hybrid \
    DEEPCASE_RESULTS_DIR=/artifacts/baseline/evaluation
WORKDIR /app
COPY requirements/ /app/requirements/
COPY api/ /app/api/
RUN pip install -c /app/requirements/constraints-python312-cpu.txt /app/api
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

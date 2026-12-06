FROM docker.io/library/python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DEEPCASE_EXPERIMENT=gnn-exp1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements/ /app/requirements/
COPY deepcase/ /app/deepcase/
RUN pip install torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132 \
    && pip install -c /app/requirements/constraints-python312-cu132.txt "/app/deepcase[plots]"
COPY deployment/sagemaker/entrypoint.py /app/entrypoint.py
ENTRYPOINT ["python", "/app/entrypoint.py"]
CMD ["train"]

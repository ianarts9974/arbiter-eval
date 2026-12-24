FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ARBITER_DB_PATH=/data/arbiter.db

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    mkdir -p /data

EXPOSE 8000

CMD ["arbiter", "serve", "--host", "0.0.0.0", "--port", "8000", "--db", "/data/arbiter.db", "--no-open"]

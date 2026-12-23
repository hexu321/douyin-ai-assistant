FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY static ./static

RUN pip install --no-cache-dir .

ENV DOUYIN_AI_HOST=0.0.0.0 \
    DOUYIN_AI_PORT=8000 \
    DOUYIN_AI_DB_PATH=/app/data/knowledge.db

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "douyin_ai.api:app", "--host", "0.0.0.0", "--port", "8000"]

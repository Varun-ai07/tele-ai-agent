FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STATE_DB_PATH=/app/data/state.sqlite3

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY tele_ai_agent ./tele_ai_agent
COPY main.py ./
RUN pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 bot \
    && mkdir -p /app/data \
    && chown -R bot:bot /app
USER bot

CMD ["python", "main.py"]

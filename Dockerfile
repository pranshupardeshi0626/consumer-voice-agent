FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

RUN pip install --no-cache-dir uv==0.13.10
WORKDIR /app

# Dependencies come from uv.lock and stay cached until it changes
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY src ./src
COPY sql ./sql
COPY migrations ./migrations
COPY scripts ./scripts
RUN uv sync --frozen --no-dev --no-editable --no-cache

RUN useradd --create-home appuser
USER appuser

# Each service in docker-compose.yml sets its own command
CMD ["uvicorn", "cva.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

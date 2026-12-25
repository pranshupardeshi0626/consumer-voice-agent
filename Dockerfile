FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Copy packaging metadata + source + SQL + CLI scripts
COPY pyproject.toml ./
COPY src ./src
COPY sql ./sql
COPY scripts ./scripts

# Install the package (runtime dependencies only)
RUN pip install --upgrade pip && pip install .

# Create non-root runtime user
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

# Default command overridden per service in docker-compose.yml
CMD ["uvicorn", "cva.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

# 1. Base image: a tiny Linux with Python pre-installed
FROM python:3.12-slim

# 2. Don't write .pyc files; show logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app

# 3. Install dependencies FIRST (this layer is cached until pyproject.toml changes)
COPY pyproject.toml .
RUN mkdir -p src/churn && touch src/churn/__init__.py \
    && pip install --no-cache-dir -e .

# 4. Copy the real code and config (changes often, so it comes last)
COPY src/ src/
COPY config.yaml .

# 5. Run as a non-root user (security best practice)
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# 6. Default command: train the model
CMD ["python", "-m", "churn.train", "--config", "config.yaml"]
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency specification first for layer caching
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e .

# Download NLTK data
COPY scripts/download_nltk_data.py scripts/
RUN python scripts/download_nltk_data.py

# Copy application code
COPY app/ app/

# Copy trained artifacts if present
COPY app/ml/artifacts/ app/ml/artifacts/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

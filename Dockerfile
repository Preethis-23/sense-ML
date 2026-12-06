# Use Python 3.11 slim image for a lightweight production build
FROM python:3.11-slim as builder

WORKDIR /app

# Install system dependencies needed for compiling some python wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install dependencies into a virtual environment or user space
RUN pip install --no-cache-dir --user -r requirements.txt

# --- Final Production Image ---
FROM python:3.11-slim as runner

WORKDIR /app

# Copy installed dependencies from builder
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

# Install libpq for PostgreSQL connectivity
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Copy code modules
COPY api/ api/
COPY core/ core/
COPY db/ db/
COPY services/ services/
COPY tasks/ tasks/
COPY utils/ utils/
COPY assets/ assets/
COPY config.py config.py

# Expose FastAPI default port
EXPOSE 8000

# Set environment defaults
ENV PYTHONUNBUFFERED=1
ENV UPLOAD_DIR=/app/uploads

# Run uvicorn server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

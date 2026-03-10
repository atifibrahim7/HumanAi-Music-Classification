# Multi-stage Dockerfile for ARM64 and AMD64 support
# Optimized for Mac M4 (ARM64) but works on x86_64 as well

FROM python:3.10-slim AS base

# Set working directory
WORKDIR /app

# Install system dependencies for audio processing
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
# PyTorch will auto-detect architecture (ARM64 or x86_64)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/
COPY config.py .

# Copy working_dir (checkpoints are required, others are optional)
# Large files are excluded via .dockerignore
COPY working_dir/ ./working_dir/

# Create upload directory
RUN mkdir -p /tmp/uploads

# Expose port
EXPOSE 5002

# Set environment variables
ENV FLASK_APP=app
ENV FLASK_ENV=production
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5002/api/health')" || exit 1

# Copy run script
COPY run.py .

# Run Flask app
CMD ["python", "run.py"]


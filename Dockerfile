# 🔥 Lightweight base image
FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install minimal dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir --timeout 1000 -r requirements.txt

# Copy project
COPY . .

# Expose port
EXPOSE 7860

# 🚀 NO API KEYS HERE (IMPORTANT)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
# Task 4 – Docker image for the prediction API
FROM python:3.13-slim

# no .pyc files, and print logs immediately (so `docker logs` shows them live)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /service

# 1) install the dependencies first (this layer is cached when only the code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) copy the API code and the trained models
COPY app/ app/
COPY models/ models/

EXPOSE 5000

# gunicorn = production web server; access log and app log go to stdout -> `docker logs`
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--access-logfile", "-", "app.app:app"]

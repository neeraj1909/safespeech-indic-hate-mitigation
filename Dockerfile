FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY src /app/src
COPY scripts /app/scripts

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 && \
    pip install --no-cache-dir .

EXPOSE 8000

CMD ["python", "scripts/run_api.py", "--classifier-path", "/models/classifier", "--mlm-path", "/models/mlm", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Create non-root user and local storage directory
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser \
    && mkdir -p /app/storage && chown -R appuser:appgroup /app

COPY agent-service/requirements.txt agent-service/requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock onnxruntime==1.32.0
ENV PYTHONPATH=/opt/dermaguard
COPY ml/data_loading.py ml/runtime.py /opt/dermaguard/ml/
COPY --chown=appuser:appgroup agent-service/app ./app
COPY --chown=appuser:appgroup agent-service/main.py .
RUN python -c "import onnxruntime, ml.runtime"

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request, sys; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

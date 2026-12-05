FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/storage/hf
WORKDIR /app
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY backend ./backend
COPY training ./training
COPY evaluation ./evaluation
COPY data ./data
COPY models ./models
COPY reports ./reports
ENV DATABASE_PATH=/app/storage/resolveai.db CHROMA_PERSIST_DIRECTORY=/app/storage/chroma
VOLUME /app/storage
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

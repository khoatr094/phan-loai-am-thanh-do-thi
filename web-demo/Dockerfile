FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg \
    GRADIO_ANALYTICS_ENABLED=False OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    HOME=/home/demo PORT=7860
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 ffmpeg fonts-liberation \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 demo
WORKDIR /app
COPY requirements.txt requirements-linux.lock ./
RUN python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements-linux.lock
COPY --chown=demo:demo . .
RUN mkdir -p cache outputs && chown -R demo:demo /app
USER demo
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/',timeout=8)" || exit 1
CMD ["python", "app.py"]

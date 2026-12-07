FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt && python -m spacy download en_core_web_sm
COPY . .
ENV PORT=5000 DATABASE_PATH=/data/stroke_sentinel.db ALLOW_DEMO_AUTH=false
RUN mkdir -p /data
EXPOSE 5000
CMD ["gunicorn","-c","gunicorn.conf.py","run:app"]

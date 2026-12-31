FROM python:3.11-slim

WORKDIR /app

# Install system deps needed by some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (layer cache)
COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

# Copy application code
COPY . .

# Run as non-root user
RUN useradd -m botuser && chown -R botuser:botuser /app
USER botuser

ENV PYTHONPATH=/app
ENV DRY_RUN=true

EXPOSE 8501

# Healthy when the dashboard responds and, if the bot reports itself running,
# its state was updated within the last 3 minutes (a stopped bot is not a failure).
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import json,os,time,urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=5); p='data/state/bot-state.json'; s=json.load(open(p)) if os.path.exists(p) else {}; exit(1 if s.get('running') and time.time()-float(s.get('last_update',0))>180 else 0)" \
    || exit 1

CMD ["streamlit", "run", "scripts/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

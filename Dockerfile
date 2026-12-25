FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ECAPA_SAVEDIR=/app/pretrained_models/ecapa

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip so PEP 503 wheel metadata casing (e.g. typing_extensions, Jinja2) is accepted,
# then install CPU-only PyTorch & torchaudio to avoid multi-GB CUDA dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchaudio

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps speechbrain

COPY src/ ./src/
COPY app/ ./app/
COPY checkpoints/ ./checkpoints/
COPY samples/ ./samples/

# Pre-cache pretrained ECAPA speaker encoder so /health is ready immediately on startup
RUN python -c "from src.diarizer.embeddings import EcapaEmbedder; EcapaEmbedder(device='cpu')"

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]

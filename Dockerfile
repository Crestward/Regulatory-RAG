# regrag — containerised no-code dashboard.
#
# Runs the zero-key, offline path out of the box (tfidf + extractive answerer
# over the shipped FSMA 2000 corpus). Bring your own model by passing env vars
# at run time — nothing needs rebuilding:
#
#   docker build -t regrag .
#   docker run --rm -p 8000:8000 regrag                 # → http://localhost:8000
#   docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... regrag
#   docker run --rm -p 8000:8000 \
#       -e REGRAG_LLM_BASE_URL=http://host.docker.internal:11434/v1 \
#       -e REGRAG_LLM_MODEL=llama3.2 regrag             # local Ollama on the host
#
# Bring your own corpus by mounting a folder and pointing REGRAG_CORPUS_DIR at it:
#   docker run --rm -p 8000:8000 -v "$PWD/my-docs:/corpus" \
#       -e REGRAG_CORPUS_DIR=/corpus regrag
#
# The image installs only the core dependency (numpy); the local-LLM /
# local-embeddings extras (torch, sentence-transformers) are heavy and left out
# on purpose — use a cloud/Ollama endpoint, or add them in a derived image.

FROM python:3.12-slim

# Don't buffer stdout (so `docker logs` shows the startup line immediately) and
# don't write .pyc files into the image layer.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first (cached unless the package metadata changes), then
# the package itself.
# The example corpus ships inside the package (src/regrag/data/fsma2000), so the
# default corpus path resolves correctly from site-packages with no extra copy or
# env var. Override at run time (env + a volume) for BYO corpus.
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

# Run as a non-root user.
RUN useradd --create-home --uid 10001 regrag \
    && chown -R regrag:regrag /app
USER regrag

EXPOSE 8000

# Bind to 0.0.0.0 so the port is reachable from the host (inside the container
# only; map it with -p and it is served to localhost on your machine).
CMD ["python", "-m", "regrag", "serve", "--host", "0.0.0.0", "--port", "8000"]

# Investigator API: FastAPI + LangGraph agent, with the MCP server started as a subprocess
# inside the same container. Built and run by Cloud Run (see deploy/README.md).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml README.md LICENSE ./
COPY src/investigator/__init__.py src/investigator/__init__.py
RUN pip install -e ".[cloud]"

COPY src ./src
COPY data ./data

RUN useradd --create-home app && mkdir -p runtime && chown app runtime
USER app

# Cloud Run sets PORT. Saved investigations live in Firestore (INVESTIGATOR_STORE=firestore,
# see deploy/README.md). Cloud Run ends HTTPS in front of the container, so trust
# its X-Forwarded-Proto header; otherwise links the app builds start with http://.
CMD ["sh", "-c", "uvicorn investigator.api:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]

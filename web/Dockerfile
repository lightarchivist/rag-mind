# Build from the repository root (the image needs the shared ragmind/ package):
#   docker build -f web/Dockerfile -t lightarchivist/rag-mind .
# or from web/:  docker compose up --build -d
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1

COPY web/requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

# The app runs as an ordinary user, not root: it reads documents from outside.
# start.py hands an existing data volume (made by root in 3.0.9 and earlier) to
# this user, then drops root before uvicorn starts.
RUN useradd --uid 1000 --user-group --home-dir /app --no-create-home --shell /usr/sbin/nologin ragmind \
    && mkdir -p /data && chown ragmind:ragmind /data

COPY ragmind/ ./ragmind/
COPY CHANGELOG.md ./
COPY web/app/ ./

EXPOSE 8000

ENTRYPOINT ["python", "/app/start.py"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# One image for the pipeline and the dashboard.
FROM python:3.12-slim-bookworm

# Spark needs a JVM (17+ for Spark 4).
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY dashboard ./dashboard
RUN pip install --no-cache-dir ".[dashboard,llm,orchestration]"

# Run as an unprivileged user; data lives on a mounted volume.
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
ENV ALTDATA_DATA_DIR=/data \
    ALTDATA_UNIVERSE=/app/config/universe.yaml \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["altdata"]
CMD ["--help"]

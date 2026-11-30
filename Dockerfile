# syntax=docker/dockerfile:1
# Stage 1: Build native Rust wire boundary gate (bin/work121)
FROM rust:1.83-slim AS rust-builder
WORKDIR /build
COPY native/Cargo.toml native/Cargo.lock* ./native/
COPY native/src ./native/src
RUN cargo build --release --manifest-path native/Cargo.toml

# Stage 2: Hardened non-root Python 3.12 runtime
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WORK121_PRODUCTION=1 \
    WORK121_REQUIRE_AUTH=true \
    WORK121_ALLOW_PRIVATE_EGRESS=false \
    WORK121_RUNS_DIR=/data/eval_runs \
    WORK121_CORPUS_DIR=/data/corpus \
    WORK121_DB_PATH=/data/work121_enterprise.db

RUN groupadd --gid 10001 work121 && \
    useradd --uid 10001 --gid work121 --create-home --shell /usr/sbin/nologin work121 && \
    mkdir -p /app /app/bin /data/eval_runs /data/corpus && \
    chown -R work121:work121 /app /data

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY agent_comm_robustness ./agent_comm_robustness
COPY *.py ./
COPY web ./web
COPY corpus ./corpus
COPY --from=rust-builder /build/native/target/release/work121 /app/bin/work121

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[ui]" && \
    chmod +x /app/bin/work121 && \
    chown -R work121:work121 /app

USER work121
VOLUME ["/data"]
EXPOSE 8775

HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8775/health', timeout=3)" || exit 1

ENTRYPOINT ["python", "backend_server.py"]
CMD ["--host", "0.0.0.0", "--port", "8775"]

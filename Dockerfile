# Stage 1: Build Rust Axum Server
FROM rust:1.86-slim-bookworm AS rust-builder
WORKDIR /build/rust-web
COPY rust-web/Cargo.toml rust-web/Cargo.lock* ./
COPY rust-web/src ./src
RUN cargo build --release

# Stage 2: Runtime (Rust + Python + YOLO26 + FFmpeg)
FROM python:3.12-slim-bookworm
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=rust-builder /build/rust-web/target/release/people-detection-web /app/people-detection-web
COPY rust-web/static ./rust-web/static
COPY src ./src
COPY scripts ./scripts
COPY models ./models
COPY dataset ./dataset
COPY artifacts ./artifacts
COPY video ./video

# Hugging Face Spaces uses port 7860 by default
ENV HOST=0.0.0.0
ENV PORT=7860
ENV APP_ROOT=/app
EXPOSE 7860

CMD ["/app/people-detection-web"]

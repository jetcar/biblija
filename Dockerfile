# Stage 1: Build release binary
FROM rust:1-slim AS builder
WORKDIR /build
COPY server/Cargo.toml server/Cargo.lock* ./
RUN mkdir -p src && echo "fn main() {}" > src/main.rs && cargo build --release && rm -rf src
COPY server/src ./src
RUN touch src/main.rs && cargo build --release

# Stage 2: Minimal runtime image (~10-20 MB RAM)
FROM debian:bookworm-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /build/target/release/biblija-server /usr/local/bin/biblija-server
COPY book ./book
COPY comics ./comics
COPY server/static ./static
# Mount or copy pre-generated MP3s to /app/audio
RUN mkdir -p /app/audio && chmod -R a+rX /app

USER 65532:65532

ENV HOST=0.0.0.0
ENV PORT=8000
ENV BOOK_DIR=/app/book
ENV AUDIO_DIR=/app/audio
ENV COMICS_DIR=/app/comics
ENV STATIC_DIR=/app/static

EXPOSE 8000
CMD ["biblija-server"]

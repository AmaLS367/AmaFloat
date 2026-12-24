# Build image for Colab binaries: CUDA 13.0 (Colab's toolkit) on Ubuntu 22.04 (old glibc,
# so the binaries run on any newer Colab image); 12.6 for Pascal GPUs (--pascal). See scripts/build_colab.sh.
ARG CUDA=13.0.2
FROM nvidia/cuda:${CUDA}-devel-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config git \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable \
    && chmod -R a+rwX /opt/rustup /opt/cargo

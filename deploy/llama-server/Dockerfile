# syntax=docker/dockerfile:1
# llama-server for the lite Space (deploy/hf_space/space/Dockerfile's lite variant, a T4). Hugging Face's builder stops
# a build long before llama.cpp's CUDA kernels finish compiling (on 2026-12-10 it timed out after about 17 minutes, 44%
# through), so .github/workflows/llama-server.yml builds this file on GitHub and attaches the result to a GitHub
# release, which the Space's Dockerfile downloads, pinned by its sha256. To build it elsewhere:
#
#   docker buildx build --target out --output type=local,dest=out deploy/llama-server
#
# writes out/llama-server and out/LICENSE (llama.cpp's MIT license). Changing this file names a new release (the
# workflow's tag carries the file's hash); then pin that release and its sha256 in the Space's Dockerfile.
#
# llama.cpp at a commit known to run the app's recipes (release b12720), built against CUDA 13.0 so that it runs on the
# CUDA 13 libraries torch's wheels install in the Space's venv (cudart, cuBLAS; tier.py's torch needs host driver 580 or
# later anyway), found through its RUNPATH, so the lite image carries no second CUDA runtime. For Turing (7.5, a T4),
# Ampere (8.6, an A10G) and Ada (8.9, an L4 or L40S); other GPUs compile 7.5's PTX when it first starts.
ARG UBUNTU=ubuntu24.04
FROM nvidia/cuda:13.0.3-devel-${UBUNTU} AS build
ARG LLAMA_CPP_COMMIT=33aeb17f85869279e3821f746bc645357139bc2c
ARG CUDA_ARCHITECTURES="75;86;89"
ARG GCC_VERSION=14
ARG VENV_CUDA_LIB=/home/user/venv/lib/python3.13/site-packages/nvidia/cu13/lib
ENV DEBIAN_FRONTEND=noninteractive
# GCC 14, as llama.cpp's own CUDA image at this commit builds with.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git \
        gcc-${GCC_VERSION} g++-${GCC_VERSION} \
    && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-${GCC_VERSION} CXX=g++-${GCC_VERSION} CUDAHOSTCXX=g++-${GCC_VERSION}
RUN git init /llama.cpp && cd /llama.cpp \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin "${LLAMA_CPP_COMMIT}" && git checkout --quiet FETCH_HEAD
# Static llama libraries in one binary; the CUDA libraries are the venv's (RUNPATH), libcuda the host driver's (linked
# against the toolkit's stub, as llama.cpp's own CUDA image does). The RUNPATH is the venv's folder only: CMake's
# build-tree RPATH is skipped, as it added the toolkit's folder and an empty entry, which makes the loader look for
# libraries in the working directory too (checked below). One GPU: no NCCL. No embedded chat UI (the app uses only the
# API), so nothing is downloaded at build time. At most 8 compile jobs: each nvcc job needs gigabytes of memory.
RUN cd /llama.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON \
        -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" -DGGML_CUDA_NCCL=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_SKIP_BUILD_RPATH=ON \
        "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined -Wl,-rpath,${VENV_CUDA_LIB}" \
    && jobs="$(nproc)" && if [ "$jobs" -gt 8 ]; then jobs=8; fi \
    && cmake --build build --target llama-server -j"$jobs" \
    && ! ldd build/bin/llama-server | grep -E "libllama|libggml|libmtmd|libnccl" \
    && readelf -d build/bin/llama-server | grep "(RUNPATH)" \
    && test "$(readelf -d build/bin/llama-server | sed -n 's/.*(RUNPATH) *Library runpath: \[\(.*\)\]$/\1/p')" \
        = "${VENV_CUDA_LIB}" \
    && ! readelf -d build/bin/llama-server | grep -q "(RPATH)"

FROM scratch AS out
COPY --from=build /llama.cpp/build/bin/llama-server /llama-server
COPY --from=build /llama.cpp/LICENSE /LICENSE

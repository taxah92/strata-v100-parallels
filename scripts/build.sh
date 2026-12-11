#!/usr/bin/env bash
# Build strata (CUDA + CPU) and strata-vision into ./bin/
# Defaults target NVIDIA Volta (sm_70, Tesla V100).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_ARCH="${CUDA_ARCH:-70-real;70-virtual}"
JOBS="${JOBS:-$(nproc)}"
BUILD_TESTS="${BUILD_TESTS:-ON}"
HOST_COMPILER="${CUDA_HOST_COMPILER:-}"

usage() {
  cat <<USAGE
Usage: $(basename "$0") [options]
  -a, --arch <list>          CMAKE_CUDA_ARCHITECTURES (default: "${CUDA_ARCH}")
  -j, --jobs <N>             Parallel build jobs (default: ${JOBS})
  --host-compiler <path>     C++/CUDA host compiler (e.g. /usr/bin/g++-13)
  --no-tests                 Configure engine with -DSTRATA_BUILD_TESTS=OFF
  -h, --help                 Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -a|--arch) CUDA_ARCH="$2"; shift 2 ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    --host-compiler) HOST_COMPILER="$2"; shift 2 ;;
    --no-tests) BUILD_TESTS="OFF"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Auto-detect g++-13 when default g++ is too new for CUDA 12 (e.g. Ubuntu 26.04 GCC 15)
if [[ -z "$HOST_COMPILER" ]] && command -v g++-13 >/dev/null 2>&1; then
  HOST_COMPILER="$(command -v g++-13)"
fi

EXTRA_CMAKE=()
if [[ -n "$HOST_COMPILER" ]]; then
  EXTRA_CMAKE+=(
    "-DCMAKE_CXX_COMPILER=${HOST_COMPILER}"
    "-DCMAKE_CUDA_HOST_COMPILER=${HOST_COMPILER}"
  )
  C_COMPILER="${HOST_COMPILER/g++/gcc}"
  if [[ "$C_COMPILER" != "$HOST_COMPILER" ]] && [[ -x "$C_COMPILER" ]]; then
    EXTRA_CMAKE+=("-DCMAKE_C_COMPILER=${C_COMPILER}")
  fi
fi

echo "==> Configuring engine (arch=${CUDA_ARCH}, tests=${BUILD_TESTS}, jobs=${JOBS})"
cmake -S "$ROOT/engine" -B "$ROOT/build-engine" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_BUILD_TESTS="${BUILD_TESTS}" \
  -DSTRATA_BUILD_CONVERSATION_TESTS="${BUILD_TESTS}" \
  -DSTRATA_PORTABLE=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  "${EXTRA_CMAKE[@]}"

echo "==> Building target: strata"
cmake --build "$ROOT/build-engine" --target strata -j "$JOBS"

echo "==> Configuring strata-vision (CUDA)"
cmake -S "$ROOT/terminal/tools/vision" -B "$ROOT/build-vision" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON \
  -DSTRATA_PORTABLE=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  "${EXTRA_CMAKE[@]}"

echo "==> Building target: strata-vision"
cmake --build "$ROOT/build-vision" --target strata-vision -j "$JOBS"

mkdir -p "$ROOT/bin"
cp -f "$ROOT/build-engine/strata" "$ROOT/bin/strata"
cp -f "$ROOT/build-vision/bin/strata-vision" "$ROOT/bin/strata-vision"

echo "==> Done:"
ls -lh "$ROOT/bin/strata" "$ROOT/bin/strata-vision"

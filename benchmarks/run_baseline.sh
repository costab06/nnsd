#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BIN="${1:-build-benchmark/nnsd_bench}"
OUT="${2:-benchmarks/results/baseline-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"
{
  git status --short
  git rev-parse HEAD
  git branch --show-current
  lscpu | grep -E 'Model name:|CPU\(s\):|Thread\(s\) per core:|Core\(s\) per socket:' || true
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
  gcc --version | head -1
  /usr/local/cuda-12.4/bin/nvcc --version | tail -4
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
} > "$OUT/environment.txt" 2>&1
printf 'mode,architecture,samples,epochs,setup_ms,elapsed_ms,samples_per_sec,checksum\n' > "$OUT/results.csv"
ARCHS=("16,16,1" "32,64,1" "64,128,64,1" "256,256,128,1" "128,512,512,64")
for arch in "${ARCHS[@]}"; do
  for rep in 1 2 3 4 5; do
    "$BIN" --mode cpu-infer --arch "$arch" --samples 8192 --epochs 4 --warmup 2 >> "$OUT/results.csv"
  done
  for rep in 1 2 3; do
    "$BIN" --mode gpu-train --arch "$arch" --samples 8192 --epochs 4 --warmup 1 >> "$OUT/results.csv"
  done
done
printf 'Results: %s\n' "$OUT/results.csv"

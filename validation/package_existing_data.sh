#!/usr/bin/env bash

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="${1:-/opt/neural/data}"
DEST="$REPO/src/data"

mkdir -p "$DEST"

for dataset in MNIST tox21; do

    if [[ ! -d "$SOURCE/$dataset" ]]; then
        echo "Missing dataset: $SOURCE/$dataset" >&2
        exit 1
    fi

    echo "Packaging $dataset"

    tar \
        --exclude='validation_runs' \
        --exclude='validation_runs/*' \
        --exclude='*.mtx' \
        --exclude='*.sts' \
        --exclude='*.log' \
        --exclude='*_output.csv' \
        --exclude='*_failed.csv' \
        --exclude='*_stats.csv' \
        --exclude='__pycache__' \
        -czf "$DEST/$dataset.tar.gz.tmp" \
        -C "$SOURCE" \
        "$dataset"

    mv "$DEST/$dataset.tar.gz.tmp" \
       "$DEST/$dataset.tar.gz"

    tar -tzf "$DEST/$dataset.tar.gz"

done

echo
echo "Packaged datasets:"
du -h "$DEST"/*.tar.gz

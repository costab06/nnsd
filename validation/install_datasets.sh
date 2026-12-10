#!/usr/bin/env bash

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$REPO/src/data"
DEST="${1:-/opt/neural/data}"

mkdir -p "$DEST"

if [[ -f "$SOURCE/SHA256SUMS" ]]; then
    (
        cd "$SOURCE"
        sha256sum -c SHA256SUMS
    )
fi

for dataset in \
    MNIST \
    tox21 \
    california_housing \
    superconductivity
do

    archive="$SOURCE/$dataset.tar.gz"

    if [[ ! -f "$archive" ]]; then
        echo "Missing archive: $archive" >&2
        exit 1
    fi

    echo "Installing $dataset into $DEST"

    tar \
        --skip-old-files \
        --no-same-owner \
        -xzf "$archive" \
        -C "$DEST"

done

echo "Dataset installation complete"

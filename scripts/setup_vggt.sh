#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$PROJECT_ROOT"

VGGT_REPO="$(tr -d '\r\n' < vggt_repository.txt)"
VGGT_VERSION="$(tr -d '\r\n' < vggt_version.txt)"

echo "VGGT repository: $VGGT_REPO"
echo "VGGT version: $VGGT_VERSION"

mkdir -p third_party
mkdir -p checkpoints
mkdir -p data
mkdir -p outputs
mkdir -p logs

if [ ! -d third_party/vggt/.git ]; then
    git clone "$VGGT_REPO" third_party/vggt
fi

if [ -n "$(git -C third_party/vggt status --porcelain)" ]; then
    echo "VGGT repository contains local changes."
    exit 1
fi

if ! git -C third_party/vggt cat-file -e "$VGGT_VERSION^{commit}" 2>/dev/null; then
    git -C third_party/vggt fetch origin "$VGGT_VERSION"
fi

git -C third_party/vggt checkout --detach "$VGGT_VERSION"

echo "Current VGGT commit:"

git -C third_party/vggt rev-parse HEAD

echo "VGGT source setup completed."
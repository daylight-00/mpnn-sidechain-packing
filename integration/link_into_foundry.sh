#!/usr/bin/env bash
# Symlink scpack into a Foundry checkout as `mpnn.packing` (see integration/README.md).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
: "${FOUNDRY:?set FOUNDRY (e.g. source ../env.sh)}"

TARGET="$FOUNDRY/models/mpnn/src/mpnn/packing"
if [ -e "$TARGET" ] && [ ! -L "$TARGET" ]; then
  echo "refusing: $TARGET exists and is not a symlink" >&2; exit 1
fi
ln -sfn "$REPO/src/scpack" "$TARGET"
echo "linked $TARGET -> $REPO/src/scpack"

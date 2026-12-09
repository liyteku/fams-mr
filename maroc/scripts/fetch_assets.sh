#!/usr/bin/env bash
# Fetch the SO101 MJCF model from MuJoCo Menagerie (Apache-2.0) at a pinned commit.
# Usage: scripts/fetch_assets.sh [dest_dir]   (default: third_party/mujoco_menagerie)
set -euo pipefail

COMMIT="f3b6013629c7b94f8ee93fd977b161fa8350f9bc"
DEST="${1:-$(dirname "$0")/../third_party/mujoco_menagerie}"

if [ -f "$DEST/robotstudio_so101/so101.xml" ]; then
  echo "SO101 assets already present at $DEST"
  exit 0
fi

mkdir -p "$(dirname "$DEST")"
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
git -C "$DEST" sparse-checkout set robotstudio_so101
git -C "$DEST" checkout "$COMMIT"
echo "Fetched robotstudio_so101 at $COMMIT into $DEST"

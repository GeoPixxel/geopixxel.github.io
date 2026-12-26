#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output
ffmpeg -y -framerate 30 -i frames/frame_%04d.png \
  -c:v h264_videotoolbox -b:v 14M -pix_fmt yuv420p -movflags +faststart \
  output/azores_sealevel_30yr_1080p.mp4
echo "ENCODED -> output/azores_sealevel_30yr_1080p.mp4"

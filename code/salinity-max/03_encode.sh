#!/usr/bin/env bash
# Encode frames -> 1080p30 mp4 with Apple's hardware H.264 encoder (no libx264).
set -euo pipefail
cd "$(dirname "$0")/.."
FFMPEG=~/miniconda3/envs/melissa_viz/bin/ffmpeg
OUT=output/azores_sea_surface_salinity_1080p.mp4
"$FFMPEG" -y -framerate 30 -i frames/frame_%04d.png \
  -c:v h264_videotoolbox -b:v 12M -pix_fmt yuv420p -movflags +faststart \
  "$OUT"
echo "RENDER DONE -> $OUT"
ls -lh "$OUT"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p output
~/miniconda3/envs/melissa_viz/bin/ffmpeg -y -framerate 30 -i frames/frame_%04d.png \
  -c:v h264_videotoolbox -b:v 14M -pix_fmt yuv420p -movflags +faststart \
  output/azores_wind_power_1080p.mp4
echo "ENCODED -> output/azores_wind_power_1080p.mp4"

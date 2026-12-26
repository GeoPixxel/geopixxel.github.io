#!/bin/bash
# Encode the Kamchatka diatom-carbon eddy frames to H.264 MP4 (Apple videotoolbox).
set -e
cd "$(dirname "$0")/.."
ffmpeg -y -framerate 30 -i output/frames/f%05d.png \
  -c:v h264_videotoolbox -b:v 14M -pix_fmt yuv420p \
  output/pace_diatom_carbon_kamchatka_1080p.mp4
echo "encoded -> output/pace_diatom_carbon_kamchatka_1080p.mp4"
ls -la output/pace_diatom_carbon_kamchatka_1080p.mp4

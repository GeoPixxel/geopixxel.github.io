#!/usr/bin/env bash
set -uo pipefail
cd /Users/priyankashukla/Documents/miscellaneous/germany_floods_2021/scripts
bash render_encode.sh
echo "RENDER_ENCODE_EXIT=$?  $(date)"
ls -la ../output/

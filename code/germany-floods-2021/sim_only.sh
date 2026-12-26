#!/usr/bin/env bash
set -uo pipefail
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate melissa_viz
cd /Users/priyankashukla/Documents/miscellaneous/germany_floods_2021/scripts
echo "===== SIMULATE $(date) ====="
python if_anim.py simulate
echo "SIM_EXIT=$?  $(date)"

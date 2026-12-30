#!/bin/bash
# Single-frame test of the 224 s layout (select_gaps.py): one run-5 gap made into a 224 s frame with its glitch at
# 152 s, then Omicron (its first 184 s, as real_node.sh) and sgnax (all of it, as run_sgnax.sh) on that same frame.
# On ldas-osg, from an empty folder, with the images' paths:
#
#   SAGE_SIF=<sage_cpu_v2.sif> SGNAX_SIF=<sgnax.sif> bash single_frame_test.sh O3_L1 31 96
set -euo pipefail
set_name=$1 chunk=$2 row=$3
HERE=$(cd "$(dirname "$0")" && pwd)
CALIBRATION=$(dirname "$HERE")
SAGE=$(cd "$CALIBRATION/../.." && pwd)
ifo=${set_name#*_}

activate_igwn() {
    # as real_node.sh: the newest igwn environment with pyomicron; ROOT needs these unset
    unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
    export HDF5_USE_FILE_LOCKING=FALSE
    set +u
    source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
    conda activate igwn-py311-20261013
    set -u
}

activate_igwn
python "$HERE/single_frame_gap.py" "$set_name" "$chunk" "$row" --out gaps_test.csv

# the frame, in SAGE's image as the FRAMES node (real_node.sh); the strain frames' top folder is bound too
frames_top=/$(python -c "import pandas as pd; print(pd.read_csv('gaps_test.csv')['frames'][0].split('/')[1])")
apptainer exec -B "$PWD,$SAGE,$frames_top" --env PYTHONPATH="$SAGE",OMP_NUM_THREADS=1 "$SAGE_SIF" \
    python "$CALIBRATION/make_injections.py" --config "$CALIBRATION/sage_v2_calibration_corrected.yaml" \
    --gaps gaps_test.csv --ifo "$ifo" --omicron-target --f-low 10 --f-high 2048 --seed 1 --out-dir chunk_test

# Omicron on the frame's first 184 s, with the production settings on the SAGE channel (launch_real.sh's write_ini)
sed -e "s|^frametype = .*|frametype = ${ifo}_SAGE|" -e "s|^channels = .*|channels = $ifo:SAGE-INJ_STRAIN|" \
    -e "s|^chunk-duration = .*|chunk-duration = 184|" "$CALIBRATION/omicron_production.ini" > omicron_injected.ini
python "$CALIBRATION/run_omicron.py" chunk_test/frames --segments chunk_test/segments.txt --ini omicron_injected.ini \
    --out-dir omicron_out

# sgnax on the whole frame, as the SGNAX node
mkdir -p sgnax
cp chunk_test/frames/*.gwf sgnax/
cd sgnax
for frame in *.gwf; do
    apptainer exec -B "$PWD" "$SGNAX_SIF" bash "$CALIBRATION/run_sgnax.sh" "$frame"
done
rm -f -- *.gwf
cd ..

python "$HERE/compare_one_frame.py" .

#!/bin/bash
# One calibration chunk in one job (run_chunk.sub), on the execute node's disk: SAGE's frames (make_injections.py),
# Omicron (run_omicron.py) and sgnax (run_sgnax.sh) on them, then each pipeline's triggers packed into one file
# (pack_triggers.py). Only chunk_<seed>/ comes back (injections.csv, segments.txt, the Omicron parameters,
# omicron_triggers.h5, sgnax_triggers.h5);
# the frames stay on the node, and the seed and GPS start remake them.
#
#   run_chunk.sh <per class> <seed> <gps start> <config> <sage image> <sgnax image> [snr]
#
# snr: "optimal" (default), the SNRs drawn are optimal SNRs; "target", they are the Omicron SNRs the glitches should
# have, injected at target / the class's omicron_ratio (make_injections.py --omicron-target: the check of a correction).
set -euo pipefail

PER_CLASS=$1
SEED=$2
GPS_START=$3
CONFIG=$4
SAGE_IMAGE=$5
SGNAX_IMAGE=$6
SNR=${7:-optimal}
case "$SNR" in
    optimal) TARGET_FLAG=() ;;
    target) TARGET_FLAG=(--omicron-target) ;;
    *) echo "snr must be optimal or target, got $SNR"; exit 1 ;;
esac
# the newest igwn environment with pyomicron (run_omicron.py needs it): igwn itself dropped it on 2026-12-16
IGWN_ENV=igwn-py311-20261013
SCRATCH=$PWD
OUT=chunk_$SEED
mkdir -p "$OUT"
echo "host $(hostname), scratch $SCRATCH, $(date)"

# 1. Frames, in SAGE's image (as make_injections.sub)
SECONDS=0
apptainer exec -B "$SCRATCH" --pwd "$SCRATCH" --env PYTHONPATH=. --env OMP_NUM_THREADS=1 "$SAGE_IMAGE" \
    /opt/conda/envs/sage/bin/python make_injections.py --config "$CONFIG" --asd aligo_O3actual_L1.txt \
    --per-class "$PER_CLASS" --out-dir injections --f-low 10 --seed "$SEED" --gps-start "$GPS_START" \
    ${TARGET_FLAG[@]+"${TARGET_FLAG[@]}"}  # empty-safe under set -u in bash < 4.4
echo "frames: ${SECONDS} s, $(du -sh injections/frames | cut -f1)"

# 2. Omicron, in the igwn environment (as launch_omicron.sh's wrapper: ROOT needs these unset)
SECONDS=0
(
    unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
    export HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR=$SCRATCH/matplotlib
    set +u  # conda's activation scripts use unset variables
    source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
    conda activate "$IGWN_ENV"
    set -u
    python run_omicron.py injections/frames --ini omicron_production.ini --out-dir omicron_out
)
echo "omicron: ${SECONDS} s, $(du -sh omicron_out | cut -f1)"

# 3. sgnax, one frame at a time, in its image (as launch_sgnax.sh); it writes <frame>.h5 next to the frame
SECONDS=0
for frame in injections/frames/*.gwf; do
    apptainer exec -B "$SCRATCH" --pwd "$SCRATCH/injections/frames" "$SGNAX_IMAGE" \
        bash "$SCRATCH/run_sgnax.sh" "$(basename "$frame")"
done
echo "sgnax: ${SECONDS} s"

# 4. Pack each pipeline's triggers; nothing to delete: the scratch folder goes with the job
(
    set +u
    source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
    conda activate "$IGWN_ENV"
    set -u
    python pack_triggers.py "omicron_out/*/*.h5" --out "$OUT/omicron_triggers.h5"
    python pack_triggers.py "injections/frames/*.h5" --out "$OUT/sgnax_triggers.h5"
)
cp injections/injections.csv injections/segments.txt omicron_out/parameters.txt "$OUT/"
echo "scratch used: $(du -sh "$SCRATCH" | cut -f1); returned: $(du -sh "$OUT" | cut -f1); $(date)"

#!/bin/bash
# One node of the real-noise calibration DAG (launch_real.sh, README.md Section 9.2), on the IGWN pool at CIT. Each
# node gets its inputs by file transfer (CIT's execute nodes see /ceph, not /home or /scratch) and leaves its outputs
# at the top of its scratch folder, named by chunk so the match node can take every chunk's files side by side.
#
#   real_node.sh frames  <chunk> <seed> <config> <ifo>   SAGE's image: real frames with glitches -> chunk_<i>/
#   real_node.sh omicron <chunk>       igwn env: Omicron on the frames, and on the original strain (control), with the
#                                      set's omicron_injected.ini and omicron_control.ini (launch_real.sh writes them)
#   real_node.sh sgnax   <chunk>                  sgnax's image: sgnax on the frames -> sgnax_<i>/
#   real_node.sh match   <chunks> <config>        igwn env: every chunk matched, per pipeline -> results_*/
set -euo pipefail
echo "host $(hostname), $(date), $*"
# Python's output into a file is buffered: unbuffered, condor_tail shows how far a job got
export PYTHONUNBUFFERED=1

# the newest igwn environment with pyomicron (run_omicron.py needs it): igwn itself dropped it on 2026-12-16
IGWN_ENV=igwn-py311-20261013

activate_igwn() {
    # ROOT (Omicron) needs these unset, as in run_chunk.sh; conda's scripts use unset variables
    unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
    export HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR=$PWD/matplotlib
    set +u
    source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
    conda activate "$IGWN_ENV"
    set -u
}

frames() {
    local chunk=$1 seed=$2 config=$3 ifo=$4
    # the sage package came with the job; the image's python is on PATH
    export PYTHONPATH=$PWD OMP_NUM_THREADS=1
    python make_injections.py --config "$config" --gaps "gaps_chunk_${chunk}.csv" --ifo "$ifo" --omicron-target \
        --f-low 10 --f-high 2048 --seed "$seed" --out-dir "chunk_${chunk}"
    cp "chunk_${chunk}/injections.csv" "chunk_${chunk}/injections_${chunk}.csv"
    echo "frames: $(du -sh "chunk_${chunk}/frames" | cut -f1)"
}

omicron() {
    local chunk=$1
    activate_igwn
    # only each frame's first 184 s (segments.txt), one Omicron chunk: make_injections.py and select_gaps.py
    python run_omicron.py frames --segments segments.txt --ini omicron_injected.ini --out-dir omicron_out
    # the control: the original strain at the same times (from /ceph), where a trigger at an injection's time is noise
    python run_omicron.py --cache control.lcf --segments segments.txt --ini omicron_control.ini \
        --out-dir control_out
    python pack_triggers.py "omicron_out/*/*.h5" --out "omicron_triggers_${chunk}.h5"
    python pack_triggers.py "control_out/*/*.h5" --out "omicron_control_${chunk}.h5"
    cp omicron_out/parameters.txt "parameters_${chunk}.txt"
}

sgnax() {
    local chunk=$1
    # run_sgnax.sh writes <frame>.h5 next to each frame, as in run_chunk.sh
    cd frames
    for frame in *.gwf; do
        bash ../run_sgnax.sh "$frame"
    done
    cd ..
    mkdir -p "sgnax_${chunk}"
    mv frames/*.h5 "sgnax_${chunk}/"
}

match() {
    local chunks=$1 config=$2
    activate_igwn
    # every chunk's injections in one table, joined by column name: each chunk lists only its classes' parameters,
    # in the order they first appear, so the files' columns differ and cannot be stacked line by line
    python - "$chunks" << 'END'
import sys

import pandas as pd

tables = []
for chunk in range(int(sys.argv[1])):
    tables.append(pd.read_csv(f"injections_{chunk}.csv"))
pd.concat(tables, ignore_index=True).sort_values("gps").to_csv("injections.csv", index=False)
END
    python pack_triggers.py "omicron_triggers_*.h5" --out omicron_triggers.h5
    python pack_triggers.py "omicron_control_*.h5" --out omicron_control.h5
    python pack_triggers.py "sgnax_*/*.h5" --out sgnax_triggers.h5
    # the check of the correction: compared with the Omicron SNR each glitch should have (as run 3)
    python match_triggers.py injections.csv omicron_triggers.h5 --config "$config" \
        --reference omicron_snr_target --control omicron_control.h5 --segments dq_segments_*.csv \
        --out-dir results_omicron
    # sgnax has no control run: its contamination is not measured
    python match_triggers.py injections.csv sgnax_triggers.h5 --config "$config" \
        --reference omicron_snr_target --control --segments dq_segments_*.csv --out-dir results_sgnax
}

stage=$1
shift
case "$stage" in
    frames) frames "$@" ;;
    omicron) omicron "$@" ;;
    sgnax) sgnax "$@" ;;
    match) match "$@" ;;
    *) echo "stage must be frames, omicron, sgnax or match"; exit 1 ;;
esac

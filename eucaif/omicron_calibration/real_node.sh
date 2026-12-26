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
#   real_node.sh chunk   <chunk> <seed> <config> <ifo>   all three in one job (launch_real.sh's DAG since run 6):
#                                      frames, Omicron and sgnax batch by batch, the frames deleted after each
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

# A chunk's three stages in one job, so it waits in the queue once (~37 min in run 5, against ~1 h of work per node):
# the gaps in batches of BATCH, each made into frames (igwn), searched by Omicron (and its control) and sgnax,
# its triggers packed and its frames deleted, so the job holds one batch of frames (~10 x 29 MB) at a time.
# BATCH is a choice: 10 keeps the disk request small (CIT slots with much free disk are few, 26 Dec 2026), and each
# batch only adds a few seconds of start-up, against ~15 min of work.
# CIT's job sandbox has no /dev/fuse, so the images, transferred as files, cannot be mounted: each is unpacked once
# into a folder (apptainer build --sandbox), which every call then runs.
BATCH=10

unpack_images() {
    # apptainer's default temporary and cache folders lie outside the job's folder, on a read-only file system at
    # CIT (26 Dec 2026), so both go inside it
    export APPTAINER_TMPDIR=$PWD/apptainer_tmp APPTAINER_CACHEDIR=$PWD/apptainer_cache
    mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
    # only sgnax's image: the frames are made in igwn, since SAGE's unpacked image (2.4 GiB) with sgnax's (2.2 GiB)
    # left too few CIT slots with enough disk (26 Dec 2026)
    apptainer build --sandbox sgnax_box sgnax.sif
    rm -f sgnax.sif
    echo "images unpacked: ${SECONDS} s"
}

split_batches() {
    local gaps=$1
    # the gap list's header on every batch; the frames column holds paths joined by ";", never a newline
    awk -v size="$BATCH" 'NR == 1 { header = $0; next }
        { name = "gaps_batch_" int((NR - 2) / size) ".csv"
          if (!(name in started)) { print header > name; started[name] = 1 }
          print > name }' "$gaps"
}

batch_frames() {
    local batch=$1 seed=$2 config=$3 ifo=$4
    # in igwn, not SAGE's image (tested on one frame, 26 Dec 2026); the strain is read from /ceph and the sage package
    # came with the job. In a subshell, so conda's environment stays out of the apptainer calls
    (
        activate_igwn
        export PYTHONPATH=$PWD OMP_NUM_THREADS=1
        python make_injections.py --config "$config" --gaps "gaps_batch_${batch}.csv" --ifo "$ifo" --omicron-target \
            --f-low 10 --f-high 2048 --seed "$seed" --out-dir "batch_${batch}"
    )
}

batch_omicron() {
    local batch=$1
    # in a subshell, so conda's environment stays out of the apptainer calls
    (
        activate_igwn
        cd "batch_${batch}"
        python ../run_omicron.py frames --segments segments.txt --ini ../omicron_injected.ini --out-dir omicron_out
        python ../run_omicron.py --cache control.lcf --segments segments.txt --ini ../omicron_control.ini \
            --out-dir control_out
        python ../pack_triggers.py "omicron_out/*/*.h5" --out omicron_triggers.h5
        python ../pack_triggers.py "control_out/*/*.h5" --out omicron_control.h5
        cat omicron_out/failed_segments.txt control_out/failed_segments.txt >> ../failed_segments.txt
    )
}

batch_sgnax() {
    local batch=$1 chunk=$2
    local top=$PWD
    cd "batch_${batch}/frames"
    # the job's folder is bound, so the container sees run_sgnax.sh as well as the frames
    for frame in *.gwf; do
        apptainer exec -B "$top" --pwd "$PWD" "$top/sgnax_box" bash "$top/run_sgnax.sh" "$frame"
    done
    mv -- *.h5 "$top/sgnax_${chunk}/"
    cd "$top"
}

merge_batches() {
    local chunk=$1 batches=$2
    (
        activate_igwn
        # the injections' "frame" counts frames within a batch: offset it to count them within the chunk's gap
        # list, as in the earlier runs (sgnax_drops.py, sgnax_vs_omicron.py map it to gaps_chunk_<i>.csv rows)
        python - "$chunk" "$batches" "$BATCH" << 'END'
import sys

import pandas as pd

chunk, batches, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tables = []
for batch in range(batches):
    table = pd.read_csv(f"batch_{batch}/injections.csv")
    table["frame"] = table["frame"] + batch * size
    tables.append(table)
pd.concat(tables, ignore_index=True).sort_values("gps").to_csv(f"injections_{chunk}.csv", index=False)
END
        python pack_triggers.py "batch_*/omicron_triggers.h5" --out "omicron_triggers_${chunk}.h5"
        python pack_triggers.py "batch_*/omicron_control.h5" --out "omicron_control_${chunk}.h5"
    )
    cp batch_0/omicron_out/parameters.txt "parameters_${chunk}.txt"
    mv failed_segments.txt "failed_segments_${chunk}.txt"
}

chunk() {
    local chunk=$1 seed=$2 config=$3 ifo=$4
    SECONDS=0
    unpack_images
    split_batches "gaps_chunk_${chunk}.csv"
    local batches
    batches=$(ls gaps_batch_*.csv | wc -l | tr -d " ")
    mkdir -p "sgnax_${chunk}"
    touch failed_segments.txt
    for ((batch = 0; batch < batches; batch++)); do
        # a seed per batch, so no two batches draw the same glitches (seed is unique per set and chunk)
        batch_frames "$batch" $((seed * 100 + batch)) "$config" "$ifo"
        batch_omicron "$batch"
        batch_sgnax "$batch" "$chunk"
        rm -rf "batch_${batch}/frames" "batch_${batch}/omicron_out/"*/ "batch_${batch}/control_out/"*/
        echo "batch $((batch + 1))/$batches done: ${SECONDS} s, $(du -sh . | cut -f1) in the job"
    done
    merge_batches "$chunk" "$batches"
    echo "chunk $chunk done: ${SECONDS} s"
}

stage=$1
shift
case "$stage" in
    frames) frames "$@" ;;
    omicron) omicron "$@" ;;
    sgnax) sgnax "$@" ;;
    match) match "$@" ;;
    chunk) chunk "$@" ;;
    *) echo "stage must be frames, omicron, sgnax, match or chunk"; exit 1 ;;
esac

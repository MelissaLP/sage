#!/bin/bash
# The real-noise calibration (README.md, Section 9.2) as one flat DAG on the IGWN pool at CIT, from ldas-osg, over
# every set (an observing run and a detector) prepared in /scratch/melissa.lopez/calibration/<name>/<run>_<ifo> by
# select_gaps.py (gaps/source.txt and gaps/gaps_chunk_<i>.csv). Per set s and chunk i:
#
#   FRAMES_s_i (SAGE's image) --> OMICRON_s_i (igwn env; also the control) --+
#                            \--> SGNAX_s_i   (sgnax's image) ---------------+--> MATCH_s (once per set)
#
# Every detector gets the same Omicron settings (omicron_production.ini), so only the background noise differs
# between sets: a choice (Virgo's own production settings would also change the search). For each set this writes
# omicron_injected.ini (the SAGE frames' channel) and omicron_control.ini (the original strain's channel).
#
# CIT's free slots have little disk (mostly under 8 GB, 22 Dec 2026), so chunks are small: select_gaps.py --chunks 120
# gives ~117 glitches, ~1.9 GB of float64 frames (16 MB each), and every node asks for 4 GB of disk (frames, outputs
# and the image, 0.6-0.75 GB, if HTCondor copies it into the sandbox).
#
# Frames and chunk files stay in /scratch (purged after 30 days); each MATCH writes what the plots
# need into ~/GANs/omicron_calibration/<name>/<run>_<ifo>. It does not submit: it prints the command.
#
#   bash launch_real.sh <name> [config]
#   bash launch_real.sh run4_real eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml
set -eo pipefail

NAME=${1:?usage: launch_real.sh <name> [config]}
CONFIG=${2:-eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml}
SAGE=$HOME/sage
HERE=$SAGE/eucaif/omicron_calibration
RUN=/scratch/melissa.lopez/calibration/$NAME
RESULTS=$HOME/GANs/omicron_calibration/$NAME
CONFIG_NAME=$(basename "$CONFIG")
# dq_data's science segments (get_dq_segments.py), one file per run part and detector: MATCH drops the
# injections whose stretch is not inside one (match_triggers.py --segments)
DQ_WORK=/scratch/melissa.lopez/dq_work
MAX_FRAMES=30  # FRAMES nodes at once over the whole DAG: each fetches SAGE's image and reads ~117 stretches from /ceph

mkdir -p "$RUN/logs"
DAG=$RUN/real.dag
echo "# real-noise calibration $NAME, $CONFIG; made by launch_real.sh" > "$DAG"

# Omicron's production settings with one channel and frame type swapped in, and a 184 s chunk: the frames' first
# 184 s as one chunk of three 64 s segments, the glitch mid-third (select_gaps.py)
write_ini() {
    local out=$1 frametype=$2 channel=$3
    echo "; written by launch_real.sh: omicron_production.ini on $channel, chunk-duration 184" > "$out"
    sed -e "s|^frametype = .*|frametype = $frametype|" -e "s|^channels = .*|channels = $channel|" \
        -e "s|^chunk-duration = .*|chunk-duration = 184|" "$HERE/omicron_production.ini" >> "$out"
}

set_number=0
for source in "$RUN"/*/gaps/source.txt; do
    [ -e "$source" ] || { echo "no set in $RUN: run select_gaps.py first"; exit 1; }
    set_dir=$(dirname "$(dirname "$source")")
    set=$(basename "$set_dir")
    read -r ifo channel frametype < "$source"
    chunks=$(ls "$set_dir"/gaps/gaps_chunk_*.csv | wc -l | tr -d " ")  # BSD wc pads the count with spaces
    write_ini "$set_dir/omicron_injected.ini" "${ifo}_SAGE" "$ifo:SAGE-INJ_STRAIN"
    write_ini "$set_dir/omicron_control.ini" "$frametype" "$channel"
    mkdir -p "$RESULTS/$set"

    # O3 is O3a and O3b, O4 is O4a and O4b (V1: O4b only); the set's folder is <run>_<ifo>
    segment_files=$(ls "$DQ_WORK"/"${set%_*}"?_"$ifo"/dq_segments_*.csv 2> /dev/null | paste -sd, - | sed "s/,/, /g")
    [ -n "$segment_files" ] || { echo "$set: no science segments in $DQ_WORK (get_dq_segments.py)"; exit 1; }
    match_inputs="$HERE/match_triggers.py, $HERE/pack_triggers.py, $SAGE/$CONFIG, $segment_files"
    chunk_nodes=""
    for ((i = 0; i < chunks; i++)); do
        chunk=$set_dir/chunk_$i
        node=${set}_$i
        # a seed per set and chunk, so no two chunks draw the same glitches
        seed=$((set_number * 1000 + i))
        cat >> "$DAG" << EOF
JOB FRAMES_$node $HERE/real_image.sub
VARS FRAMES_$node stage="frames" args="$i $seed $CONFIG_NAME $ifo" container="sage_cpu_v2.sif"
VARS FRAMES_$node dir="$set_dir" logs="$RUN/logs" memory="4096" disk="4GB" outputs="chunk_$i"
VARS FRAMES_$node inputs="$SAGE/sage, $HERE/make_injections.py, $SAGE/$CONFIG, gaps/gaps_chunk_$i.csv"
CATEGORY FRAMES_$node frames
RETRY FRAMES_$node 2
JOB OMICRON_$node $HERE/real.sub
VARS OMICRON_$node stage="omicron" args="$i" dir="$chunk" logs="$RUN/logs" memory="4096" disk="4GB"
VARS OMICRON_$node inputs="frames, segments.txt, control.lcf, $set_dir/omicron_injected.ini, $set_dir/omicron_control.ini, $HERE/run_omicron.py, $HERE/pack_triggers.py"
VARS OMICRON_$node outputs="omicron_triggers_$i.h5, omicron_control_$i.h5, parameters_$i.txt"
RETRY OMICRON_$node 2
JOB SGNAX_$node $HERE/real_image.sub
VARS SGNAX_$node stage="sgnax" args="$i" container="sgnax.sif" dir="$chunk" logs="$RUN/logs" memory="4096" disk="4GB"
VARS SGNAX_$node inputs="frames, $HERE/run_sgnax.sh" outputs="sgnax_$i"
RETRY SGNAX_$node 2
PARENT FRAMES_$node CHILD OMICRON_$node SGNAX_$node
EOF
        match_inputs="$match_inputs, $chunk/injections_$i.csv, $chunk/omicron_triggers_$i.h5"
        match_inputs="$match_inputs, $chunk/omicron_control_$i.h5, $chunk/sgnax_$i"
        chunk_nodes="$chunk_nodes OMICRON_$node SGNAX_$node"
    done

    cat >> "$DAG" << EOF
JOB MATCH_$set $HERE/real.sub
VARS MATCH_$set stage="match" args="$chunks $CONFIG_NAME" dir="$RESULTS/$set" logs="$RUN/logs" memory="8192" disk="10GB"
VARS MATCH_$set inputs="$match_inputs"
VARS MATCH_$set outputs="injections.csv, omicron_triggers.h5, omicron_control.h5, sgnax_triggers.h5, results_omicron, results_sgnax"
RETRY MATCH_$set 1
PARENT$chunk_nodes CHILD MATCH_$set
EOF
    echo "$set: $ifo, $channel ($frametype), $chunks chunks"
    set_number=$((set_number + 1))
done

echo "MAXJOBS frames $MAX_FRAMES" >> "$DAG"
echo "$DAG: $set_number sets, at most $MAX_FRAMES FRAMES nodes at once; results in $RESULTS"
echo "condor_submit_dag $DAG"

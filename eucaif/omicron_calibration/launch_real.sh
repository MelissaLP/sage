#!/bin/bash
# The real-noise calibration (README.md, Section 9.2) as one flat DAG on the IGWN pool at CIT, from ldas-osg, over
# every set (an observing run and a detector) prepared in /scratch/melissa.lopez/calibration/<name>/<run>_<ifo> by
# select_gaps.py (gaps/source.txt and gaps/gaps_chunk_<i>.csv). Per set s and chunk i:
#
#   CHUNK_s_i (one job: frames, Omicron and its control, sgnax; real_node.sh chunk) --> MATCH_s (once per set)
#
# One job per chunk, so each chunk waits in the queue once (~37 min per job in run 5, when FRAMES, OMICRON and SGNAX
# were three nodes of ~10-90 min each). It works batch by batch and deletes the frames, so only triggers come back.
# The two images come as files from OSDF and are unpacked in the job (CIT's sandbox has no /dev/fuse to mount them).
#
# Every detector gets the same Omicron settings (omicron_production.ini), so only the background noise differs
# between sets: a choice (Virgo's own production settings would also change the search). For each set this writes
# omicron_injected.ini (the SAGE frames' channel) and omicron_control.ini (the original strain's channel).
#
# Chunk size: select_gaps.py --chunks 70 gives 200 glitches per chunk, ~5.5 h of work (12 s frames, 31 s Omicron, 55 s
# sgnax per frame, from run 5), so the queue is ~10 % of a job. Disk: the images (1.4 GB) and their unpacked folders,
# and one batch of frames. The frames are made in igwn, so only sgnax's image is unpacked (2.2 GiB; with SAGE's too,
# 4.6 GiB, which few CIT slots had free, 26 Dec 2026); a batch adds ~0.3 GB. 3.5 GB is asked, a choice: ~1 GB of room.
# Memory: running CHUNK jobs hold 4.6 GB (ResidentSetSize, 26 Dec 2026), over a 4096 MB start that a hold and
# restart would cost hours of work; 7168 MB is ~1.5 x that peak and fits CIT's 8 GB slots.
#
# The chunk files stay in /scratch (purged after 30 days); each MATCH writes what the plots need into
# ~/GANs/omicron_calibration/<name>/<run>_<ifo>. It does not submit: it prints the command.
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
CONTAINERS=osdf:///igwn/cit/staging/melissa.lopez/containers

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
        mkdir -p "$chunk"
        cat >> "$DAG" << EOF
JOB CHUNK_$node $HERE/real.sub
VARS CHUNK_$node stage="chunk" args="$i $seed $CONFIG_NAME $ifo" dir="$chunk" logs="$RUN/logs" memory="7168" disk="3500MB"
VARS CHUNK_$node inputs="$SAGE/sage, $HERE/make_injections.py, $SAGE/$CONFIG, $set_dir/gaps/gaps_chunk_$i.csv, $set_dir/omicron_injected.ini, $set_dir/omicron_control.ini, $HERE/run_omicron.py, $HERE/pack_triggers.py, $HERE/run_sgnax.sh, $CONTAINERS/sgnax.sif"
VARS CHUNK_$node outputs="injections_$i.csv, omicron_triggers_$i.h5, omicron_control_$i.h5, parameters_$i.txt, failed_segments_$i.txt, sgnax_$i"
RETRY CHUNK_$node 2
EOF
        match_inputs="$match_inputs, $chunk/injections_$i.csv, $chunk/omicron_triggers_$i.h5"
        match_inputs="$match_inputs, $chunk/omicron_control_$i.h5, $chunk/sgnax_$i"
        chunk_nodes="$chunk_nodes CHUNK_$node"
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

echo "$DAG: $set_number sets; results in $RESULTS"
echo "condor_submit_dag $DAG"

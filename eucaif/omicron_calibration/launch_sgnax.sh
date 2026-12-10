#!/bin/bash
# Prepare sgnax's search (run_sgnax.sh) on the simulated frames of make_injections.sub, one HTCondor job per frame,
# in the sgnax image: the same frames Omicron analyses (launch_omicron.sh), so the two can be compared glitch by
# glitch. From ldas-grid. It does not submit: it prints the command.
#
#   bash launch_sgnax.sh <run folder> [image]     image: default ~/sgnax.sif, built once with
#   apptainer build ~/sgnax.sif docker://containers.ligo.org/detchar/sgn-dq/sgnax:main
#
# out: <run>/sgnax/triggers/<frame>.h5, read by match_triggers.py as Omicron's
set -eo pipefail

RUN=$(cd "${1:?usage: launch_sgnax.sh <run folder> [image]}" && pwd)
IMAGE=${2:-$HOME/sgnax.sif}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$RUN/sgnax
[ -e "$IMAGE" ] || { echo "no image $IMAGE (see the header for how to build it)"; exit 1; }
frames=("$RUN"/injections/frames/*.gwf)
[ -e "${frames[0]}" ] || { echo "no frames in $RUN/injections/frames"; exit 1; }
mkdir -p "$OUT/triggers" "$OUT/logs"
printf '%s\n' "${frames[@]}" > "$OUT/frames.txt"
printf '%s\n' "${frames[0]}" > "$OUT/frames_test.txt"  # one frame, to try first
cp "$HERE/run_sgnax.sh" "$OUT/"

for list in frames frames_test; do
cat > "$OUT/sgnax${list#frames}.sub" <<SUB
# written by launch_sgnax.sh: one job per frame of $list.txt
universe                = container
container_image         = $IMAGE
executable              = $OUT/run_sgnax.sh
arguments               = \$Fnx(frame)
initialdir              = $OUT/triggers
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
transfer_input_files    = \$(frame)
transfer_output_files   = \$Fn(frame).h5
request_cpus            = 1
request_memory          = 8000
request_disk            = 4GB
requirements            = (Arch == "X86_64")
accounting_group        = ligo.dev.o4.detchar.transient.omicron
output                  = $OUT/logs/\$Fn(frame).out
error                   = $OUT/logs/\$Fn(frame).err
log                     = $OUT/logs/sgnax.log
queue frame from $OUT/$list.txt
SUB
done
echo "${#frames[@]} frames, image $IMAGE"
echo "Try one frame first:  condor_submit $OUT/sgnax_test.sub"
echo "Then all of them:     condor_submit $OUT/sgnax.sub"

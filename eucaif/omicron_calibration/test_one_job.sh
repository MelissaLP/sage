#!/bin/bash
# The check of test_one_job.sub: can one job on CIT's IGWN nodes run all three stages of a chunk, the two images by
# hand (apptainer exec, the images transferred from OSDF) and the igwn environment from CVMFS? Each check prints its
# result and goes on, so one job shows everything that fails.
echo "host $(hostname), $(date)"
apptainer --version || echo "FAIL: no apptainer"
# A .sif is mounted with squashfuse, which needs /dev/fuse: CIT's job sandbox has none (26 Dec 2026). --unsquash
# unpacks the image into a temporary folder instead. Each image is tried both ways, timed.
# The unpacked image goes into the job's own folder, not the node's /tmp, which may be small or shared
export APPTAINER_TMPDIR=$PWD/apptainer_tmp
mkdir -p "$APPTAINER_TMPDIR"
for mode in "" "--unsquash"; do
    SECONDS=0
    apptainer exec $mode sgnax.sif sgnax-qtransform --help > sgnax_help.txt && echo "sgnax ok ($mode)" \
        || echo "FAIL: sgnax image ($mode)"
    head -n 2 sgnax_help.txt
    apptainer exec $mode sage_cpu_v2.sif python -c "import torch, gwpy; print('sage image ok')" \
        || echo "FAIL: SAGE image ($mode)"
    echo "images ${mode:-mounted}: ${SECONDS} s"
done
SECONDS=0
# as real_node.sh: ROOT (Omicron) needs these unset; conda's scripts use unset variables
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn-py311-20261013
command -v omicron && echo "omicron ok" || echo "FAIL: omicron"
python -c "import omicron; print('pyomicron ok')" || echo "FAIL: pyomicron"
ls /ceph > /dev/null && echo "ceph ok" || echo "FAIL: /ceph"
df -h .
echo "done, $(date), ${SECONDS} s"

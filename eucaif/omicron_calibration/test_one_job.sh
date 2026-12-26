#!/bin/bash
# The check of test_one_job.sub: can one job on CIT's IGWN nodes run all three stages of a chunk, the two images by
# hand (apptainer exec, the images transferred from OSDF) and the igwn environment from CVMFS? Each check prints its
# result and goes on, so one job shows everything that fails.
echo "host $(hostname), $(date)"
SECONDS=0
apptainer --version || echo "FAIL: no apptainer"
apptainer exec sgnax.sif sgnax-qtransform --help > sgnax_help.txt && echo "sgnax ok" || echo "FAIL: sgnax image"
head -n 3 sgnax_help.txt
apptainer exec sage_cpu_v2.sif python -c "import torch, gwpy; print('sage image ok')" || echo "FAIL: SAGE image"
echo "images: ${SECONDS} s"
# as real_node.sh: ROOT (Omicron) needs these unset; conda's scripts use unset variables
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn-py311-20261013
command -v omicron && echo "omicron ok" || echo "FAIL: omicron"
python -c "import omicron; print('pyomicron ok')" || echo "FAIL: pyomicron"
ls /ceph > /dev/null && echo "ceph ok" || echo "FAIL: /ceph"
df -h .
echo "done, $(date), ${SECONDS} s"
